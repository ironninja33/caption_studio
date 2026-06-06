import os
import re

from PyQt6.QtWidgets import QMessageBox, QProgressDialog, QApplication
from PyQt6.QtCore import Qt, QTimer

from src.models.settings import AppSettings
from src.models.image_collection import ImageCollectionModel
from src.models.tag_vocabulary import TagVocabulary
from src.models.directory_model import DirectoryModel
from src.views.manual.manual_view import ManualCaptionerView
from src.services.gemini_service import GeminiService
from src.services.hf_captioner_service import HuggingFaceCaptionerService
from src.services.hf_tagger_service import HuggingFaceTaggerService
from src.services import tag_harmonization_service
from src.utils.workers import (
    GeminiCaptionWorker,
    HuggingFaceCaptionWorker,
)
from src.utils.tagger_worker import HuggingFaceTagWorker
from src.utils.loading_worker import DirectoryLoadWorker, SearchWorker


class ManualCaptionerController:
    def __init__(
        self,
        view: ManualCaptionerView,
        collection: ImageCollectionModel,
        tag_vocab: TagVocabulary,
        directory: DirectoryModel,
        settings: AppSettings,
        main_window=None,
        settings_controller=None,
    ):
        self.view = view
        self.collection = collection
        self.tag_vocab = tag_vocab
        self.directory = directory
        self.settings = settings
        self.main_window = main_window
        self.settings_controller = settings_controller

        self._selected_indices: list[int] = []
        self._primary_index: int = -1
        self._active_worker = None
        self._dir_load_worker = None
        self._pending_restore = None

        # Services (Gemini is lazily initialized when API key is available)
        self._gemini_service: GeminiService | None = None
        self._hf_service = HuggingFaceCaptionerService()
        self._tagger_service = HuggingFaceTaggerService()
        # The model row id for the currently-loaded tagger (populated after a
        # successful load via _register_tag_model). Used by the harmonization
        # service so per-model thresholds and (future) per-model mappings can
        # be looked up.
        self._tagger_model_id: int | None = None

        # Fuzzy-suggestion plumbing: cached `(name, score)` per lowercased
        # raw, plus the list of user_tag names that fed the cache. Both
        # invalidate together whenever the user_tag table or unmatched set
        # changes. The cache is populated lazily on first lookup.
        self._suggestion_cache: dict[str, tuple[str, float] | None] = {}
        self._user_tag_names_cache: list[str] | None = None
        self._manual_tag_names_cache: list[str] | None = None
        self._ia_tag_names_cache: list[str] | None = None
        self._previously_ia_raws_cache: set[str] | None = None

        # View-menu filter state. All-True = show everything (no
        # narrowing). Each flag means "show images with this attribute";
        # an unchecked box hides matching images. `on_view_filter_changed`
        # is called from the AppController whenever the View menu toggles.
        self._view_filter_show_manual = True
        self._view_filter_show_auto = True
        self._view_filter_show_capt = True

        # Review dwell tracking. A single QTimer owned by this controller
        # is restarted on every selection change; the timeout slot reads
        # the pending image and marks it reviewed if eligible. Using an
        # owned QTimer (vs `QTimer.singleShot`) means the timer dies with
        # the controller — important under tests where stale singleShots
        # from a destroyed controller can fire against the next test's DB.
        self._review_epoch: int = 0
        self._pending_review = None  # (epoch, record_id, index)
        # No QObject parent: ManualCaptionerController isn't a QObject.
        # Python GC of the controller drops the only reference, which
        # also tears down the timer. Important for tests where stale
        # singleShot callbacks across controller lifetimes were leaking.
        self._review_timer = QTimer()
        self._review_timer.setSingleShot(True)
        self._review_timer.timeout.connect(self._on_review_dwell_fired)

        self._connect_signals()
        if self.settings_controller is not None:
            self.settings_controller.gemini_models_changed.connect(
                lambda _models: self._refresh_model_dropdowns()
            )
            self.settings_controller.highlight_color_changed.connect(
                lambda _c: self._apply_highlight_color()
            )
            # Mirror the passthrough-block color setting into the pane.
            if hasattr(self.settings_controller, "passthrough_block_color_changed"):
                self.settings_controller.passthrough_block_color_changed.connect(
                    lambda _c: self._apply_highlight_color()
                )
            # Mirror the individually-accepted color setting into the pane.
            if hasattr(self.settings_controller,
                       "individually_accepted_color_changed"):
                self.settings_controller.individually_accepted_color_changed.connect(
                    lambda _c: self._apply_highlight_color()
                )
        self._refresh_model_dropdowns()
        self._apply_highlight_color()

        # Persist subdir-selection + active-image when the app is closing
        # so the next launch picks up where the user left off.
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.save_session_state)

    # ------------------------------------------------------------------
    # Signal wiring
    # ------------------------------------------------------------------

    def _connect_signals(self):
        # Subdirectory pane
        self.view.subdirectory_pane.subdirectory_selected.connect(
            self.on_subdirectory_selected
        )
        self.view.subdirectory_pane.subdirectories_selected.connect(
            self.on_subdirectories_selected
        )
        self.view.subdirectory_pane.images_dropped.connect(
            self.on_thumbnails_dropped_on_subdir
        )

        # Thumbnail selection and deletion
        self.view.thumbnail_pane.selection_changed.connect(self.on_selection_changed)
        self.view.thumbnail_pane.delete_requested.connect(self.on_delete_images)
        self.view.thumbnail_pane.delete_unmatched_requested.connect(
            self.on_delete_unmatched_for_images
        )
        self.view.thumbnail_pane.mark_reviewed_requested.connect(
            self.on_mark_reviewed_for_images
        )
        self.view.thumbnail_pane.mark_unreviewed_requested.connect(
            self.on_mark_unreviewed_for_images
        )
        # Cross-pane arrow nav: Right (thumbnails) → tag list; Left (tag
        # list) → thumbnails. Routed via the controller so the view
        # widgets don't need direct references to each other.
        self.view.thumbnail_pane.focus_tag_list_requested.connect(
            lambda: self.view.caption_pane.tag_list.setFocus()
        )
        self.view.caption_pane.focus_thumbnail_pane_requested.connect(
            lambda: self.view.thumbnail_pane.list_view.setFocus()
        )
        # N/P from the tag list advance the active thumbnail (when exactly
        # one is selected); the thumbnail pane handles its own N/P natively.
        self.view.caption_pane.advance_image_requested.connect(
            self.view.thumbnail_pane.advance_if_single_selected
        )

        # Search
        self.view.search_signal.connect(self.on_search)
        self.view.reset_search_signal.connect(self.on_search_reset)

        # Tags
        self.view.caption_pane.tag_added.connect(self.on_tag_added)
        self.view.caption_pane.tag_renamed.connect(self.on_tag_renamed)
        self.view.caption_pane.tag_rename_all.connect(self.on_tag_rename_all)
        self.view.caption_pane.tag_reordered.connect(self.on_tag_reordered)
        # Unified state-aware action dispatcher (spec §7.7).
        self.view.caption_pane.tag_action.connect(self.on_tag_action)
        self.view.caption_pane.tag_multi_action.connect(self.on_tag_multi_action)
        # Lookups installed on the caption pane for menu construction.
        self.view.caption_pane.set_name_on_whitelist_lookup(
            self._is_name_on_whitelist
        )
        self.view.caption_pane.set_model_label_lookup(self._model_label_for_id)

        # Caption
        self.view.caption_pane.caption_changed.connect(self.on_caption_changed)

        # Model pane -- Gemini
        self.view.model_pane.gemini_run_signal.connect(self.on_gemini_run)
        self.view.model_pane.gemini_stop_signal.connect(self.on_gemini_stop)

        # Model pane -- HuggingFace
        self.view.model_pane.hf_run_signal.connect(self.on_hf_run)
        self.view.model_pane.hf_stop_signal.connect(self.on_hf_stop)

        # HuggingFace service status signals
        self._hf_service.model_loaded.connect(
            lambda name: self.view.model_pane.set_hf_model_status(
                f"Loaded: {name}", True
            )
        )
        self._hf_service.model_unloaded.connect(
            lambda: self.view.model_pane.set_hf_model_status("Not loaded", False)
        )
        self._hf_service.load_error.connect(
            lambda err: self.view.model_pane.set_hf_model_status(
                f"Error: {err}", False
            )
        )

        # Tagger pane wiring
        self.view.model_pane.tagger_run_signal.connect(self.on_tagger_run)
        self.view.model_pane.tagger_run_target_signal.connect(
            self.on_tagger_run_with_target
        )
        self.view.model_pane.tagger_stop_signal.connect(self.on_tagger_stop)
        self.view.model_pane.tagger_harmonize_changed.connect(
            self._on_harmonize_changed
        )
        self.view.model_pane.tagger_hide_unmatched_changed.connect(
            self._on_hide_unmatched_changed
        )
        self.view.model_pane.tagger_threshold_changed.connect(
            self._on_threshold_changed
        )
        self.view.model_pane.tagger_batch_size_changed.connect(
            self._on_batch_size_changed
        )
        self.view.model_pane.tagger_reset_threshold.connect(
            self._on_reset_threshold
        )
        self.view.model_pane.tagger_model_changed.connect(
            self._on_tagger_model_changed
        )
        self._tagger_service.model_loaded.connect(
            lambda name: self.view.model_pane.set_tagger_model_status(
                f"Loaded: {name}", True
            )
        )
        self._tagger_service.model_unloaded.connect(
            lambda: self.view.model_pane.set_tagger_model_status(
                "Not loaded", False
            )
        )
        self._tagger_service.load_error.connect(
            lambda err: self.view.model_pane.set_tagger_model_status(
                f"Error: {err}", False
            )
        )

        # T2-D majority/minority section actions.
        self.view.caption_pane.apply_majority_to_remaining.connect(
            self.on_apply_majority_to_remaining
        )
        self.view.caption_pane.remove_minority_from_all.connect(
            self.on_remove_minority_from_all
        )
        self.view.caption_pane.revert_caption_requested.connect(
            self.on_revert_caption
        )
        self.view.caption_pane.revert_tags_requested.connect(
            self.on_revert_tags
        )

    # ------------------------------------------------------------------
    # Service helpers
    # ------------------------------------------------------------------

    def _get_gemini_service(self) -> GeminiService:
        key = self.settings.gemini_api_key
        if not key:
            raise RuntimeError("Gemini API key not configured. Check Settings.")
        # Always recreate so a changed key is picked up immediately.
        self._gemini_service = GeminiService(key)
        return self._gemini_service

    def _apply_highlight_color(self):
        """Push user-chosen colors into every UI surface that renders an
        autotag indicator. The two colors (unmatched, blocked-passthrough)
        are pushed together because they share the same render code path."""
        color = self.settings.unmatched_highlight_color
        self.view.caption_pane.set_highlight_color(color)
        self.view.thumbnail_pane.set_highlight_color(color)
        self.view.subdirectory_pane.set_highlight_color(color)
        self.view.caption_pane.set_passthrough_block_color(
            self.settings.passthrough_block_color
        )
        self.view.caption_pane.set_indiv_accepted_color(
            self.settings.individually_accepted_color
        )
        # Repaint the active item so the tag-list color changes immediately.
        if self._primary_index >= 0:
            self._render_active_item()

    def _refresh_indicators_for(self, item):
        """After a tagger run / promote / delete / manual tag edit /
        caption edit changed the item's autotag/manual/caption state,
        push a fresh [MAC] chip into the thumbnail row, recompute the
        per-subdir aggregate chip for the item's subdir, and refresh
        the unmatched-row red highlight."""
        displayed = self.collection.get_displayed_items()
        try:
            idx = displayed.index(item)
            self.view.thumbnail_pane.refresh_state_chip(idx)
        except ValueError:
            pass
        self._refresh_subdir_chip_for_subdir(item.subdirectory)
        self._refresh_subdir_highlights()

    def _refresh_subdir_chip_for_subdir(self, subdir_name: str):
        """Recompute and push the aggregate `[MAC]` chip for a single
        subdir. Cheaper than `_refresh_subdir_counts` (no thumbnail
        model reset, no full-dataset iteration) and what gets called on
        every per-image state change so the subdir pane stays current."""
        from src.utils import state_chip
        items = getattr(self.collection, "_all_items", {}).get(subdir_name)
        if items is None:
            return
        chip = state_chip.aggregate_states(items)
        tooltip = (
            state_chip.chip_tooltip(chip, aggregate=True)
            if chip is not None else None
        )
        # When the View-menu filter is narrowing, the visible count for
        # this subdir might also have shifted (the item's new state may
        # have moved it in or out of the filter). Recompute it here.
        predicate = self._view_filter_predicate()
        visible = None
        if predicate is not None:
            visible = sum(1 for it in items if predicate(it))
        try:
            self.view.subdirectory_pane.update_subdir_chip(
                subdir_name, chip, tooltip=tooltip, visible_count=visible,
            )
        except AttributeError:
            pass

    def _refresh_subdir_highlights(self):
        """Recompute which subdirs contain images with unmatched autotag rows
        and push that set into the subdir pane."""
        subdirs_with_unmatched: set[str] = set()
        for item in self.collection.get_all_items_flat():
            if item.unmatched_autotags:
                subdirs_with_unmatched.add(item.subdirectory)
        self.view.subdirectory_pane.set_unmatched_subdirs(subdirs_with_unmatched)

    # ------------------------------------------------------------------
    # View-menu filter (Manually tagged / Autotagged / Captioned)
    # ------------------------------------------------------------------

    def _view_filter_predicate(self):
        """Return a predicate that accepts a CaptionItem and returns
        True iff it survives the active filter. Returns None when no
        filter is active (all-True) so callers can pass it straight to
        `apply_filter(None)` for a no-op fast path."""
        show_m = self._view_filter_show_manual
        show_a = self._view_filter_show_auto
        show_c = self._view_filter_show_capt
        if show_m and show_a and show_c:
            return None
        def _passes(ci):
            if ci is None:
                return True
            if not show_m and ci.is_user_tagged: return False
            if not show_a and ci.is_autotagged:  return False
            if not show_c and ci.is_captioned:   return False
            return True
        return _passes

    def on_view_filter_changed(self, show_m: bool, show_a: bool, show_c: bool):
        """Slot for `MainWindow.view_filter_changed`. Stores the new
        flags, applies the predicate to the thumbnail model, and
        refreshes subdir-pane visible counts."""
        self._view_filter_show_manual = bool(show_m)
        self._view_filter_show_auto = bool(show_a)
        self._view_filter_show_capt = bool(show_c)
        self._apply_view_filter()

    def _apply_view_filter(self):
        """Push the current predicate to the thumbnail pane and refresh
        the per-subdir visible counts on the subdir pane. Called both
        when the filter toggles and after any operation that changes
        the displayed items list (so the filter sticks across nav)."""
        predicate = self._view_filter_predicate()
        try:
            self.view.thumbnail_pane.apply_filter(predicate)
        except AttributeError:
            pass
        # Subdir visible counts: only push when a filter is narrowing.
        if predicate is None:
            try:
                self.view.subdirectory_pane.set_subdir_counts(
                    self._collect_subdir_total_counts(),
                )
            except AttributeError:
                pass
            return
        visible: dict[str, int] = {}
        totals:  dict[str, int] = {}
        for sub, items in getattr(self.collection, "_all_items", {}).items():
            totals[sub] = len(items)
            visible[sub] = sum(1 for it in items if predicate(it))
        try:
            self.view.subdirectory_pane.set_subdir_counts(
                totals, visible_counts=visible,
            )
        except AttributeError:
            pass

    def _collect_subdir_total_counts(self) -> dict[str, int]:
        return {
            sub: len(items)
            for sub, items in getattr(self.collection, "_all_items", {}).items()
        }

    def _refresh_subdir_counts(self):
        """Push the per-subdir image count + the per-subdir aggregate
        `[MAC]` coverage chip into the pane. Called after directory
        load and after any image-add/remove (delete, fix-formats
        rename, etc.) that changes the in-memory collection. When the
        View-menu filter is narrowing, the counts go out as
        `(visible / total)`."""
        from src.utils import state_chip
        counts:   dict[str, int] = {}
        chips:    dict[str, object | None] = {}
        tooltips: dict[str, str] = {}
        # _all_items is keyed by subdir name; len() of each list is the count.
        for sub, items in getattr(self.collection, "_all_items", {}).items():
            counts[sub] = len(items)
            chip = state_chip.aggregate_states(items)
            chips[sub] = chip
            if chip is not None:
                tooltips[sub] = state_chip.chip_tooltip(chip, aggregate=True)
        predicate = self._view_filter_predicate()
        if predicate is None:
            self.view.subdirectory_pane.set_subdir_counts(counts)
        else:
            visible = {
                sub: sum(1 for it in items if predicate(it))
                for sub, items in getattr(
                    self.collection, "_all_items", {},
                ).items()
            }
            self.view.subdirectory_pane.set_subdir_counts(
                counts, visible_counts=visible,
            )
        self.view.subdirectory_pane.set_subdir_chips(chips, tooltips=tooltips)
        # And make sure the predicate is pushed to the thumbnail model
        # — important on the first render after a directory load, when
        # `_apply_view_filter` ran before the model had any items.
        try:
            self.view.thumbnail_pane.apply_filter(predicate)
        except AttributeError:
            pass

    def _refresh_model_dropdowns(self):
        pane = self.view.model_pane
        if self.settings_controller is not None:
            self.settings_controller.populate_gemini_dropdown(
                pane.gemini_section.model_combo, "manual"
            )
        else:
            # Fallback for tests / contexts that don't wire a SettingsController.
            cache = list(self.settings.gemini_models_cache or [])
            extras = list(self.settings.gemini_extra_models or [])
            pane.set_gemini_models(sorted(set(cache) | set(extras)))
        pane.set_hf_models(self.settings.hf_caption_models)
        pane.set_tag_models(self.settings.hf_tag_models)
        pane.set_tagger_batch_size(self.settings.tagger_batch_size)
        pane.set_tagger_harmonize(self.settings.harmonize_autotags)
        pane.set_tagger_hide_unmatched(self.settings.hide_unmatched_autotags)
        gemini_prompts = [p["name"] for p in self.settings.list_gemini_prompts()]
        hf_prompts = [p["name"] for p in self.settings.list_huggingface_prompts()]
        pane.set_gemini_prompts(gemini_prompts)
        pane.set_hf_prompts(hf_prompts)

        # Restore each combo to the last-persisted selection (no-op when the
        # persisted value isn't present in the current list).
        self._restore_combo(
            pane.gemini_section.prompt_combo,
            self.settings.last_manual_gemini_prompt,
            persist_attr="last_manual_gemini_prompt",
        )
        self._restore_combo(
            pane.hf_section.model_combo,
            self.settings.last_manual_hf_caption_model,
            persist_attr="last_manual_hf_caption_model",
        )
        self._restore_combo(
            pane.hf_section.prompt_combo,
            self.settings.last_manual_hf_caption_prompt,
            persist_attr="last_manual_hf_caption_prompt",
        )
        self._restore_combo(
            pane.tagger_section.model_combo,
            self.settings.last_manual_hf_tag_model,
            persist_attr="last_manual_hf_tag_model",
        )

    def _restore_combo(self, combo, persisted, *, persist_attr: str):
        """Select `persisted` in `combo` if it's an item, then wire (once)
        a change-handler that writes the chosen text back to
        `AppSettings.<persist_attr>`."""
        if combo is None:
            return
        if persisted:
            idx = combo.findText(persisted)
            if idx >= 0:
                combo.blockSignals(True)
                combo.setCurrentIndex(idx)
                combo.blockSignals(False)
        if not getattr(combo, "_persist_attr_wired", False):
            def _save(text, attr=persist_attr):
                # Don't persist empty strings (would clobber the saved value
                # when the combo is being cleared during repopulation).
                if not text:
                    return
                if getattr(self.settings, attr) == text:
                    return
                setattr(self.settings, attr, text)
                self.settings.save()
            combo.currentTextChanged.connect(_save)
            combo._persist_attr_wired = True

    # ------------------------------------------------------------------
    # Public API (called by AppController)
    # ------------------------------------------------------------------

    def refresh_settings(self):
        """Called by AppController when settings change."""
        self._refresh_model_dropdowns()
        self._invalidate_suggestion_cache()
        self._refresh_completer_from_user_tags()

    def is_busy(self) -> bool:
        if self._active_worker is not None:
            return True
        if self._dir_load_worker is not None and self._dir_load_worker.isRunning():
            return True
        return False

    def save_session_state(self) -> None:
        """Persist the manual captioner's session state (selected subdirs
        + active thumbnail filename) into AppSettings. Called from the
        QApplication.aboutToQuit hook registered in __init__. Search
        state is intentionally NOT persisted (per the user's spec)."""
        try:
            subdirs = self.view.subdirectory_pane.get_all_selected()
        except Exception:
            subdirs = []
        active_rel: str | None = None
        try:
            if self._primary_index >= 0:
                item = self.collection.get_item(self._primary_index)
                if item is not None:
                    # Store "subdir/filename.ext" so identical filenames
                    # in different subdirs don't collide on restore.
                    active_rel = f"{item.subdirectory}/{item.image_path.name}"
        except Exception:
            active_rel = None
        self.settings.last_manual_selected_subdirs = subdirs
        self.settings.last_manual_active_image = active_rel
        try:
            self.settings.save()
        except Exception:
            pass

    def _restore_session_state(self) -> None:
        """After a directory load completes, re-apply the saved subdir
        selection + active thumbnail (best-effort). Anything that no
        longer exists in the loaded dataset is silently skipped."""
        all_subdirs = set(self.directory.subdirectories)
        saved_subdirs = [
            s for s in self.settings.last_manual_selected_subdirs
            if s in all_subdirs
        ]
        if len(saved_subdirs) > 1:
            # Multi-subdir union; populates _displayed_items.
            items = self.collection.select_subdirectories(saved_subdirs)
            self.view.subdirectory_pane.select(saved_subdirs, quiet=True)
            self.view.thumbnail_pane.set_search_mode(True)
            self.view.thumbnail_pane.set_items(items)
            self._refresh_review_badges_for_displayed()
        elif len(saved_subdirs) == 1:
            # Override the load path's default first-subdir selection
            # with the saved one. Collection + view + thumbnail pane
            # all need the swap.
            name = saved_subdirs[0]
            items = self.collection.select_subdirectory(name)
            self.view.subdirectory_pane.select([name], quiet=True)
            self.view.thumbnail_pane.set_search_mode(False)
            self.view.thumbnail_pane.set_items(items)
            self._refresh_review_badges_for_displayed()
        # else: nothing to restore (fresh dataset or no prior state).

        # Restore active thumbnail by matching "subdir/filename" against
        # currently-displayed items.
        target_rel = self.settings.last_manual_active_image
        if not target_rel:
            return
        displayed = self.collection.get_displayed_items()
        for idx, it in enumerate(displayed):
            rel = f"{it.subdirectory}/{it.image_path.name}"
            if rel == target_rel:
                # Programmatically set the thumbnail selection — this
                # fires on_selection_changed which renders the caption
                # pane and (importantly) triggers the scroll-to-top.
                model = self.view.thumbnail_pane.list_view.model()
                sm = self.view.thumbnail_pane.list_view.selectionModel()
                qidx = model.index(idx, 0)
                sm.setCurrentIndex(
                    qidx, sm.SelectionFlag.ClearAndSelect,
                )
                self.view.thumbnail_pane.list_view.scrollTo(qidx)
                return

    def refresh(self):
        """Reload directory while preserving active subdirectory and query."""
        self._pending_restore = (
            self.collection.active_subdirectory,
            self.collection.active_query,
        )
        # Use the user's last default-state choice for any new images
        # discovered by the refresh — no dialog (the dialog only appears
        # on explicit Open).
        self.on_directory_loaded(
            default_state=self.settings.last_default_new_tag_state,
        )

    def on_directory_loaded(self, *, default_state: str = "manual"):
        """Called by AppController after a directory is loaded.

        `default_state` (Q7) is forwarded to the reconcile pipeline so
        new-to-the-DB images get the user-chosen state for their .txt
        tags. Existing images keep their saved per-tag state.
        """
        if self.directory.mode == "single":
            items = self.collection.select_single_directory(
                self.directory.root_directory
            )
            # Single-mode bypasses DirectoryLoadWorker; reconcile on the main
            # thread so image_record rows exist before we wire change handlers.
            self._reconcile_items_sync(items, default_state=default_state)
            self.view.subdirectory_pane.set_subdirectories([])
            self._finish_directory_load(items)
        else:
            subdirs = self.directory.subdirectories
            self.view.subdirectory_pane.set_subdirectories(subdirs)
            if not subdirs:
                self._finish_directory_load([])
                return

            paths = [
                (name, self.directory.get_subdirectory_path(name))
                for name in subdirs
            ]

            # Show progress dialog
            self._load_progress = QProgressDialog(
                "Loading captions...", None, 0, len(subdirs), self.view
            )
            self._load_progress.setWindowTitle("Loading")
            self._load_progress.setWindowModality(Qt.WindowModality.WindowModal)
            self._load_progress.setMinimumDuration(0)
            self._load_progress.setValue(0)

            self._dir_load_worker = DirectoryLoadWorker(
                paths, default_new_image_state=default_state,
            )
            self._dir_load_worker.progress.connect(
                lambda cur, total: self._load_progress.setValue(cur)
            )
            self._dir_load_worker.load_complete.connect(self._on_directory_load_finished)
            self._dir_load_worker.finished.connect(self._on_dir_load_thread_finished)
            self._dir_load_worker.start()

    def _on_dir_load_thread_finished(self):
        self._dir_load_worker = None

    def _on_directory_load_finished(self, data: dict):
        self._load_progress.close()
        self.collection.set_all_items(data)
        subdirs = self.directory.subdirectories

        restore = self._pending_restore
        self._pending_restore = None

        # `active_subdir` is the one we'll display + paint as selected in
        # the subdirectory pane. None means "no subdir to highlight"
        # (no subdirs at all, or a query is being restored).
        active_subdir: str | None = None

        if restore:
            saved_subdir, saved_query = restore
            if saved_subdir and saved_subdir in subdirs:
                items = self.collection.select_subdirectory(saved_subdir)
                active_subdir = saved_subdir
            elif subdirs:
                items = self.collection.select_subdirectory(subdirs[0])
                active_subdir = subdirs[0]
            else:
                items = []
            self._finish_directory_load(items)
            if saved_query:
                self.on_search(saved_query, restrict=saved_subdir is not None)
        else:
            if subdirs:
                items = self.collection.select_subdirectory(subdirs[0])
                active_subdir = subdirs[0]
            else:
                items = []
            self._finish_directory_load(items)

        # Paint the active subdir as selected in the pane so the user sees
        # which one is being displayed without having to click it. `quiet`
        # skips re-firing the selection signal — the items are already loaded.
        if active_subdir is not None:
            self.view.subdirectory_pane.select([active_subdir], quiet=True)

        # Last: re-apply persisted session state. This overrides the
        # single-subdir default when the user previously had multi-subdir
        # selection or was on a different active image. The `_pending_restore`
        # path (used by `refresh()`) takes precedence — we only restore on
        # a fresh-open load.
        if restore is None:
            self._restore_session_state()

    def _finish_directory_load(self, items):
        self.tag_vocab.rebuild(self.collection.get_all_items_flat())
        # Suggestion cache + completer are user_tag-vocab driven; both
        # invalidate per-dataset.
        self._invalidate_suggestion_cache()
        self._refresh_completer_from_user_tags()
        # Connect each item's `changed` signal so post-load edits
        # (autotag results, manual tag adds, caption edits, revert, etc.)
        # mirror into the DB. Operates on every loaded item in the
        # collection, not just the currently-displayed ones.
        self._wire_db_sync(self.collection.get_all_items_flat())
        self.view.thumbnail_pane.set_items(items)
        self._selected_indices = []
        self._primary_index = -1
        self.view.caption_pane.clear()
        self.view.caption_pane.set_caption_enabled(True)
        if items:
            index = self.view.thumbnail_pane.list_view.model().index(0, 0)
            self.view.thumbnail_pane.list_view.selectionModel().select(
                index, self.view.thumbnail_pane.list_view.selectionModel().SelectionFlag.ClearAndSelect
            )
        self._refresh_subdir_highlights()
        self._refresh_subdir_counts()
        self._refresh_review_badges_for_displayed()
        self._update_stats()

    def _wire_db_sync(self, items):
        """Connect `CaptionItem.changed` for every item so edits hit the DB.
        Also sync each item's in-memory buckets from the new image_tag.state
        column so unmatched + blocked rows survive an app restart.
        """
        if not items:
            return
        session = self._open_db_session()
        try:
            for item in items:
                if session is not None and item.record_id is not None:
                    # Phase 5: single source of truth — image_tag.state.
                    item.sync_from_db(session)
                if getattr(item, "_db_sync_wired", False):
                    continue
                item.changed.connect(
                    lambda it=item: self._sync_item_to_db(it)
                )
                item._db_sync_wired = True
            if session is not None:
                session.commit()
        finally:
            if session is not None:
                session.close()

    def _sync_item_to_db(self, item):
        """Open a short-lived session and mirror the item's current state."""
        session = self._open_db_session()
        if session is None:
            return
        try:
            from src.services import image_sync_service
            image_sync_service.on_item_changed(session, item)
            session.commit()
        except Exception:
            session.rollback()
        finally:
            session.close()

    def _resync_affected_items(
        self, session, affected_ids: set[int],
    ) -> None:
        """Refresh in-memory state + rewrite `.txt` for the items that a
        bulk DB action just touched.

        The naive loop — walk every loaded item, call sync_from_db, call
        _serialize_and_save — freezes the UI on large datasets (~9k
        items × 3 DB queries × file write + cascade).

        This helper iterates ONLY the items the bulk action touched and
        suppresses the .changed cascade with `blockSignals` so the
        post-action `.txt` write doesn't trigger a redundant reconcile.
        """
        if not affected_ids:
            return
        for it in self.collection.get_all_items_flat():
            if it.record_id is None or it.record_id not in affected_ids:
                continue
            it.sync_from_db(session)
            # Signals blocked so .changed → _sync_item_to_db cascade is
            # skipped — the DB is already authoritative after the bulk
            # action's commit.
            it.blockSignals(True)
            try:
                it._serialize_and_save()
            finally:
                it.blockSignals(False)

    def _reconcile_items_sync(self, items, *, default_state: str = "manual"):
        """Run the initial reconciliation on the main thread (used by the
        single-directory load path which doesn't go through
        DirectoryLoadWorker). `default_state` (Q7) is applied to images
        whose `image_record` is being created for the first time."""
        if not items:
            return
        session = self._open_db_session()
        if session is None:
            return
        try:
            from src.services import image_sync_service
            image_sync_service.reconcile_items(
                session, items, default_new_image_state=default_state,
            )
            session.commit()
        except Exception:
            session.rollback()
        finally:
            session.close()

    # ------------------------------------------------------------------
    # Subdirectory / selection
    # ------------------------------------------------------------------

    def on_subdirectories_selected(self, names: list[str]):
        """Multi-select handler. Single-select still routes through
        on_subdirectory_selected; this only fires when 0 or 2+ items are
        selected so we can show the union (or clear) without double-loading.
        """
        if len(names) <= 1:
            # Single-select path or empty: handled by on_subdirectory_selected
            # or by clearing below.
            if not names:
                # Mirror the empty state into the collection too, so position-
                # based lookups don't return stale items.
                self.collection.select_subdirectories([])
                self.view.thumbnail_pane.set_items([])
                self._selected_indices = []
                self._primary_index = -1
                self.view.caption_pane.clear()
                self._update_stats()
            return

        # Union via the collection so `_displayed_items` matches what the
        # thumbnail pane is showing. (Without this, `get_displayed_items()`
        # returns the previously-active subdir's items and any index-based
        # selection lookups land on the wrong CaptionItem.)
        items = self.collection.select_subdirectories(names)
        self.view.search_bar.clear()
        self.view.thumbnail_pane.set_search_mode(True)
        self.view.thumbnail_pane.set_items(items)
        self._selected_indices = []
        self._primary_index = -1
        self.view.caption_pane.clear()
        self._refresh_review_badges_for_displayed()
        self._update_stats()

    def on_subdirectory_selected(self, name: str):
        items = self.collection.select_subdirectory(name)
        self.view.search_bar.clear()
        self.view.thumbnail_pane.set_search_mode(False)
        self.view.thumbnail_pane.set_items(items)
        self._selected_indices = []
        self._primary_index = -1
        self.view.caption_pane.clear()
        if items:
            index = self.view.thumbnail_pane.list_view.model().index(0, 0)
            self.view.thumbnail_pane.list_view.selectionModel().select(
                index, self.view.thumbnail_pane.list_view.selectionModel().SelectionFlag.ClearAndSelect
            )
        self._refresh_review_badges_for_displayed()
        self._update_stats()

    def _is_multi_select(self) -> bool:
        return len(self._selected_indices) > 1

    def _get_selected_items(self):
        displayed = self.collection.get_displayed_items()
        return [displayed[i] for i in self._selected_indices if 0 <= i < len(displayed)]

    def _get_common_tags(self, items: list) -> list[str]:
        if not items:
            return []
        tag_sets = [{t.lower() for t in item.tags} for item in items]
        common_lower = tag_sets[0]
        for s in tag_sets[1:]:
            common_lower &= s
        return [t for t in items[0].tags if t.lower() in common_lower]

    def _compute_tag_sections(self, items: list):
        """Partition tags across selected items into:
            common   = on every item (sorted by first-seen tag order)
            majority = on ≥75% but not all
            minority = on >0 and <25% (1 image counts as minority too)
        Returns (common, majority, minority, n_items). Each majority /
        minority entry is `(canonical_cased_tag, count)`. Case-insensitive
        bucketing; canonical case = first-seen capitalisation."""
        if not items:
            return [], [], [], 0
        from collections import Counter
        n = len(items)
        counts: Counter = Counter()
        case_map: dict[str, str] = {}
        first_seen_order: list[str] = []
        for it in items:
            for tag in it.tags:
                lower = tag.lower()
                if lower not in case_map:
                    case_map[lower] = tag
                    first_seen_order.append(lower)
                counts[lower] += 1
        common: list[str] = []
        majority: list[tuple[str, int]] = []
        minority: list[tuple[str, int]] = []
        threshold = 0.75 * n
        for lower in first_seen_order:
            cnt = counts[lower]
            entry = (case_map[lower], cnt)
            if cnt == n:
                common.append(case_map[lower])
            elif cnt >= threshold:
                majority.append(entry)
            else:
                minority.append(entry)
        # Sort majority by count desc; minority by count asc.
        majority.sort(key=lambda x: -x[1])
        minority.sort(key=lambda x: x[1])
        return common, majority, minority, n

    def _refresh_common_tags(self):
        items = self._get_selected_items()
        common, majority, minority, n = self._compute_tag_sections(items)
        if majority or minority:
            self.view.caption_pane.set_tags_multi(
                common, majority, minority, n,
            )
        else:
            self.view.caption_pane.set_tags(common)

    def on_apply_majority_to_remaining(self, tag: str):
        """Multi-select 'Apply to remaining' on a majority-section tag:
        add the tag to every selected item that doesn't already have it
        (case-insensitive match). No-op if not in multi-select."""
        if not self._is_multi_select():
            return
        target_lower = (tag or "").lower()
        if not target_lower:
            return
        items = self._get_selected_items()
        added = 0
        for it in items:
            if any(t.lower() == target_lower for t in it.tags):
                continue
            if it.add_tag(tag):
                added += 1
        if added:
            self._upsert_user_tag(tag)
            self.tag_vocab.add_tag(tag)
            for idx in self._selected_indices:
                item = self.collection.get_item(idx)
                if item is not None:
                    self.view.thumbnail_pane.update_preview(
                        idx, item.thumbnail_preview,
                    )
            self._refresh_common_tags()
            self._invalidate_suggestion_cache()
            self._refresh_completer_from_user_tags()

    def on_remove_minority_from_all(self, tag: str):
        """Multi-select 'Remove from all that have it' on a minority tag:
        strip the tag from every selected item where it appears."""
        if not self._is_multi_select():
            return
        target_lower = (tag or "").lower()
        if not target_lower:
            return
        items = self._get_selected_items()
        removed_any = False
        for it in items:
            tags = list(it.tags)
            new_tags = [t for t in tags if t.lower() != target_lower]
            if len(new_tags) != len(tags):
                it.tags = new_tags
                removed_any = True
        if removed_any:
            self.tag_vocab.remove_tag(tag)
            for idx in self._selected_indices:
                item = self.collection.get_item(idx)
                if item is not None:
                    self.view.thumbnail_pane.update_preview(
                        idx, item.thumbnail_preview,
                    )
            self._refresh_common_tags()

    def on_selection_changed(self, indices: list[int]):
        self.view.caption_pane.tag_entry.clear()
        self._selected_indices = indices
        # Bump epoch + (re)start the dwell timer. Multi-select and empty
        # selection cancel any pending dwell — review only applies to a
        # single-image hold.
        self._review_epoch += 1
        if not indices or len(indices) > 1:
            self._pending_review = None
            self._review_timer.stop()
        if indices:
            self._primary_index = indices[0]
            item = self.collection.get_item(self._primary_index)
            if item:
                self.view.display_image(item.image_path)
                if len(indices) == 1:
                    self._schedule_review_dwell(self._primary_index, item)
            if self._is_multi_select():
                items = self._get_selected_items()
                common, majority, minority, n = self._compute_tag_sections(items)
                if majority or minority:
                    self.view.caption_pane.set_tags_multi(
                        common, majority, minority, n,
                    )
                else:
                    self.view.caption_pane.set_tags(common)
                self.view.caption_pane.set_caption("")
                self.view.caption_pane.set_caption_enabled(False)
            elif item:
                # Route through _render_active_item so unmatched-autotag
                # rows and unknown-user-tag highlighting always follow the
                # user as they click around.
                self._render_active_item()
            # On every new active-thumbnail change, snap the tag list
            # back to the top so the user starts at row 0 of the new
            # image instead of inheriting the previous image's scroll.
            self.view.caption_pane.scroll_tag_list_to_top()
        else:
            self._primary_index = -1
            self.view.display_image(None)
            self.view.caption_pane.clear()
            self.view.caption_pane.set_caption_enabled(True)
        self._update_stats()

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def on_search(self, pattern: str, restrict: bool,
                  search_writeable: bool = True,
                  search_non_writeable: bool = True,
                  search_captions: bool = True):
        if not pattern:
            self.on_search_reset()
            return
        # Validate regex before launching worker
        try:
            re.compile(pattern)
        except re.error:
            return

        active_sub = self.collection.active_subdirectory
        sub_items = (
            self.collection._all_items.get(active_sub, [])
            if restrict and active_sub else None
        )

        self._search_progress = QProgressDialog(
            "Searching...", None, 0, 0, self.view
        )
        self._search_progress.setWindowTitle("Search")
        self._search_progress.setWindowModality(Qt.WindowModality.WindowModal)
        self._search_progress.setMinimumDuration(200)

        self._search_worker = SearchWorker(
            self.collection.get_all_items_flat(),
            pattern, restrict, active_sub, sub_items,
            search_writeable=search_writeable,
            search_non_writeable=search_non_writeable,
            search_captions=search_captions,
        )
        self._search_worker.search_complete.connect(self._on_search_finished)
        self._search_worker.start()

    def _on_search_finished(self, results: list, pattern: str, restrict):
        self._search_progress.close()
        self.collection._displayed_items = results
        self.collection._active_query = pattern
        if not restrict:
            self.collection._active_subdirectory = None
        self.collection.items_changed.emit()

        self.view.thumbnail_pane.set_search_mode(not restrict)
        self.view.thumbnail_pane.set_items(results)
        self._selected_indices = []
        self._primary_index = -1
        self.view.caption_pane.clear()
        self._update_stats()

    def on_search_reset(self):
        self.collection.clear_search()
        items = self.collection.get_displayed_items()
        self.view.thumbnail_pane.set_search_mode(False)
        self.view.thumbnail_pane.set_items(items)
        self._update_stats()

    # ------------------------------------------------------------------
    # Delete images
    # ------------------------------------------------------------------

    def on_delete_images(self, indices: list[int]):
        displayed = self.collection.get_displayed_items()
        items = [displayed[i] for i in indices if 0 <= i < len(displayed)]
        if not items:
            return

        count = len(items)
        msg = f"Delete {count} image{'s' if count > 1 else ''} and associated caption file{'s' if count > 1 else ''}?\n\nThis cannot be undone."
        reply = QMessageBox.question(
            self.view, "Confirm Delete", msg,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        for item in items:
            try:
                os.remove(item.image_path)
            except OSError:
                pass
            try:
                if item.caption_path.exists():
                    os.remove(item.caption_path)
            except OSError:
                pass
            for tag in item.tags:
                self.tag_vocab.remove_tag(tag)

        self.collection.remove_items(items)
        self.view.thumbnail_pane.set_items(self.collection.get_displayed_items())
        self._selected_indices = []
        self._primary_index = -1
        self.view.display_image(None)
        self.view.caption_pane.clear()
        self._refresh_subdir_counts()
        self._update_stats()

    # ------------------------------------------------------------------
    # Drag-and-drop: thumbnails → subdirectory pane (file move)
    # ------------------------------------------------------------------

    def on_thumbnails_dropped_on_subdir(
        self, target_subdir: str, indices: list[int],
    ):
        """Confirm + execute a move of `indices` (positions in the
        currently-displayed thumbnail list) into `target_subdir/` under
        the active root. Always Move; never Copy."""
        if not target_subdir or not indices:
            return
        displayed = self.collection.get_displayed_items()
        items = [
            displayed[i] for i in indices
            if 0 <= i < len(displayed)
            and displayed[i].subdirectory != target_subdir
        ]
        if not items:
            return

        count = len(items)
        msg = (
            f"Move {count} image{'s' if count > 1 else ''} to "
            f"'{target_subdir}/'? This also moves the .txt sidecars "
            f"and updates the database."
        )
        reply = QMessageBox.question(
            self.view, "Move images", msg,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        try:
            target_path = self.directory.get_subdirectory_path(target_subdir)
        except Exception as e:
            QMessageBox.warning(
                self.view, "Move failed",
                f"Could not resolve target directory '{target_subdir}': {e}",
            )
            return

        from src.services import image_move_service
        session = self._open_db_session()
        try:
            result = image_move_service.move_items(
                items, target_path, target_subdir, session,
            )
            if session is not None:
                session.commit()
        except Exception:
            if session is not None:
                session.rollback()
            raise
        finally:
            if session is not None:
                session.close()

        for moved in result.moved:
            self.collection.move_item(moved, target_subdir)

        # Re-derive `_displayed_items` against the current subdir-pane
        # selection. `move_item` only rebuckets `_all_items`; without this
        # step the thumbnail list would still hold references to the moved
        # items and they'd visually linger in their old position.
        # Search mode is left alone: moved items still match the search
        # text, so the search results don't need to change.
        if not self.collection.active_query:
            selected_subdirs = self.view.subdirectory_pane.get_all_selected()
            if len(selected_subdirs) == 1:
                self.collection.select_subdirectory(selected_subdirs[0])
            elif len(selected_subdirs) > 1:
                self.collection.select_subdirectories(selected_subdirs)

        # Drop selection / preview because the moved items are no longer
        # in the displayed list (when their new subdir isn't selected).
        self.view.thumbnail_pane.set_items(self.collection.get_displayed_items())
        self._selected_indices = []
        self._primary_index = -1
        self.view.display_image(None)
        self.view.caption_pane.clear()
        self._refresh_subdir_counts()
        self._refresh_subdir_highlights()
        self._update_stats()

        if result.collisions or result.failed:
            QMessageBox.warning(
                self.view, "Move complete with issues", result.summary(),
            )

    # ------------------------------------------------------------------
    # State-aware tag-action dispatcher (spec §7.7 / §5.7 / §5.8)
    # ------------------------------------------------------------------

    def _is_name_on_whitelist(self, name: str) -> bool:
        """Lookup installed on the caption pane. Hides Add/Map-to-whitelist
        items in the right-click menu when the tag is already a whitelist
        entry (manual stays manual per Q6)."""
        if not name:
            return False
        session = self._open_db_session()
        if session is None:
            return False
        try:
            from src.repositories import user_tag_repo
            return user_tag_repo.get_by_name(session, name) is not None
        finally:
            session.close()

    def _model_label_for_id(self, model_id):
        """Lookup installed on the caption pane. Builds whitelist
        annotation `(<model>)`."""
        if model_id is None:
            return None
        session = self._open_db_session()
        if session is None:
            return None
        try:
            from src.db.schema import Model
            from sqlalchemy import select
            row = session.execute(
                select(Model).where(Model.id == int(model_id))
            ).scalar_one_or_none()
            if row is None:
                return None
            return row.display_name or row.name
        finally:
            session.close()

    def _loaded_image_ids(self) -> list[int]:
        return [
            it.record_id for it in self.collection.get_all_items_flat()
            if it.record_id is not None
        ]

    def _resolve_state_row(self, item, tag_text: str):
        """Open a session, read the current state of `tag_text` on `item`,
        return (session, row) or (None, None) on failure. Caller owns the
        session and must close it."""
        if item.record_id is None:
            return None, None
        session = self._open_db_session()
        if session is None:
            return None, None
        from src.repositories import image_tag_repo
        row = image_tag_repo.get_row_by_name(session, item.record_id, tag_text)
        return session, row

    def on_tag_action(self, tag_text: str, action_id: str):
        """Single entry point for every per-row state action emitted by
        the caption pane (spec §7.7). Dispatches to the appropriate
        tag_state_service method based on (current state, action_id)."""
        if self._primary_index < 0:
            return
        item = self.collection.get_item(self._primary_index)
        if item is None:
            return
        dispatch = {
            "delete": self._action_delete,
            "delete_key": self._action_delete_key,
            "block": self._action_block,
            "unblock": self._action_unblock,
            "blacklist": self._action_blacklist,
            "individually_accept": self._action_individually_accept,
            "map_to_individually_accept": self._action_map_to_individually_accept,
            "add_to_whitelist": self._action_add_to_whitelist,
            "map_to_whitelist": self._action_map_to_whitelist,
            "delete_from_whitelist": self._action_delete_from_whitelist,
        }
        fn = dispatch.get(action_id)
        if fn is None:
            return
        fn(item, tag_text)

    def on_tag_multi_action(self, tags: list, action_id: str):
        """Multi-row dispatcher. Handles `delete` (right-click bulk delete,
        confirmation + hard-delete) and `delete_key` (Delete-key fast path,
        per-state demote without confirmation)."""
        if self._primary_index < 0:
            return
        item = self.collection.get_item(self._primary_index)
        if item is None or not tags:
            return
        if action_id not in ("delete", "delete_key"):
            return
        from src.services import tag_state_service
        from src.repositories import image_tag_repo, image_unmatched_dismissed_repo
        if action_id == "delete":
            from PyQt6.QtWidgets import QMessageBox
            reply = QMessageBox.question(
                self.view, "Delete tags",
                f"Delete {len(tags)} tag(s) from this image?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        session = self._open_db_session()
        if session is None or item.record_id is None:
            return
        try:
            if action_id == "delete":
                for tag_text in tags:
                    tag_state_service.delete_tag(
                        session, item.record_id, tag_text,
                    )
            else:
                for tag_text in tags:
                    row = image_tag_repo.get_row_by_name(
                        session, item.record_id, tag_text,
                    )
                    if row is None:
                        continue
                    if row.state == "whitelist":
                        tag_state_service.block_per_image(
                            session, item.record_id, tag_text,
                        )
                    elif row.state == "individually_accepted":
                        tag_state_service.demote_to_unmatched(
                            session, item.record_id, tag_text,
                        )
                    elif row.state == "unmatched":
                        raw = row.raw_tag or tag_text
                        tag_state_service.delete_tag(
                            session, item.record_id, tag_text,
                        )
                        image_unmatched_dismissed_repo.add(
                            session, item.record_id, raw,
                        )
                    else:
                        tag_state_service.delete_tag(
                            session, item.record_id, tag_text,
                        )
            session.commit()
            item.sync_from_db(session)
        except Exception:
            session.rollback()
        finally:
            session.close()
        item._serialize_and_save()
        self._refresh_indicators_for(item)
        self._render_active_item()

    # --- Per-action helpers --------------------------------------------------

    def _action_delete(self, item, tag_text: str):
        """Spec §5.7 †/‡/§ — Delete behavior is state-dependent."""
        session, row = self._resolve_state_row(item, tag_text)
        if session is None or row is None:
            if session is not None:
                session.close()
            return
        state = row.state
        try:
            if state == "manual":
                self._delete_manual(session, item, tag_text)
            elif state == "whitelist":
                self._delete_whitelist_with_dialog(session, item, tag_text)
            elif state == "individually_accepted":
                self._delete_simple(session, item, tag_text)
            elif state == "individually_blocked":
                self._delete_simple(session, item, tag_text)
            elif state == "unmatched":
                self._delete_unmatched_with_dismiss(session, item, tag_text, row)
        finally:
            session.close()
        item._serialize_and_save()
        self._refresh_indicators_for(item)
        self._render_active_item()
        self._invalidate_suggestion_cache()

    def _action_delete_key(self, item, tag_text: str):
        """Delete-key fast path: demote one rank without prompting.
        manual is hard-deleted; whitelist → individually_blocked and
        individually_accepted → unmatched on this image only; already-bottom
        states (individually_blocked, unmatched) hard-delete with the same
        side effects as `_action_delete`."""
        from src.services import tag_state_service
        session, row = self._resolve_state_row(item, tag_text)
        if session is None or row is None:
            if session is not None:
                session.close()
            return
        state = row.state
        try:
            if state == "manual":
                self._delete_simple(session, item, tag_text)
            elif state == "whitelist":
                tag_state_service.block_per_image(
                    session, item.record_id, tag_text,
                )
                session.commit()
                item.sync_from_db(session)
            elif state == "individually_accepted":
                tag_state_service.demote_to_unmatched(
                    session, item.record_id, tag_text,
                )
                session.commit()
                item.sync_from_db(session)
            elif state == "individually_blocked":
                self._delete_simple(session, item, tag_text)
            elif state == "unmatched":
                self._delete_unmatched_with_dismiss(
                    session, item, tag_text, row,
                )
        finally:
            session.close()
        item._serialize_and_save()
        self._refresh_indicators_for(item)
        self._render_active_item()
        self._invalidate_suggestion_cache()

    def _delete_simple(self, session, item, tag_text: str):
        from src.services import tag_state_service
        tag_state_service.delete_tag(session, item.record_id, tag_text)
        session.commit()
        item.sync_from_db(session)

    def _delete_manual(self, session, item, tag_text: str):
        """§5.7 † — if the name is on the whitelist AND ≥1 loaded image
        carries a whitelist row for it, prompt the user."""
        from src.repositories import user_tag_repo, image_tag_repo
        from src.repositories.image_tag_repo import STATE_WHITELIST
        ut = user_tag_repo.get_by_name(session, tag_text)
        affected = 0
        if ut is not None:
            ids = self._loaded_image_ids()
            if ids:
                rows = image_tag_repo.find_across(
                    session, ids, tag_text, states=(STATE_WHITELIST,),
                )
                affected = len(rows)
        if affected > 0:
            from PyQt6.QtWidgets import QMessageBox
            box = QMessageBox(self.view)
            box.setIcon(QMessageBox.Icon.Question)
            box.setWindowTitle("Delete tag")
            box.setText(
                f'"{tag_text}" is on the whitelist and would be re-added '
                "by the next tagger run on this image.\n\nWhat would you "
                "like to do?"
            )
            just_btn = box.addButton(
                "Just delete", QMessageBox.ButtonRole.AcceptRole,
            )
            block_btn = box.addButton(
                "Delete and individually block",
                QMessageBox.ButtonRole.AcceptRole,
            )
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            clicked = box.clickedButton()
            if clicked is just_btn:
                self._delete_simple(session, item, tag_text)
            elif clicked is block_btn:
                # Delete from manual and insert as individually_blocked
                # so a future tagger run won't re-add it on this image.
                from src.services import tag_state_service
                from src.repositories.image_tag_repo import (
                    STATE_INDIV_BLOCKED,
                )
                tag_state_service.delete_tag(
                    session, item.record_id, tag_text,
                )
                image_tag_repo.set_state(
                    session, item.record_id, tag_text, STATE_INDIV_BLOCKED,
                    origin="autotag", raw_tag=tag_text,
                    user_tag_id=ut.id if ut else None,
                )
                session.commit()
                item.sync_from_db(session)
            # Cancel → no-op.
        else:
            self._delete_simple(session, item, tag_text)

    def _delete_whitelist_with_dialog(self, session, item, tag_text: str):
        """§5.7 ‡ — three-radio dialog."""
        from PyQt6.QtWidgets import (
            QDialog, QDialogButtonBox, QVBoxLayout, QRadioButton, QLabel,
        )
        ids = self._loaded_image_ids()
        # Count affected for the dialog message.
        from src.repositories import image_tag_repo
        from src.repositories.image_tag_repo import (
            STATE_INDIV_ACCEPTED, STATE_INDIV_BLOCKED, STATE_UNMATCHED,
            STATE_WHITELIST,
        )
        wl_rows = image_tag_repo.find_across(
            session, ids, tag_text, states=(STATE_WHITELIST,),
        )
        n_affected = len(wl_rows)

        dlg = QDialog(self.view)
        dlg.setWindowTitle(f'Delete "{tag_text}"')
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel(
            f'"{tag_text}" is on the whitelist. It currently appears as '
            f'a whitelist tag on {n_affected} loaded image(s).\n\n'
            "Choose how to handle the deletion:"
        ))
        r1 = QRadioButton("Just this image — individually block")
        r2 = QRadioButton(
            "Everywhere — keep current images tagged (demote others to accepted)"
        )
        r3 = QRadioButton("Everywhere — hard-delete from all images")
        r1.setChecked(True)
        lay.addWidget(r1)
        lay.addWidget(r2)
        lay.addWidget(r3)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel,
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        lay.addWidget(buttons)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        from src.services import tag_state_service
        affected_ids: set[int] = set()
        if r1.isChecked():
            tag_state_service.block_per_image(
                session, item.record_id, tag_text,
            )
            affected_ids = {item.record_id}
        elif r2.isChecked():
            summary = tag_state_service.delete_whitelist_globally(
                session, tag_text,
                loaded_image_ids=ids,
                sub_mode="demote_others",
            )
            affected_ids = {c.image_id for c in summary.changes}
        else:
            summary = tag_state_service.delete_whitelist_globally(
                session, tag_text,
                loaded_image_ids=ids,
                sub_mode="hard_delete",
            )
            affected_ids = {c.image_id for c in summary.changes}
        session.commit()
        self._resync_affected_items(session, affected_ids)
        self._refresh_completer_from_user_tags()

    def _delete_unmatched_with_dismiss(self, session, item, tag_text: str, row):
        """§5.7 § — delete + write image_unmatched_dismissed so the next
        tagger run on this image doesn't re-introduce."""
        from src.repositories import image_unmatched_dismissed_repo
        from src.services import tag_state_service
        raw = row.raw_tag or tag_text
        tag_state_service.delete_tag(session, item.record_id, tag_text)
        image_unmatched_dismissed_repo.add(session, item.record_id, raw)
        session.commit()
        item.sync_from_db(session)

    def _action_block(self, item, tag_text: str):
        session = self._open_db_session()
        if session is None or item.record_id is None:
            return
        try:
            from src.services import tag_state_service
            tag_state_service.block_per_image(
                session, item.record_id, tag_text,
            )
            session.commit()
            item.sync_from_db(session)
        finally:
            session.close()
        item._serialize_and_save()
        self._refresh_indicators_for(item)
        self._render_active_item()

    def _action_unblock(self, item, tag_text: str):
        session = self._open_db_session()
        if session is None or item.record_id is None:
            return
        try:
            from src.services import tag_state_service
            tag_state_service.unblock_per_image(
                session, item.record_id, tag_text,
            )
            session.commit()
            item.sync_from_db(session)
        finally:
            session.close()
        item._serialize_and_save()
        self._refresh_indicators_for(item)
        self._render_active_item()

    def _action_individually_accept(self, item, tag_text: str):
        """`a`-key path / right-click "Individually accept". Single image.
        If an IA mapping exists for the raw, the row lands at IA with
        the mapped canonical; otherwise it lands at IA with raw as
        canonical (today's behavior). No cross-image confirm dialog —
        cross-image promotion is the explicit job of "Map to
        individually accept…"."""
        session = self._open_db_session()
        if session is None or item.record_id is None:
            return
        try:
            from src.services import tag_state_service
            tag_state_service.accept_unmatched(
                session, item.record_id, tag_text,
            )
            session.commit()
            item.sync_from_db(session)
        finally:
            session.close()
        item._serialize_and_save()
        self._refresh_indicators_for(item)
        self._render_active_item()

    def _action_map_to_individually_accept(self, item, tag_text: str):
        """Right-click "Map to individually accept…". Opens a dialog
        autocompleting against existing IA-tier canonical names. On
        accept, registers the `raw_tag → canonical_name` IA mapping
        AND promotes only THIS one row to IA (with the chosen canonical
        as tag_text). Other images' matching unmatched rows are left
        as-is — the mapping is registered so a subsequent 'a' on those
        rows will pick up the canonical automatically. Inline-rejects
        names that already exist at whitelist tier."""
        from PyQt6.QtWidgets import (
            QCompleter, QDialog, QDialogButtonBox, QLabel, QLineEdit,
            QMessageBox, QVBoxLayout,
        )
        from PyQt6.QtCore import Qt as _Qt

        session = self._open_db_session()
        if session is None:
            return
        from src.repositories import user_tag_repo
        ia_names = user_tag_repo.all_names(
            session, tier="individually_accepted",
        )
        session.close()

        dlg = QDialog(self.view)
        dlg.setWindowTitle("Map to individually accept")
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel(
            f'Map "{tag_text}" to which individually-accepted name? '
            "Existing IA names autocomplete; type a new name to create one."
        ))
        edit = QLineEdit(tag_text)
        comp = QCompleter(ia_names, dlg)
        comp.setCaseSensitivity(_Qt.CaseSensitivity.CaseInsensitive)
        comp.setFilterMode(_Qt.MatchFlag.MatchContains)
        edit.setCompleter(comp)
        lay.addWidget(edit)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel,
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        lay.addWidget(buttons)
        edit.selectAll()
        edit.setFocus()
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        chosen = edit.text().strip()
        if not chosen:
            return

        session = self._open_db_session()
        if session is None or item.record_id is None:
            if session is not None:
                session.close()
            return
        try:
            from src.repositories import image_tag_repo
            from src.services import tag_state_service
            row = image_tag_repo.get_row_by_name(
                session, item.record_id, tag_text,
            )
            raw_tag = (row.raw_tag if row and row.raw_tag else tag_text)
            try:
                tag_state_service.create_ia_mapping(
                    session, raw_tag=raw_tag, canonical_name=chosen,
                )
            except tag_state_service.ConflictingTierError as e:
                QMessageBox.warning(
                    self.view, "Map to individually accept", str(e),
                )
                return
            # Apply IA to THIS row only. `accept_unmatched` will pick
            # up the mapping we just created and use the canonical name.
            tag_state_service.accept_unmatched(
                session, item.record_id, raw_tag,
            )
            session.commit()
            item.sync_from_db(session)
        finally:
            session.close()
        item._serialize_and_save()
        self._refresh_indicators_for(item)
        self._invalidate_suggestion_cache()
        self._refresh_completer_from_user_tags()
        self._render_active_item()

    def _other_image_promote_count(
        self, session, *, match_kind: str, match_value: str,
        exclude_id: int,
    ) -> int:
        """Count rows on loaded images other than `exclude_id` that are in
        `unmatched` or `individually_accepted` and match either `tag_text`
        (match_kind='name') or `raw_tag` (match_kind='raw'). Used to
        decide whether to prompt before a cross-image whitelist promotion;
        individually_blocked rows are intentionally excluded because the
        service layer leaves them alone (the user already rejected them
        per image)."""
        from sqlalchemy import select, func
        from src.db.schema import ImageTag
        from src.repositories.image_tag_repo import (
            STATE_INDIV_ACCEPTED, STATE_UNMATCHED,
        )
        ids = [i for i in self._loaded_image_ids() if i != exclude_id]
        if not ids or not match_value:
            return 0
        col = ImageTag.tag_text if match_kind == "name" else ImageTag.raw_tag
        return int(session.execute(
            select(func.count()).select_from(ImageTag).where(
                ImageTag.image_id.in_(ids),
                func.lower(col) == match_value.lower(),
                ImageTag.state.in_((STATE_UNMATCHED, STATE_INDIV_ACCEPTED)),
            )
        ).scalar() or 0)

    def _action_add_to_whitelist(self, item, tag_text: str):
        """Promote across the loaded dataset. Confirm with the user only
        when the promotion will affect rows on other images; the count is
        of `unmatched` + `individually_accepted` rows (matching `tag_text`)
        on those other images. individually_blocked rows are left alone."""
        session = self._open_db_session()
        if session is None:
            return
        try:
            n_other = self._other_image_promote_count(
                session, match_kind="name", match_value=tag_text,
                exclude_id=item.record_id,
            )
            if n_other > 0:
                from PyQt6.QtWidgets import QMessageBox
                reply = QMessageBox.question(
                    self.view, "Add to whitelist",
                    f"{n_other} matching autotag(s) on other loaded "
                    "images will be promoted to the whitelist. Continue?",
                    QMessageBox.StandardButton.Yes
                    | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes,
                )
                if reply != QMessageBox.StandardButton.Yes:
                    return
            from src.services import tag_state_service
            summary = tag_state_service.promote_to_whitelist(
                session, tag_text,
                loaded_image_ids=self._loaded_image_ids(),
            )
            session.commit()
            self._resync_affected_items(
                session, {c.image_id for c in summary.changes},
            )
        finally:
            session.close()
        self._refresh_completer_from_user_tags()
        self._invalidate_suggestion_cache()
        self._render_active_item()

    def _action_map_to_whitelist(self, item, tag_text: str):
        """Open the Map-to-whitelist dialog with `tag_text` pre-filled
        and selected (per §5.8 `a` rule on individually_accepted rows).
        The line edit autocompletes against existing whitelist names; the
        user can accept the current name (which adds it to the whitelist
        as a new entry) or type a different existing name."""
        from PyQt6.QtWidgets import (
            QCompleter, QDialog, QDialogButtonBox, QLabel, QLineEdit,
            QVBoxLayout,
        )
        from PyQt6.QtCore import Qt as _Qt

        session = self._open_db_session()
        if session is None:
            return
        from src.repositories import user_tag_repo
        names = user_tag_repo.all_names(session)
        session.close()

        dlg = QDialog(self.view)
        dlg.setWindowTitle("Map to whitelist")
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel(
            f'Map "{tag_text}" to which whitelist tag? '
            "Existing names autocomplete; type a new name to create one."
        ))
        edit = QLineEdit(tag_text)
        comp = QCompleter(names, dlg)
        comp.setCaseSensitivity(_Qt.CaseSensitivity.CaseInsensitive)
        comp.setFilterMode(_Qt.MatchFlag.MatchContains)
        edit.setCompleter(comp)
        lay.addWidget(edit)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel,
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        lay.addWidget(buttons)
        edit.selectAll()
        edit.setFocus()
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        chosen = edit.text().strip()
        if not chosen:
            return

        ids = self._loaded_image_ids()
        # Resolve the raw_tag: for unmatched / individually_accepted rows
        # the raw is in image_tag.raw_tag. Look it up.
        session = self._open_db_session()
        if session is None:
            return
        try:
            from src.repositories import image_tag_repo
            from src.services import tag_state_service
            row = image_tag_repo.get_row_by_name(
                session, item.record_id, tag_text,
            )
            raw_tag = (row.raw_tag if row and row.raw_tag else tag_text)
            n_other = self._other_image_promote_count(
                session, match_kind="raw", match_value=raw_tag,
                exclude_id=item.record_id,
            )
            if n_other > 0:
                from PyQt6.QtWidgets import QMessageBox
                reply = QMessageBox.question(
                    self.view, "Map to whitelist",
                    f'{n_other} matching autotag(s) on other loaded '
                    f'images will be mapped from "{raw_tag}" → '
                    f'"{chosen}" and promoted to the whitelist. Continue?',
                    QMessageBox.StandardButton.Yes
                    | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes,
                )
                if reply != QMessageBox.StandardButton.Yes:
                    return
            summary = tag_state_service.map_to_whitelist(
                session, raw_tag, chosen,
                model_id=self._tagger_model_id,
                loaded_image_ids=ids,
            )
            session.commit()
            self._resync_affected_items(
                session, {c.image_id for c in summary.changes},
            )
        finally:
            session.close()
        self._refresh_completer_from_user_tags()
        self._invalidate_suggestion_cache()
        self._render_active_item()

    def _action_delete_from_whitelist(self, item, tag_text: str):
        """§5.7 — Delete from whitelist. Three sub-modes:
        demote_others (whitelist rows → individually_accepted),
        demote_to_unmatched (all autotag-origin rows → unmatched, manual
        rows untouched), and hard_delete (drop every row)."""
        from PyQt6.QtWidgets import (
            QDialog, QDialogButtonBox, QVBoxLayout, QRadioButton, QLabel,
        )
        ids = self._loaded_image_ids()
        session = self._open_db_session()
        if session is None:
            return
        from src.repositories import image_tag_repo
        from src.repositories.image_tag_repo import STATE_WHITELIST
        wl_rows = image_tag_repo.find_across(
            session, ids, tag_text, states=(STATE_WHITELIST,),
        )
        n_affected = len(wl_rows)
        session.close()

        dlg = QDialog(self.view)
        dlg.setWindowTitle(f'Delete "{tag_text}" from whitelist')
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel(
            f'"{tag_text}" currently appears on {n_affected} loaded image(s) '
            "as a whitelist tag. Choose how to deal with the existing rows:"
        ))
        r1 = QRadioButton(
            "Keep current images tagged (demote others to individually accepted)"
        )
        r2 = QRadioButton(
            "Demote all autotagged instances to unmatched "
            "(keep manually-tagged instances intact)"
        )
        r3 = QRadioButton("Hard-delete from all images")
        r1.setChecked(True)
        lay.addWidget(r1)
        lay.addWidget(r2)
        lay.addWidget(r3)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel,
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        lay.addWidget(buttons)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        if r1.isChecked():
            sub_mode = "demote_others"
        elif r2.isChecked():
            sub_mode = "demote_to_unmatched"
        else:
            sub_mode = "hard_delete"
        session = self._open_db_session()
        if session is None:
            return
        try:
            from src.services import tag_state_service
            summary = tag_state_service.delete_whitelist_globally(
                session, tag_text,
                loaded_image_ids=ids,
                sub_mode=sub_mode,
            )
            session.commit()
            self._resync_affected_items(
                session, {c.image_id for c in summary.changes},
            )
        finally:
            session.close()
        self._refresh_completer_from_user_tags()
        self._invalidate_suggestion_cache()
        self._render_active_item()

    def _action_blacklist(self, item, tag_text: str):
        from PyQt6.QtWidgets import QMessageBox
        ids = self._loaded_image_ids()
        reply = QMessageBox.question(
            self.view, "Blacklist tag",
            f'Blacklist "{tag_text}"?\n\n'
            f"Future tagger runs across the dataset will ignore it, "
            f"and every matching row across the {len(ids)} loaded "
            f"image(s) will be deleted.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        session = self._open_db_session()
        if session is None:
            return
        try:
            from src.services import tag_state_service
            # Resolve raw_tag: for autotag-origin rows the raw might
            # differ from tag_text.
            from src.repositories import image_tag_repo
            row = image_tag_repo.get_row_by_name(
                session, item.record_id, tag_text,
            )
            raw_tag = row.raw_tag if (row and row.raw_tag) else tag_text
            summary = tag_state_service.blacklist_raw(
                session, raw_tag, loaded_image_ids=ids,
            )
            session.commit()
            self._resync_affected_items(
                session, {c.image_id for c in summary.changes},
            )
        finally:
            session.close()
        self._render_active_item()

    # ------------------------------------------------------------------
    # Tag editing (legacy entry points kept for tag entry box + reorder
    # + rename signals — these stay synchronous and small)
    # ------------------------------------------------------------------

    def on_tag_added(self, tag: str):
        """Tag-entry-box / completer → add `tag` as manual on the active
        image(s). Per Q7 (whitelist-purity invariant) this does NOT add
        to the whitelist — manual is rank 1 and stands alone."""
        if self._primary_index < 0:
            return
        if self._is_multi_select():
            added_any = False
            for idx in self._selected_indices:
                item = self.collection.get_item(idx)
                if item and item.add_tag(tag):
                    added_any = True
                    self.view.thumbnail_pane.update_preview(idx, item.thumbnail_preview)
                    self._refresh_indicators_for(item)
            if added_any:
                self.tag_vocab.add_tag(tag)
                self._invalidate_suggestion_cache()
                self._refresh_completer_from_user_tags()
            self._refresh_common_tags()
        else:
            item = self.collection.get_item(self._primary_index)
            if item is None:
                return
            if item.add_tag(tag):
                self.tag_vocab.add_tag(tag)
                self._invalidate_suggestion_cache()
                self._refresh_completer_from_user_tags()
                self._render_active_item()
                self.view.thumbnail_pane.update_preview(
                    self._primary_index, item.thumbnail_preview
                )
                self._refresh_indicators_for(item)

        # Per-image dedup: typing a tag whose name is currently in this
        # image's `individually_blocked` bucket should override the block
        # (rank 1 manual > rank 4 blocked). Drop the blocked entry from
        # memory; the next reconcile mirrors the new state.
        self._override_blocked_passthrough_for_typed_tag(tag)

    def _override_blocked_passthrough_for_typed_tag(self, tag: str) -> None:
        """When the user types `tag`, any image whose state for `tag` is
        currently `individually_blocked` is upgraded to `manual` per the
        rank rule (rank 1 wins over rank 4). The dedup pass in
        `image_sync_service._reconcile_tags` handles the actual
        transition automatically when add_tag → _serialize_and_save runs."""
        if not tag:
            return
        # No explicit action needed — the rank rule via dedup handles it.
        # Refresh indicators so the amber-row count stops being shown.
        for it in self._get_selected_items():
            if it.has_blocked_passthrough(tag):
                it.remove_blocked_passthrough(tag)
                self._refresh_indicators_for(it)

    def _upsert_user_tag(self, tag: str):
        """Idempotent: drop into user_tag (case-insensitive). Tolerates the
        DB not being initialized (e.g. tests bypassing init_engine)."""
        session = self._open_db_session()
        if session is None:
            return
        try:
            from src.repositories import user_tag_repo
            user_tag_repo.upsert(session, tag)
            session.commit()
        except Exception:
            session.rollback()
        finally:
            session.close()

    def on_tag_removed(self, index: int):
        if self._primary_index < 0:
            return
        if self._is_multi_select():
            common = self._get_common_tags(self._get_selected_items())
            if index < 0 or index >= len(common):
                return
            tag_to_remove = common[index].lower()
            for idx in self._selected_indices:
                item = self.collection.get_item(idx)
                if item is None:
                    continue
                for i, t in enumerate(item.tags):
                    if t.lower() == tag_to_remove:
                        item.remove_tag(i)
                        self.tag_vocab.remove_tag(t)
                        self.view.thumbnail_pane.update_preview(idx, item.thumbnail_preview)
                        break
            self._refresh_common_tags()
        else:
            item = self.collection.get_item(self._primary_index)
            if item is None:
                return
            removed = item.remove_tag(index)
            self.tag_vocab.remove_tag(removed)
            self._render_active_item()
            self.view.thumbnail_pane.update_preview(
                self._primary_index, item.thumbnail_preview
            )

    def on_tag_renamed(self, index: int, new_name: str):
        if self._primary_index < 0:
            return
        if self._is_multi_select():
            common = self._get_common_tags(self._get_selected_items())
            if index < 0 or index >= len(common):
                return
            old_tag_lower = common[index].lower()
            for idx in self._selected_indices:
                item = self.collection.get_item(idx)
                if item is None:
                    continue
                for i, t in enumerate(item.tags):
                    if t.lower() == old_tag_lower:
                        item.rename_tag(i, new_name)
                        self.view.thumbnail_pane.update_preview(idx, item.thumbnail_preview)
                        break
            self.tag_vocab.rename_tag(common[index], new_name)
            self._refresh_common_tags()
        else:
            item = self.collection.get_item(self._primary_index)
            if item is None:
                return
            old = item.rename_tag(index, new_name)
            self.tag_vocab.remove_tag(old)
            self.tag_vocab.add_tag(new_name)
            self._render_active_item()
            self.view.thumbnail_pane.update_preview(
                self._primary_index, item.thumbnail_preview
            )

    def on_tag_rename_all(self, old_name: str, new_name: str):
        """Rename a tag across every loaded image AND keep the user_tag /
        autotag_mapping repo in lock-step:

        1. Every `.txt` instance of `old_name` becomes `new_name`.
        2. If a `user_tag` row exists for `old_name`, rename or merge it
           into `new_name` (uses `user_tag_repo.merge_into`, which re-points
           every `autotag_mapping.user_tag_id` and `image_tag.user_tag_id`
           that referenced the old row).
        3. Ensure a `user_tag` row exists for `new_name`.
        4. Upsert an `autotag_mapping` (raw_tag=old_name → user_tag=new) so
           future tagger output emitting the old raw auto-matches the new
           user tag — exactly what "the raw tag is associated with the new
           name" requires.
        5. Auto-promote any pre-existing `image_unmatched_autotag` rows
           whose raw_tag matches `old_name` onto the new name across all
           loaded items (no need to re-run the tagger).

        Performance: each in-memory `rename_tag_by_name` emits `.changed`,
        which would normally fire `_sync_item_to_db` and open a fresh DB
        session per item. On a 9k-item dataset that's 9k session opens +
        27k reconcile queries on the UI thread — looks like a hang and
        the user has to force-kill. We block signals during the rename
        loop, batch the reconciles into a single session afterward, and
        let `promote_raw_across_dataset` (which has the same flaw) take
        the same blocked path via the affected-ids fast lane.
        """
        old_name = (old_name or "").strip()
        new_name = (new_name or "").strip()
        if not old_name or not new_name:
            return

        # 1. Rewrite .txt content. Signals blocked → no per-item
        # .changed → _sync_item_to_db cascade. We'll batch-sync below.
        changed_items = []
        for item in self.collection.get_all_items_flat():
            item.blockSignals(True)
            try:
                if item.rename_tag_by_name(old_name, new_name):
                    changed_items.append(item)
            finally:
                item.blockSignals(False)

        # 2-4. user_tag rename/merge + autotag_mapping + batch-reconcile
        # every changed item in a single session.
        session = self._open_db_session()
        if session is not None:
            try:
                from src.repositories import user_tag_repo, autotag_mapping_repo
                from src.services import image_sync_service
                if user_tag_repo.get_by_name(session, old_name) is not None:
                    # Renames in place when target doesn't exist, merges
                    # otherwise. Either way, autotag_mapping rows that were
                    # pointing at the old user_tag now point at the new.
                    user_tag_repo.merge_into(session, old_name, new_name)
                # Make sure the target user_tag exists (for the case where
                # the old name was only in .txt, never in the repo).
                new_ut = user_tag_repo.upsert(session, new_name)
                # If the renamed tag was also a raw_tag (or might be in the
                # future), create/update an explicit NULL-scoped mapping so
                # the next tagger run that emits `old_name` auto-matches to
                # the new user tag.
                autotag_mapping_repo.upsert(
                    session, raw_tag=old_name, user_tag=new_ut,
                    source_model_id=None,
                )
                # Bulk-rename every image_tag row's tag_text BEFORE the
                # per-item reconcile runs. Without this the reconcile
                # sees disk text "new_name" but DB rows at "old_name",
                # creates fresh state='manual' rows at "new_name", and
                # silently demotes the row's state (a real footgun for
                # whitelist + IA rows alike, but invisible until you
                # navigate away and back). Updating in bulk first means
                # the reconcile's quick-path (same names + positions)
                # fires and preserves state in place.
                from sqlalchemy import func, update as sql_update
                from src.db.schema import ImageTag
                session.execute(
                    sql_update(ImageTag)
                    .where(func.lower(ImageTag.tag_text) == old_name.lower())
                    .values(tag_text=new_name)
                )
                # Batch reconcile — one session for all changed items
                # instead of N session opens via the .changed cascade.
                for item in changed_items:
                    if item.record_id is not None:
                        image_sync_service.on_item_changed(session, item)
                session.commit()
            finally:
                session.close()

        # 5. Auto-promote existing unmatched rows.
        self.promote_raw_across_dataset(old_name, new_name)

        self.tag_vocab.rename_tag(old_name, new_name)
        self._invalidate_suggestion_cache()
        self._refresh_completer_from_user_tags()
        # Refresh thumbnail preview text under EVERY displayed thumbnail
        # row that was changed by the rename. Without this, only the
        # active item's caption pane shows the new name — other
        # thumbnails keep their stale preview from set_items.
        self._refresh_previews_for(changed_items)
        if self._primary_index >= 0:
            self._render_active_item()

    def _refresh_previews_for(self, changed_items) -> None:
        """Push fresh preview text into the thumbnail model for each
        currently-displayed item that's in `changed_items`. Items not in
        the displayed list are picked up the next time their subdir is
        selected (set_items re-reads ci.thumbnail_preview)."""
        if not changed_items:
            return
        changed_ids = {id(it) for it in changed_items}
        displayed = self.collection.get_displayed_items()
        for idx, it in enumerate(displayed):
            if id(it) in changed_ids:
                self.view.thumbnail_pane.update_preview(
                    idx, it.thumbnail_preview,
                )

    def on_delete_user_tag_from_repo(self, tag_name: str):
        """Globally delete a user tag: remove from the user_tag repository
        (cascades autotag_mappings + sets image_tag.user_tag_id NULL via FK),
        strip every instance from every loaded CaptionItem (writes new .txt
        and triggers reconcile-driven image_tag deletes through the
        .changed signal), and refresh the manual UI.

        Asks for confirmation since this is a destructive global op.
        """
        tag_name = (tag_name or "").strip()
        if not tag_name:
            return

        from PyQt6.QtWidgets import QMessageBox
        reply = QMessageBox.question(
            self.view, "Delete user tag?",
            f'Delete user tag "{tag_name}"?\n\n'
            f'This will remove the tag from every image in the loaded '
            f'dataset, delete it from the user-tag repository, and remove '
            f'all autotag mappings that point to it.',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        # 1. DB delete. Cascades autotag_mappings; sets image_tag.user_tag_id
        # NULL on remaining rows (those rows get deleted in step 2 anyway
        # when the disk reconcile sees the tag dropped from .txt).
        session = self._open_db_session()
        if session is not None:
            try:
                from src.repositories import user_tag_repo
                user_tag_repo.delete(session, tag_name)
                session.commit()
            finally:
                session.close()

        # 2. Strip every instance from every loaded item (case-insensitive).
        target_lower = tag_name.lower()
        affected = []
        for item in self.collection.get_all_items_flat():
            tags = item.tags
            indices = [i for i, t in enumerate(tags) if t.lower() == target_lower]
            if not indices:
                continue
            # Remove from highest index down so positions stay valid.
            for i in reversed(indices):
                item.remove_tag(i)
            affected.append(item)

        # 3. Rebuild the in-memory tag vocabulary so the completer reflects
        # the new state.
        self.tag_vocab.rebuild(self.collection.get_all_items_flat())

        # 4. Refresh thumbnail previews + active item.
        displayed = self.collection.get_displayed_items()
        for item in affected:
            try:
                idx = displayed.index(item)
                self.view.thumbnail_pane.update_preview(
                    idx, item.thumbnail_preview,
                )
            except ValueError:
                pass
        self._invalidate_suggestion_cache()
        self._refresh_completer_from_user_tags()
        self._render_active_item()

    def on_tag_reordered(self, from_idx: int, to_idx: int):
        if self._primary_index < 0:
            return
        if self._is_multi_select():
            old_common = self._get_common_tags(self._get_selected_items())
            if from_idx < 0 or from_idx >= len(old_common):
                return
            # Compute new common order after the drag
            new_common = list(old_common)
            tag = new_common.pop(from_idx)
            new_common.insert(to_idx, tag)
            new_common_lower = [t.lower() for t in new_common]

            common_set = {t.lower() for t in old_common}
            for idx in self._selected_indices:
                item = self.collection.get_item(idx)
                if item is None:
                    continue
                tags = list(item.tags)
                # Find slots that hold common tags and rewrite them in the
                # new common-order. Non-common tags keep their positions.
                common_slots = [i for i, t in enumerate(tags) if t.lower() in common_set]
                for slot, new_tag in zip(common_slots, new_common):
                    tags[slot] = new_tag
                # set_writeable_order rearranges _tags by name while
                # preserving each TagInstance's state/confidence/raw —
                # the previous `item.tags = tags` setter would have
                # flattened every row in every selected image to manual.
                item.set_writeable_order(tags)
                self.view.thumbnail_pane.update_preview(idx, item.thumbnail_preview)
            self._refresh_common_tags()
        else:
            item = self.collection.get_item(self._primary_index)
            if item is None:
                return
            item.reorder_tag(from_idx, to_idx)
            self.view.thumbnail_pane.update_preview(
                self._primary_index, item.thumbnail_preview
            )

    # ------------------------------------------------------------------
    # Caption editing
    # ------------------------------------------------------------------

    def on_caption_changed(self, text: str):
        if self._primary_index < 0 or self._is_multi_select():
            return
        item = self.collection.get_item(self._primary_index)
        if item is None:
            return
        was_captioned = item.is_captioned
        item.caption = text
        self.view.thumbnail_pane.update_preview(
            self._primary_index, item.thumbnail_preview
        )
        self._update_stats()
        # Only refresh indicators when the chip's C slot actually flipped
        # — keystroke-by-keystroke chip churn is wasteful.
        if was_captioned != item.is_captioned:
            self._refresh_indicators_for(item)

    # ------------------------------------------------------------------
    # Gemini captioning
    # ------------------------------------------------------------------

    def on_gemini_run(self, model_name: str, prompt_name: str):
        items = self._get_selected_items()
        if not items:
            return
        try:
            service = self._get_gemini_service()
        except RuntimeError:
            return

        prompt_text = self._resolve_prompt("gemini", prompt_name)
        if not prompt_text:
            return

        self.view.model_pane.set_loading("gemini", True)
        self._active_worker = GeminiCaptionWorker(
            service, items, model_name, prompt_text, parent=self.view
        )
        # Snapshot `items` into the slot so a mid-flight selection
        # change can't reroute the result to a different image.
        job_items = list(items)
        self._active_worker.image_completed.connect(
            lambda idx, cap, _items=job_items:
                self._on_caption_result(_items, idx, cap)
        )
        self._active_worker.progress.connect(
            lambda current, total: self.view.model_pane.set_loading(
                "gemini", True, current, total
            )
        )
        self._active_worker.error.connect(
            lambda idx, msg, _items=job_items:
                self._on_caption_error("gemini", _items, idx, msg)
        )
        self._active_worker.finished.connect(
            lambda: self._on_captioning_done("gemini")
        )
        self._active_worker.start()

    def on_gemini_stop(self):
        if self._active_worker is not None:
            self._active_worker.stop()

    # ------------------------------------------------------------------
    # HuggingFace captioning
    # ------------------------------------------------------------------

    def on_hf_run(self, model_name: str, prompt_name: str):
        items = self._get_selected_items()
        if not items:
            return

        prompt_text = self._resolve_prompt("huggingface", prompt_name)
        if not prompt_text:
            return

        needs_load = (
            not self._hf_service.is_loaded()
            or self._hf_service.get_loaded_model_name() != model_name
        )
        if needs_load:
            self.view.model_pane.set_hf_model_status("Loading...", False)

        self.view.model_pane.set_loading("hf", True)
        self._active_worker = HuggingFaceCaptionWorker(
            self._hf_service,
            items,
            prompt_text,
            model_name=model_name if needs_load else None,
            parent=self.view,
        )
        # See on_gemini_run — same selection-changes-mid-flight bug.
        job_items = list(items)
        self._active_worker.image_completed.connect(
            lambda idx, cap, _items=job_items:
                self._on_caption_result(_items, idx, cap)
        )
        self._active_worker.progress.connect(
            lambda current, total: self.view.model_pane.set_loading(
                "hf", True, current, total
            )
        )
        self._active_worker.error.connect(
            lambda idx, msg, _items=job_items:
                self._on_caption_error("hf", _items, idx, msg)
        )
        self._active_worker.model_load_failed.connect(self._on_hf_load_failed)
        self._active_worker.finished.connect(
            lambda: self._on_captioning_done("hf")
        )
        self._active_worker.start()

    def _on_hf_load_failed(self, error_msg: str):
        self.view.model_pane.set_hf_model_status(f"Error: {error_msg}", False)

    def _on_caption_error(self, provider: str, job_items: list,
                          index_in_selection: int, error_msg: str):
        """`job_items` is the snapshot bound to the worker at start time.
        Don't re-derive from `_get_selected_items()` — the user may have
        clicked away while the job was in flight, and the index would
        then point at the wrong image."""
        if 0 <= index_in_selection < len(job_items):
            name = job_items[index_in_selection].image_path.name
        else:
            name = f"image {index_in_selection}"
        self.view.model_pane.set_caption_error(provider, f"Error on {name}: {error_msg}")

    def on_hf_stop(self):
        if self._active_worker is not None:
            self._active_worker.stop()

    # ------------------------------------------------------------------
    # Shared captioning helpers
    # ------------------------------------------------------------------

    def _resolve_prompt(self, provider: str, prompt_name: str) -> str:
        """Look up prompt content by provider and name. Returns empty string on miss."""
        if provider == "gemini":
            prompts = self.settings.list_gemini_prompts()
        else:
            prompts = self.settings.list_huggingface_prompts()
        lookup = {p["name"]: p["content"] for p in prompts}
        return lookup.get(prompt_name, "")

    def _get_selected_items(self):
        """Return CaptionItems corresponding to the current thumbnail selection."""
        displayed = self.collection.get_displayed_items()
        items = []
        for idx in self._selected_indices:
            if 0 <= idx < len(displayed):
                items.append(displayed[idx])
        return items

    def _on_caption_result(self, job_items: list, index_in_selection: int,
                           caption: str):
        """Handle a single completed caption from a worker. `job_items`
        is the snapshot bound at job start so a mid-flight selection
        change can't reroute the result to a different image."""
        if not (0 <= index_in_selection < len(job_items)):
            return
        item = job_items[index_in_selection]
        item.replace_caption(caption)

        # Update the thumbnail preview for this item in the displayed list.
        displayed = self.collection.get_displayed_items()
        try:
            disp_idx = displayed.index(item)
            self.view.thumbnail_pane.update_preview(disp_idx, item.thumbnail_preview)
        except ValueError:
            # The user may have selected a different subdir; the item
            # is no longer in the displayed list. The .txt + DB write
            # already landed via replace_caption — when the user
            # navigates back, the caption pane reads from disk/DB.
            pass

        # If this is the currently-viewed primary item, refresh the caption pane.
        if self._primary_index >= 0:
            primary_item = self.collection.get_item(self._primary_index)
            if primary_item is item:
                self._render_active_item()

        # Update the thumbnail [MAC] chip's C slot + the subdir aggregate.
        self._refresh_indicators_for(item)

    def _on_captioning_done(self, provider: str):
        self.view.model_pane.set_loading(provider, False)
        self._active_worker = None
        self._update_stats()

    # ------------------------------------------------------------------
    # Tagger
    # ------------------------------------------------------------------

    def _open_db_session(self):
        """Open a fresh SQLAlchemy session bound to the process engine.

        Returns `None` if the engine hasn't been initialized (e.g. in unit
        tests that bypass `init_engine`).
        """
        try:
            from src.db.engine import get_session_factory
            return get_session_factory()()
        except Exception:
            return None

    def _register_tag_model(self, model_name: str) -> int | None:
        """Idempotent registration of a tag model row, returning its id."""
        backend = self._tagger_service.get_backend()
        card_default = backend.card_default_confidence if backend else None
        session = self._open_db_session()
        if session is None:
            return None
        try:
            from src.repositories import model_repo
            row = model_repo.register_tag_model(
                session, model_name, card_default_confidence=card_default
            )
            mid = row.id
            session.commit()
            return mid
        finally:
            session.close()

    def on_tagger_run_with_target(self, model_name: str, target: str):
        """Run-dropdown menu entry from the tagger pane. `target` is one
        of the RUN_TARGET_* keys in `model_section`. Resolves the items
        and delegates to the existing tagger-launch logic via
        `_start_tagger_run`."""
        items = self._resolve_run_items(target)
        if not items:
            return
        self._start_tagger_run(model_name, items)

    def _resolve_run_items(self, target: str):
        """Map a run-target key to the concrete list of CaptionItems."""
        from src.views.manual.model_section import (
            RUN_TARGET_SELECTION, RUN_TARGET_CURRENT_SUBDIR,
            RUN_TARGET_UNTAGGED_SUBDIR, RUN_TARGET_ALL_LOADED,
            RUN_TARGET_UNTAGGED_DATASET,
        )
        if target == RUN_TARGET_SELECTION:
            return self._get_selected_items()
        if target == RUN_TARGET_CURRENT_SUBDIR:
            sub = self.collection.active_subdirectory
            if sub is None:
                return []
            return list(self.collection._all_items.get(sub, []))
        if target == RUN_TARGET_UNTAGGED_SUBDIR:
            sub = self.collection.active_subdirectory
            if sub is None:
                return []
            pool = self.collection._all_items.get(sub, [])
            return [it for it in pool if not self._is_db_tagged(it)]
        if target == RUN_TARGET_ALL_LOADED:
            return self.collection.get_all_items_flat()
        if target == RUN_TARGET_UNTAGGED_DATASET:
            return [
                it for it in self.collection.get_all_items_flat()
                if not self._is_db_tagged(it)
            ]
        return []

    def _is_db_tagged(self, item) -> bool:
        """True iff `image_processing_state.tagged_at IS NOT NULL` for
        this item. False if there's no DB session or no record_id."""
        if item.record_id is None:
            return False
        session = self._open_db_session()
        if session is None:
            return False
        try:
            from src.repositories import image_state_repo
            return image_state_repo.is_tagged(session, item.record_id)
        finally:
            session.close()

    def on_tagger_run(self, model_name: str):
        items = self._get_selected_items()
        if not items or not model_name:
            return
        self._start_tagger_run(model_name, items)

    def _start_tagger_run(self, model_name: str, items: list):
        if not model_name or not items:
            return
        # Strip the ★ prefix that the dropdown may attach for "extras".
        if model_name.startswith("★ "):
            model_name = model_name[2:]
        needs_load = (
            not self._tagger_service.is_loaded()
            or self._tagger_service.get_loaded_model_name() != model_name
        )
        if needs_load:
            self.view.model_pane.set_tagger_model_status("Loading...", False)

        self.view.model_pane.set_loading("tagger", True)
        self._tagger_pending_items = items
        self._tagger_pending_model_name = model_name

        worker = HuggingFaceTagWorker(
            self._tagger_service,
            items,
            batch_size=int(self.settings.tagger_batch_size),
            model_name=model_name if needs_load else None,
            parent=self.view,
        )
        self._active_worker = worker
        worker.image_completed.connect(self._on_tag_result)
        worker.progress.connect(
            lambda cur, total: self.view.model_pane.set_loading(
                "tagger", True, cur, total
            )
        )
        worker.error.connect(
            lambda idx, msg: self.view.model_pane.set_caption_error(
                "tagger", f"Tagger error: {msg}"
            )
        )
        worker.model_load_failed.connect(
            lambda err: self.view.model_pane.set_tagger_model_status(
                f"Error: {err}", False
            )
        )
        worker.finished.connect(lambda: self._on_captioning_done("tagger"))
        worker.finished.connect(self._on_tagger_finished)
        worker.start()

    def on_tagger_stop(self):
        if self._active_worker is not None:
            self._active_worker.stop()

    def _on_tagger_finished(self):
        model_name = getattr(self, "_tagger_pending_model_name", None)
        if model_name:
            # Now that load succeeded, register the model row and remember its id.
            self._tagger_model_id = self._register_tag_model(model_name)
        self._tagger_pending_items = None
        self._tagger_pending_model_name = None

    def _on_tag_result(self, index_in_selection: int, raw_tags: list):
        """Per-image tagger result handler. Phase 5 — uses
        tag_state_service.apply_autotag_run end-to-end (writes the new
        state column for matched + unmatched, preserves blocked /
        accepted rows across runs). No more legacy table writes."""
        items = getattr(self, "_tagger_pending_items", None) or self._get_selected_items()
        if not (0 <= index_in_selection < len(items)):
            return
        item = items[index_in_selection]
        session = self._open_db_session()
        if session is None or item.record_id is None:
            # No DB → cosmetic in-memory fallback so a tagger run on a
            # not-yet-reconciled item still shows results in the UI.
            fallback = sorted(
                [(r, float(c or 0.0)) for r, c in raw_tags],
                key=lambda x: -x[1],
            )
            item.replace_autotag_section(fallback, [])
        else:
            try:
                from src.repositories import image_state_repo
                from src.services import tag_state_service
                tag_state_service.apply_autotag_run(
                    session, item.record_id,
                    model_id=self._tagger_model_id,
                    raw_tags=list(raw_tags),
                    confidence_threshold=self._effective_threshold(),
                )
                image_state_repo.mark_tagged(
                    session, item.record_id,
                    origin="autotag",
                    model_id=self._tagger_model_id,
                )
                session.commit()
                item.sync_from_db(session)
                item._serialize_and_save()
            except Exception:
                session.rollback()
            finally:
                session.close()

        # Refresh the thumbnail-pane preview line so the tag list reflects
        # the new state without the user having to click each image.
        displayed = self.collection.get_displayed_items()
        try:
            disp_idx = displayed.index(item)
            self.view.thumbnail_pane.update_preview(disp_idx, item.thumbnail_preview)
        except ValueError:
            pass

        # Indicators: thumbnail asterisk + subdir highlight follow the new
        # unmatched state for this image. Also re-evaluate the review
        # badge — the autotagged_at bump above may have invalidated a
        # prior review.
        self._refresh_indicators_for(item)
        self._refresh_review_badge_for_item(item)

        # Refresh the caption pane if the item we just tagged is the one the
        # user is currently viewing.
        if self._primary_index >= 0:
            primary = self.collection.get_item(self._primary_index)
            if primary is item:
                self._render_active_item()

    def _effective_threshold(self) -> float:
        """User-visible (general) threshold for the currently-loaded tagger.

        Pulled from the tagger pane spinner; falls back to 0.35 if the spinner
        isn't yet realized.
        """
        spin = self.view.model_pane.tagger_section.threshold_spin
        if spin is None:
            return 0.35
        return float(spin.value())

    def _on_harmonize_changed(self, checked: bool):
        self.settings.harmonize_autotags = bool(checked)
        self.settings.save()

    def _on_hide_unmatched_changed(self, checked: bool):
        self.settings.hide_unmatched_autotags = bool(checked)
        self.settings.save()
        # Re-render the currently-active item so the hide takes effect.
        if self._primary_index >= 0:
            self._render_active_item()

    def _on_threshold_changed(self, value: float):
        # Persist as the current tagger's user-mutable default.
        if self._tagger_model_id is None:
            return
        session = self._open_db_session()
        if session is None:
            return
        try:
            from src.repositories import model_repo
            model_repo.set_default_confidence(session, self._tagger_model_id, value)
            session.commit()
        finally:
            session.close()

    def _on_batch_size_changed(self, value: int):
        self.settings.tagger_batch_size = int(value)
        self.settings.save()

    def _on_reset_threshold(self):
        if self._tagger_model_id is None:
            return
        session = self._open_db_session()
        if session is None:
            return
        try:
            from src.repositories import model_repo
            model_repo.reset_default_confidence(session, self._tagger_model_id)
            from src.db.schema import Model
            row = session.get(Model, self._tagger_model_id)
            if row is not None and row.default_confidence is not None:
                self.view.model_pane.set_tagger_threshold(row.default_confidence)
            session.commit()
        finally:
            session.close()

    def _on_tagger_model_changed(self, label: str):
        # Strip ★ prefix from the extras decorator.
        if label.startswith("★ "):
            label = label[2:]
        if not label:
            return
        # Look up (or stub-register) the model row so the threshold spinner
        # can show this model's persisted default. Registration is idempotent
        # — we don't load the model here, that's lazy until Run.
        session = self._open_db_session()
        if session is None:
            return
        try:
            from src.repositories import model_repo
            row = model_repo.get_by_provider_name(session, "huggingface", label)
            if row is not None and row.default_confidence is not None:
                self.view.model_pane.set_tagger_threshold(row.default_confidence)
            self._tagger_model_id = row.id if row is not None else None
        finally:
            session.close()

    def _render_active_item(self):
        """Refresh caption pane for the primary-selected item, applying the
        hide-unmatched and highlight-unknown-user-tags toggles.

        Single source of truth for "show this image's state" so unmatched
        autotag tags and unknown-user-tag highlighting follow the user as
        they navigate. Every single-item refresh in the controller routes
        through this helper.
        """
        if self._primary_index < 0:
            return
        item = self.collection.get_item(self._primary_index)
        if item is None:
            return
        unmatched = None
        if not self.settings.hide_unmatched_autotags:
            unmatched = item.unmatched_autotags
        # Blocked-passthrough rows follow the same hide toggle (when the
        # user opts to hide unmatched, they're hiding "noisy" autotag
        # candidates in general).
        blocked = None
        if not self.settings.hide_unmatched_autotags:
            blocked = item.blocked_passthrough_autotags
        unknown = None
        if self.settings.highlight_unknown_user_tags:
            unknown = self._unknown_user_tags(item.tags)
        self.view.caption_pane.set_highlight_unknown(
            bool(self.settings.highlight_unknown_user_tags)
        )
        # Confidences for matched (harmonized) autotag rows so the caption
        # pane can paint a "conf 0.82" tooltip on hover. User-origin tags
        # have conf=None and get no tooltip.
        tag_meta = item.tag_metadata()
        tag_confs = {k: v[1] for k, v in tag_meta.items()}
        tag_states = item.tag_states()
        tag_raws = item.tag_raws()
        previously_ia_raws = self._get_previously_ia_raws()
        self.view.caption_pane.set_tags(
            item.tags, unmatched=unmatched,
            blocked_passthrough=blocked,
            unknown_user_tags=unknown,
            tag_confidences=tag_confs,
            tag_states=tag_states,
            tag_raws=tag_raws,
            previously_ia_raws=previously_ia_raws,
        )
        self.view.caption_pane.set_caption(item.caption)
        self.view.caption_pane.set_caption_enabled(True)

    # ------------------------------------------------------------------
    # Review tracking (manual reviewed-state badge on thumbnails).
    # ------------------------------------------------------------------

    REVIEW_DWELL_MS = 2000  # 2 seconds

    def _schedule_review_dwell(self, index: int, item) -> None:
        """Restart the dwell timer for `(index, item)`. After
        REVIEW_DWELL_MS without another selection change, the slot will
        call `_mark_reviewed_if_eligible`. Eligibility is checked at FIRE
        time so an image autotagged while you're looking can still mark
        reviewed after the dwell."""
        if item is None or item.record_id is None:
            self._pending_review = None
            self._review_timer.stop()
            return
        # Capture the current engine identity so a fire after the engine
        # has been swapped (test teardown) doesn't write to the next
        # fixture's database.
        try:
            from src.db.engine import _get_engine_id  # type: ignore
            engine_id = _get_engine_id()
        except Exception:
            engine_id = None
        self._pending_review = (
            self._review_epoch, item.record_id, index, engine_id,
        )
        self._review_timer.start(self.REVIEW_DWELL_MS)

    def _on_review_dwell_fired(self):
        pending = self._pending_review
        if pending is None:
            return
        epoch, record_id, index, scheduled_engine_id = pending
        if epoch != self._review_epoch:
            return
        # If the engine has been swapped since scheduling (e.g. test
        # fixture teardown), bail — we'd be writing into the wrong DB.
        try:
            from src.db.engine import _get_engine_id  # type: ignore
            current_engine_id = _get_engine_id()
        except Exception:
            current_engine_id = None
        if scheduled_engine_id != current_engine_id:
            return
        session = self._open_db_session()
        if session is None:
            return
        try:
            from src.repositories import image_state_repo
            if not image_state_repo.eligible_for_review(session, record_id):
                return
            image_state_repo.mark_reviewed(session, record_id)
            session.commit()
        finally:
            session.close()
        self.view.thumbnail_pane.set_reviewed(index, True)

    def _refresh_review_badges_for_displayed(self) -> None:
        """Recompute review state for every currently-displayed item and
        push it into the thumbnail model in one batch."""
        displayed = self.collection.get_displayed_items()
        record_ids = [it.record_id for it in displayed if it.record_id is not None]
        if not record_ids:
            return
        session = self._open_db_session()
        if session is None:
            return
        try:
            from src.repositories import image_state_repo
            by_id = image_state_repo.bulk_review_status(session, record_ids)
        finally:
            session.close()
        by_index: dict[int, bool] = {}
        for idx, it in enumerate(displayed):
            if it.record_id is None:
                by_index[idx] = False
            else:
                by_index[idx] = bool(by_id.get(it.record_id, False))
        self.view.thumbnail_pane.set_all_reviewed(by_index)

    def reload_captions_from_disk(self) -> None:
        """Walk every loaded CaptionItem and re-read its caption from
        the .txt file. Used after the bulk captioner finishes — the
        bulk side wrote new captions to disk but each CaptionItem's
        in-memory `_caption` is the stale value cached at construction.
        Without this refresh the user has to restart the app to see
        them. Refreshes only what actually changed, so a dataset of
        already-current items is essentially free."""
        changed_items = []
        changed_subdirs: set[str] = set()
        for item in self.collection.get_all_items_flat():
            if item.reload_caption_from_disk():
                changed_items.append(item)
                changed_subdirs.add(item.subdirectory)
        if not changed_items:
            return
        # Refresh thumbnail preview (caption is part of preview text) +
        # state chip (the C slot just flipped for many of these).
        displayed = self.collection.get_displayed_items()
        changed_set = {id(it) for it in changed_items}
        for idx, it in enumerate(displayed):
            if id(it) in changed_set:
                try:
                    self.view.thumbnail_pane.update_preview(
                        idx, it.thumbnail_preview,
                    )
                except AttributeError:
                    pass
                try:
                    self.view.thumbnail_pane.refresh_state_chip(idx)
                except AttributeError:
                    pass
        # One subdir-chip update per affected subdir (cheap; in-memory).
        for sub in changed_subdirs:
            self._refresh_subdir_chip_for_subdir(sub)
        # If the user is currently viewing one of the freshly-captioned
        # items, refresh the caption pane so the new text shows up
        # without them having to navigate away and back.
        if self._primary_index >= 0:
            primary = self.collection.get_item(self._primary_index)
            if any(it is primary for it in changed_items):
                self._render_active_item()

    def _refresh_review_badge_for_item(self, item) -> None:
        """Recompute a single item's badge (used after an autotag run on
        that item: the autotagged_at bump may make the badge stale)."""
        if item is None or item.record_id is None:
            return
        displayed = self.collection.get_displayed_items()
        try:
            idx = displayed.index(item)
        except ValueError:
            return
        session = self._open_db_session()
        if session is None:
            return
        try:
            from src.repositories import image_state_repo
            current = image_state_repo.is_reviewed_current(
                session, item.record_id,
            )
        finally:
            session.close()
        self.view.thumbnail_pane.set_reviewed(idx, current)

    def on_mark_reviewed_for_images(self, indices: list[int]) -> None:
        """Right-click → "Mark reviewed" for the selected thumbnails.
        Eligible images get reviewed_at=now; ineligible images (no auto
        event yet) are skipped, with a one-shot status note if all of
        the selection is ineligible so the user knows why nothing
        happened."""
        displayed = self.collection.get_displayed_items()
        targets = [
            displayed[i] for i in indices
            if 0 <= i < len(displayed) and displayed[i].record_id is not None
        ]
        if not targets:
            return
        session = self._open_db_session()
        if session is None:
            return
        eligible = 0
        try:
            from src.repositories import image_state_repo
            for it in targets:
                if image_state_repo.eligible_for_review(session, it.record_id):
                    image_state_repo.mark_reviewed(session, it.record_id)
                    eligible += 1
            session.commit()
        finally:
            session.close()
        self._refresh_review_badges_for_displayed()
        if eligible == 0 and targets:
            QMessageBox.information(
                self.view, "Nothing to review",
                "These image(s) have not been auto-tagged or auto-captioned, "
                "so there's no automated output to review. Run the tagger "
                "or a bulk caption job first.",
            )

    def on_mark_unreviewed_for_images(self, indices: list[int]) -> None:
        """Right-click → "Mark unreviewed": clear reviewed_at."""
        displayed = self.collection.get_displayed_items()
        targets = [
            displayed[i] for i in indices
            if 0 <= i < len(displayed) and displayed[i].record_id is not None
        ]
        if not targets:
            return
        # Invalidate any in-flight dwell timer — its fire would otherwise
        # race with this clear and re-mark the image reviewed.
        self._review_epoch += 1
        session = self._open_db_session()
        if session is None:
            return
        try:
            from src.repositories import image_state_repo
            for it in targets:
                image_state_repo.clear_reviewed(session, it.record_id)
            session.commit()
        finally:
            session.close()
        self._refresh_review_badges_for_displayed()

    def on_reset_all_reviews(self) -> None:
        """File menu → "Reset all reviews in dataset". Clears reviewed_at
        for every loaded image. Caller is expected to confirm."""
        ids = [
            it.record_id for it in self.collection.get_all_items_flat()
            if it.record_id is not None
        ]
        if not ids:
            return
        # Same anti-race as on_mark_unreviewed_for_images: bump the epoch
        # so a pending dwell timer can't re-mark anything reviewed after
        # the clear lands.
        self._review_epoch += 1
        session = self._open_db_session()
        if session is None:
            return
        try:
            from src.repositories import image_state_repo
            image_state_repo.clear_reviewed_bulk(session, ids)
            session.commit()
        finally:
            session.close()
        self._refresh_review_badges_for_displayed()

    def _unknown_user_tags(self, tags: list[str]) -> set[str]:
        session = self._open_db_session()
        if session is None:
            return set()
        try:
            from src.repositories import user_tag_repo
            known = {n.lower() for n in user_tag_repo.all_names(session)}
            return {t for t in tags if t.lower() not in known}
        finally:
            session.close()

    def promote_raw_across_dataset(self, raw_tag: str, user_tag_name: str) -> int:
        """Walk every loaded item and promote any image_tag row with this
        raw to whitelist via tag_state_service. Used by app_controller's
        mapping_added bridge so a new mapping added in the settings tab
        retroactively promotes already-loaded unmatched rows.

        Refreshes only the items the service actually touched. The
        previous all-items loop did `sync_from_db + _serialize_and_save`
        on every loaded image, and each `_serialize_and_save` emitted
        `.changed` → opened a fresh session → ran a full reconcile per
        item; on a 9k-item dataset this looked like a hang."""
        if not raw_tag or not user_tag_name:
            return 0
        ids = [
            it.record_id for it in self.collection.get_all_items_flat()
            if it.record_id is not None
        ]
        if not ids:
            return 0
        session = self._open_db_session()
        if session is None:
            return 0
        try:
            from src.services import tag_state_service
            summary = tag_state_service.map_to_whitelist(
                session, raw_tag, user_tag_name,
                model_id=None, loaded_image_ids=ids,
            )
            session.commit()
            # _resync_affected_items walks the loaded list once and
            # syncs/serializes only the changed images, with signals
            # blocked so the per-item .changed cascade can't fire.
            affected_ids = {c.image_id for c in summary.changes}
            if affected_ids:
                self._resync_affected_items(session, affected_ids)
        finally:
            session.close()
        self.tag_vocab.add_tag(user_tag_name)
        self._refresh_completer_from_user_tags()
        self._invalidate_suggestion_cache()
        self._render_active_item()
        return summary.affected_images

    # ------------------------------------------------------------------
    # Fuzzy-suggestion cache (cheap; recomputed lazily)
    # ------------------------------------------------------------------

    def lookup_suggestion(self, raw: str) -> tuple[str, float] | None:
        """Synchronous lookup used by the caption-pane right-click menu.
        Returns (suggested_user_tag, score) when fuzzy match ≥ 0.85 against
        the current user_tag vocabulary, or None."""
        if not raw:
            return None
        key = raw.lower()
        if key in self._suggestion_cache:
            return self._suggestion_cache[key]
        from src.utils import fuzzy_match
        names = self._get_user_tag_names()
        hit = fuzzy_match.suggest_match(raw, names, threshold=0.85)
        self._suggestion_cache[key] = hit
        return hit

    def _get_user_tag_names(self) -> list[str]:
        if self._user_tag_names_cache is not None:
            return self._user_tag_names_cache
        session = self._open_db_session()
        if session is None:
            return []
        try:
            from src.repositories import user_tag_repo
            names = user_tag_repo.all_names(session)
        finally:
            session.close()
        self._user_tag_names_cache = list(names)
        return self._user_tag_names_cache

    def _get_ia_tag_names(self) -> list[str]:
        """Distinct individually-accepted canonical names from
        `user_tag` (tier='individually_accepted'). Cached alongside the
        whitelist + manual caches; invalidated together."""
        if self._ia_tag_names_cache is not None:
            return self._ia_tag_names_cache
        session = self._open_db_session()
        if session is None:
            return []
        try:
            from src.repositories import user_tag_repo
            names = user_tag_repo.all_names(
                session, tier="individually_accepted",
            )
        finally:
            session.close()
        self._ia_tag_names_cache = list(names)
        return self._ia_tag_names_cache

    def _invalidate_suggestion_cache(self):
        self._suggestion_cache.clear()
        self._user_tag_names_cache = None
        self._manual_tag_names_cache = None
        self._ia_tag_names_cache = None
        self._previously_ia_raws_cache = None

    def _get_previously_ia_raws(self) -> set[str]:
        """Return the set of lowercased `raw_tag` values that have at
        least one `state='individually_accepted'` row anywhere in the
        DB. Used by `_render_active_item` to lift previously-accepted
        unmatched candidates to the top of the unmatched section with
        a darker red + "(unmatched, previously accepted)" suffix."""
        if self._previously_ia_raws_cache is not None:
            return self._previously_ia_raws_cache
        session = self._open_db_session()
        if session is None:
            return set()
        try:
            from src.repositories import image_tag_repo
            raws = image_tag_repo.distinct_previously_ia_raws(session)
        finally:
            session.close()
        self._previously_ia_raws_cache = set(raws)
        return self._previously_ia_raws_cache

    def _get_manual_tag_names(self) -> list[str]:
        if self._manual_tag_names_cache is not None:
            return self._manual_tag_names_cache
        session = self._open_db_session()
        if session is None:
            return []
        try:
            from src.repositories import image_tag_repo
            names = image_tag_repo.distinct_manual_tag_names(session)
        finally:
            session.close()
        self._manual_tag_names_cache = list(names)
        return self._manual_tag_names_cache

    def _refresh_completer_from_user_tags(self):
        """Tag-entry completer = whitelist names ∪ individually-accepted
        canonical names ∪ distinct manual tag names across the dataset.
        Raw unmatched autotags are intentionally excluded so the
        autocomplete stays a pick-from-vocabulary tool, not a noise
        dispenser. Case-insensitive dedup, with precedence:
        whitelist > IA > manual (so the stored casing of higher-tier
        rows wins when names overlap)."""
        whitelist = self._get_user_tag_names()
        ia = self._get_ia_tag_names()
        manual = self._get_manual_tag_names()
        seen: set[str] = {n.lower() for n in whitelist}
        combined = list(whitelist)
        for n in ia:
            if n.lower() not in seen:
                combined.append(n)
                seen.add(n.lower())
        for m in manual:
            if m.lower() not in seen:
                combined.append(m)
                seen.add(m.lower())
        combined.sort(key=str.lower)
        try:
            self.view.caption_pane.set_completer_strings(combined)
        except AttributeError:
            # Older view stub in tests: fall back silently.
            pass

    def on_delete_unmatched_for_images(self, indices: list[int]):
        """Right-click → "Delete all unmatched tags" on the thumbnail pane.
        Wipes every state='unmatched' row for the targeted images."""
        if not indices:
            return
        displayed = self.collection.get_displayed_items()
        targets = [displayed[i] for i in indices if 0 <= i < len(displayed)]
        if not targets:
            return

        session = self._open_db_session()
        try:
            if session is not None:
                from sqlalchemy import delete as sql_delete
                from src.db.schema import ImageTag
                for item in targets:
                    if item.record_id is not None:
                        session.execute(
                            sql_delete(ImageTag).where(
                                ImageTag.image_id == item.record_id,
                                ImageTag.state == "unmatched",
                            )
                        )
                session.commit()
                for item in targets:
                    if item.record_id is not None:
                        item.sync_from_db(session)
        finally:
            if session is not None:
                session.close()

        for item in targets:
            self._refresh_indicators_for(item)
        self._render_active_item()

    def on_revert_caption(self):
        if self._primary_index < 0:
            return
        item = self.collection.get_item(self._primary_index)
        if item is None or item.record_id is None:
            return
        session = self._open_db_session()
        if session is None:
            return
        try:
            from src.repositories import image_caption_repo
            new_text = image_caption_repo.revert(session, item.record_id)
            session.commit()
        finally:
            session.close()
        if new_text is None:
            return
        # Reflect on disk via the existing setter (also re-emits `changed`).
        item.replace_caption(new_text)
        self._render_active_item()
        self.view.thumbnail_pane.update_preview(
            self._primary_index, item.thumbnail_preview,
        )

    def on_revert_tags(self):
        if self._primary_index < 0:
            return
        item = self.collection.get_item(self._primary_index)
        if item is None or item.record_id is None:
            return
        session = self._open_db_session()
        if session is None:
            return
        try:
            from src.repositories import image_tag_repo
            snap = image_tag_repo.revert(session, item.record_id)
            session.commit()
        finally:
            session.close()
        if snap is None:
            return
        item.tags = [row["tag_text"] for row in snap]
        self._render_active_item()
        self.view.thumbnail_pane.update_preview(
            self._primary_index, item.thumbnail_preview,
        )

    def on_select_untagged(self, scope: str):
        """§6.7: pick all images whose image_processing_state has tagged_at
        IS NULL. `scope` is 'all' or 'current_subdir'."""
        if scope == "current_subdir":
            active = self.collection.active_subdirectory
            if not active:
                return
            candidates = self.collection._all_items.get(active, [])
        else:
            candidates = self.collection.get_all_items_flat()

        session = self._open_db_session()
        if session is None:
            return
        try:
            from src.repositories import image_state_repo
            untagged = [
                it for it in candidates
                if it.record_id is not None
                and not image_state_repo.is_tagged(session, it.record_id)
            ]
            # Items not yet reconciled (record_id is None) are also "untagged"
            # in the user's intuitive sense.
            untagged += [it for it in candidates if it.record_id is None]
        finally:
            session.close()

        if not untagged:
            return

        # Select the union of subdirs that contain at least one untagged item.
        subdirs = sorted({it.subdirectory for it in untagged})
        self.view.subdirectory_pane.select(subdirs)

        # Then narrow the thumbnail pane to JUST the untagged subset.
        untagged.sort(key=lambda it: it.image_path.name.lower())
        self.view.thumbnail_pane.set_search_mode(True)
        self.view.thumbnail_pane.set_items(untagged)
        self._selected_indices = []
        self._primary_index = -1
        self.view.caption_pane.clear()
        self._update_stats()

    def on_tags_deleted(self, rows: list[int]):
        """Bulk-delete N selected canonical tags from the active item."""
        if self._primary_index < 0 or not rows:
            return
        item = self.collection.get_item(self._primary_index)
        if item is None:
            return
        # Delete from highest index down so positions remain valid.
        for r in sorted(rows, reverse=True):
            try:
                removed = item.remove_tag(r)
                self.tag_vocab.remove_tag(removed)
            except (IndexError, ValueError):
                continue
        self._render_active_item()
        self.view.thumbnail_pane.update_preview(
            self._primary_index, item.thumbnail_preview
        )

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def _update_stats(self):
        total = self.collection.get_total_image_count()
        displayed = len(self.collection.get_displayed_items())
        selected = len(self._selected_indices)
        char_count = 0
        if self._primary_index >= 0:
            item = self.collection.get_item(self._primary_index)
            if item:
                char_count = len(item.caption)

        # `item.tags` = user_tags + matched autotags, i.e. exactly the set
        # the user has "accepted" (manual entries or autotag harmonized to a
        # canonical user tag). Unmatched raw autotags don't count.
        tagged = 0
        captioned = 0
        for it in self.collection.get_all_items_flat():
            if it.tags:
                tagged += 1
            if it.caption.strip():
                captioned += 1

        if self.main_window:
            self.main_window.update_status_bar(
                total, displayed, selected, char_count,
                tagged=tagged, captioned=captioned,
            )
