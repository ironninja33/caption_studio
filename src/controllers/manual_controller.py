import os
import re

from PyQt6.QtWidgets import QMessageBox, QProgressDialog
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
        self._refresh_model_dropdowns()
        self._apply_highlight_color()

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

        # Search
        self.view.search_signal.connect(self.on_search)
        self.view.reset_search_signal.connect(self.on_search_reset)

        # Tags
        self.view.caption_pane.tag_added.connect(self.on_tag_added)
        self.view.caption_pane.tag_removed.connect(self.on_tag_removed)
        self.view.caption_pane.tag_renamed.connect(self.on_tag_renamed)
        self.view.caption_pane.tag_rename_all.connect(self.on_tag_rename_all)
        self.view.caption_pane.tag_reordered.connect(self.on_tag_reordered)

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

        # Unmatched-tag context menu (Flow A/B/C from §6.5).
        self.view.caption_pane.unmatched_add_as_is.connect(
            self.on_unmatched_add_as_is
        )
        self.view.caption_pane.unmatched_match_requested.connect(
            self.on_unmatched_match_requested
        )
        self.view.caption_pane.unmatched_deleted.connect(
            self.on_unmatched_deleted
        )
        # T1-B / T1-C / `a`-shortcut additions.
        self.view.caption_pane.unmatched_match_suggested.connect(
            self.on_unmatched_match_suggested
        )
        self.view.caption_pane.unmatched_ignore_requested.connect(
            self.on_unmatched_ignore_requested
        )
        self.view.caption_pane.unmatched_accept_for_image.connect(
            self.on_unmatched_accept_for_image
        )
        # Synchronous fuzzy-suggestion lookup used by the caption-pane
        # right-click menu to surface a "Match to '<name>' (suggested)"
        # top item. Maintained per-tagger-run by `_invalidate_suggestion_cache`.
        self.view.caption_pane.set_suggestion_lookup(self.lookup_suggestion)
        self.view.caption_pane.tags_deleted.connect(self.on_tags_deleted)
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
        self.view.caption_pane.delete_user_tag_from_repo.connect(
            self.on_delete_user_tag_from_repo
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
        """Push the user-chosen highlight color into every UI surface that
        renders the unmatched indicator."""
        color = self.settings.unmatched_highlight_color
        self.view.caption_pane.set_highlight_color(color)
        self.view.thumbnail_pane.set_highlight_color(color)
        self.view.subdirectory_pane.set_highlight_color(color)
        # Repaint the active item so the tag-list color changes immediately.
        if self._primary_index >= 0:
            self._render_active_item()

    def _refresh_indicators_for(self, item):
        """After a tagger run / promote / delete changed `item.unmatched_autotags`,
        update the thumbnail-pane asterisk + the subdir-pane highlight."""
        # Thumbnail row.
        displayed = self.collection.get_displayed_items()
        try:
            idx = displayed.index(item)
            self.view.thumbnail_pane.set_unmatched(
                idx, bool(item.unmatched_autotags)
            )
        except ValueError:
            pass
        # Subdir-pane highlight.
        self._refresh_subdir_highlights()

    def _refresh_subdir_highlights(self):
        """Recompute which subdirs contain images with unmatched autotag rows
        and push that set into the subdir pane."""
        subdirs_with_unmatched: set[str] = set()
        for item in self.collection.get_all_items_flat():
            if item.unmatched_autotags:
                subdirs_with_unmatched.add(item.subdirectory)
        self.view.subdirectory_pane.set_unmatched_subdirs(subdirs_with_unmatched)

    def _refresh_subdir_counts(self):
        """Push the per-subdir image count into the pane. Called after
        directory load and after any image-add/remove (delete, fix-formats
        rename, etc.) that changes the in-memory collection."""
        counts: dict[str, int] = {}
        # _all_items is keyed by subdir name; len() of each list is the count.
        for sub, items in getattr(self.collection, "_all_items", {}).items():
            counts[sub] = len(items)
        self.view.subdirectory_pane.set_subdir_counts(counts)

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

    def refresh(self):
        """Reload directory while preserving active subdirectory and query."""
        self._pending_restore = (
            self.collection.active_subdirectory,
            self.collection.active_query,
        )
        self.on_directory_loaded()

    def on_directory_loaded(self):
        """Called by AppController after a directory is loaded."""
        if self.directory.mode == "single":
            items = self.collection.select_single_directory(
                self.directory.root_directory
            )
            # Single-mode bypasses DirectoryLoadWorker; reconcile on the main
            # thread so image_record rows exist before we wire change handlers.
            self._reconcile_items_sync(items)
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

            self._dir_load_worker = DirectoryLoadWorker(paths)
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

        Connections that already exist are skipped (so refresh-and-reload
        doesn't pile up duplicate handlers on the same item).

        Also restores any persisted unmatched autotags from
        `image_unmatched_autotag` so they reappear in the UI after a restart.
        """
        if not items:
            return
        session = self._open_db_session()
        try:
            from src.repositories import image_tag_repo
            for item in items:
                # Restore unmatched autotags from the DB onto the in-memory
                # CaptionItem so the tag list re-renders them on first paint.
                if session is not None and item.record_id is not None:
                    rows = image_tag_repo.list_unmatched(session, item.record_id)
                    if rows:
                        item.set_unmatched_autotags(
                            [(r.raw_tag, r.confidence) for r in rows]
                        )
                        # Indicator restoration happens via the post-load
                        # _refresh_subdir_highlights call in
                        # _finish_directory_load; the thumbnail asterisk
                        # picks up the flag automatically on set_items.
                if getattr(item, "_db_sync_wired", False):
                    continue
                item.changed.connect(
                    # `lambda it=item:` captures `item` at definition time so
                    # each handler closes over its own row.
                    lambda it=item: self._sync_item_to_db(it)
                )
                item._db_sync_wired = True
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

    def _reconcile_items_sync(self, items):
        """Run the initial reconciliation on the main thread (used by the
        single-directory load path which doesn't go through DirectoryLoadWorker)."""
        if not items:
            return
        session = self._open_db_session()
        if session is None:
            return
        try:
            from src.services import image_sync_service
            image_sync_service.reconcile_items(session, items)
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
        else:
            self._primary_index = -1
            self.view.display_image(None)
            self.view.caption_pane.clear()
            self.view.caption_pane.set_caption_enabled(True)
        self._update_stats()

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def on_search(self, pattern: str, restrict: bool):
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
    # Tag editing
    # ------------------------------------------------------------------

    def on_tag_added(self, tag: str):
        if self._primary_index < 0:
            return
        # The "as-you-tag" path also accumulates the tag into the user_tag
        # repository (request line 44 — "new tags automatically added to
        # the existing pool of tags").
        self._upsert_user_tag(tag)
        if self._is_multi_select():
            added_any = False
            displayed = self.collection.get_displayed_items()
            for idx in self._selected_indices:
                item = self.collection.get_item(idx)
                if item and item.add_tag(tag):
                    added_any = True
                    self.view.thumbnail_pane.update_preview(idx, item.thumbnail_preview)
            if added_any:
                self.tag_vocab.add_tag(tag)
            self._refresh_common_tags()
        else:
            item = self.collection.get_item(self._primary_index)
            if item is None:
                return
            if not item.add_tag(tag):
                # `add_tag` returns False if the tag is already on the item.
                # Still need the cross-dataset promote step below — another
                # loaded image might have the unmatched row.
                pass
            else:
                self.tag_vocab.add_tag(tag)
                self._render_active_item()
                self.view.thumbnail_pane.update_preview(
                    self._primary_index, item.thumbnail_preview
                )

        # Exact-name auto-match: any loaded image carrying `tag` as an
        # unmatched autotag is promoted to a user tag with this name.
        # Mirrors the harmonization-service fallback (so the user doesn't
        # need to create an explicit autotag_mapping just because they
        # already have that user tag).
        self.promote_raw_across_dataset(tag, tag)
        # New user_tag → invalidate fuzzy cache and refresh completer.
        self._invalidate_suggestion_cache()
        self._refresh_completer_from_user_tags()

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
        """
        old_name = (old_name or "").strip()
        new_name = (new_name or "").strip()
        if not old_name or not new_name:
            return
        old_lower = old_name.lower()

        # 1. Rewrite .txt content (and emits .changed → DB image_tag rows
        # get updated via reconcile, with origin/confidence preserved).
        for item in self.collection.get_all_items_flat():
            tags = item.tags
            changed = False
            for i, tag in enumerate(tags):
                if tag.strip().lower() == old_lower:
                    tags[i] = new_name
                    changed = True
            if changed:
                item.tags = tags

        # 2-4. user_tag rename/merge + explicit raw-tag mapping.
        session = self._open_db_session()
        if session is not None:
            try:
                from src.repositories import user_tag_repo, autotag_mapping_repo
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
                session.commit()
            finally:
                session.close()

        # 5. Auto-promote existing unmatched rows.
        self.promote_raw_across_dataset(old_name, new_name)

        self.tag_vocab.rename_tag(old_name, new_name)
        self._invalidate_suggestion_cache()
        self._refresh_completer_from_user_tags()
        if self._primary_index >= 0:
            self._render_active_item()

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

            for idx in self._selected_indices:
                item = self.collection.get_item(idx)
                if item is None:
                    continue
                tags = item.tags
                # Find slots that hold common tags
                common_set = {t.lower() for t in old_common}
                common_slots = [i for i, t in enumerate(tags) if t.lower() in common_set]
                # Place new common order into those slots
                for slot, new_tag in zip(common_slots, new_common):
                    tags[slot] = new_tag
                item.tags = tags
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
        item.caption = text
        self.view.thumbnail_pane.update_preview(
            self._primary_index, item.thumbnail_preview
        )
        self._update_stats()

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
        self._active_worker.image_completed.connect(self._on_caption_result)
        self._active_worker.progress.connect(
            lambda current, total: self.view.model_pane.set_loading(
                "gemini", True, current, total
            )
        )
        self._active_worker.error.connect(
            lambda idx, msg: self._on_caption_error("gemini", idx, msg)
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
        self._active_worker.image_completed.connect(self._on_caption_result)
        self._active_worker.progress.connect(
            lambda current, total: self.view.model_pane.set_loading(
                "hf", True, current, total
            )
        )
        self._active_worker.error.connect(
            lambda idx, msg: self._on_caption_error("hf", idx, msg)
        )
        self._active_worker.model_load_failed.connect(self._on_hf_load_failed)
        self._active_worker.finished.connect(
            lambda: self._on_captioning_done("hf")
        )
        self._active_worker.start()

    def _on_hf_load_failed(self, error_msg: str):
        self.view.model_pane.set_hf_model_status(f"Error: {error_msg}", False)

    def _on_caption_error(self, provider: str, index_in_selection: int, error_msg: str):
        items = self._get_selected_items()
        if 0 <= index_in_selection < len(items):
            name = items[index_in_selection].image_path.name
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

    def _on_caption_result(self, index_in_selection: int, caption: str):
        """Handle a single completed caption from a worker."""
        items = self._get_selected_items()
        if not (0 <= index_in_selection < len(items)):
            return
        item = items[index_in_selection]
        item.replace_caption(caption)

        # Update the thumbnail preview for this item in the displayed list.
        displayed = self.collection.get_displayed_items()
        try:
            disp_idx = displayed.index(item)
            self.view.thumbnail_pane.update_preview(disp_idx, item.thumbnail_preview)
        except ValueError:
            pass

        # If this is the currently-viewed primary item, refresh the caption pane.
        if self._primary_index >= 0:
            primary_item = self.collection.get_item(self._primary_index)
            if primary_item is item:
                self._render_active_item()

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
        # Use the snapshot captured at run start so user-driven selection
        # changes mid-run don't redirect results to the wrong CaptionItems.
        items = getattr(self, "_tagger_pending_items", None) or self._get_selected_items()
        if not (0 <= index_in_selection < len(items)):
            return
        item = items[index_in_selection]
        session = self._open_db_session()
        try:
            if session is not None:
                result = tag_harmonization_service.apply(
                    session,
                    list(raw_tags),
                    model_id=self._tagger_model_id,
                    harmonize=bool(self.settings.harmonize_autotags),
                    confidence_threshold=self._effective_threshold(),
                    image_id=item.record_id,
                )
            else:
                # No DB → degenerate to "no harmonization".
                from src.services.tag_harmonization_service import HarmonizationResult
                # Preserve confidences; sort DESC so even the no-DB fallback
                # respects probability ordering.
                fallback = sorted(
                    [(r, float(c or 0.0)) for r, c in raw_tags],
                    key=lambda x: -x[1],
                )
                result = HarmonizationResult(
                    matched=fallback, unmatched=[],
                )

            # Replace the matched + unmatched sections on the item. This
            # writes the .txt with [user tags, matched (DESC), caption] and
            # updates the in-memory unmatched list. The .changed signal
            # fires once and the DB-sync hook mirrors origin + confidence
            # into image_tag rows.
            item.replace_autotag_section(result.matched, result.unmatched)

            # Persist unmatched autotags into `image_unmatched_autotag` so
            # they survive an app restart (§4.3). Clear previous unmatched
            # rows for this image first so a re-run doesn't accumulate stale
            # entries from a prior tagger model.
            if session is not None and item.record_id is not None:
                from src.repositories import image_tag_repo, image_state_repo
                image_tag_repo.clear_unmatched_for_image(session, item.record_id)
                for raw, conf in result.unmatched:
                    image_tag_repo.add_unmatched(
                        session, item.record_id, raw,
                        source_model_id=self._tagger_model_id,
                        confidence=conf,
                    )
                # Bump autotagged_at so review eligibility + invalidation
                # work. This fires regardless of whether anything matched —
                # an autotag run that produces only unmatched is still an
                # "auto event" the user may want to look at.
                image_state_repo.mark_tagged(
                    session, item.record_id,
                    origin="autotag",
                    model_id=self._tagger_model_id,
                )

            if session is not None:
                session.commit()
        finally:
            if session is not None:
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
        self.view.caption_pane.set_tags(
            item.tags, unmatched=unmatched, unknown_user_tags=unknown,
            tag_confidences=tag_confs,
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

    # ------------------------------------------------------------------
    # Unmatched-tag context-menu handlers (Flow A/B/C)
    # ------------------------------------------------------------------

    def on_unmatched_add_as_is(self, raw: str):
        """Flow A: insert raw as user_tag, create self-mapping, promote."""
        if self._primary_index < 0:
            return
        item = self.collection.get_item(self._primary_index)
        if item is None:
            return
        session = self._open_db_session()
        if session is None:
            return
        try:
            from src.repositories import user_tag_repo, autotag_mapping_repo
            user_tag_repo.upsert(session, raw)
            ut = user_tag_repo.get_by_name(session, raw)
            autotag_mapping_repo.upsert(
                session, raw_tag=raw, user_tag=ut, source_model_id=None
            )
            session.commit()
        finally:
            session.close()
        # Promote across every loaded image that carries this raw as an
        # unmatched tag — not just the current one. Matches the design plan's
        # intent: "other images with the same raw tag will see it
        # auto-matched on their next render pass."
        self.promote_raw_across_dataset(raw, raw)
        self._invalidate_suggestion_cache()
        self._refresh_completer_from_user_tags()

    def promote_raw_across_dataset(self, raw_tag: str, user_tag_name: str) -> int:
        """Walk every loaded CaptionItem and promote any item that has
        `raw_tag` as an unmatched autotag onto its user-tag list as
        `user_tag_name`. Clears the in-memory + image_unmatched_autotag rows
        for each, refreshes indicators, and re-renders the active item.

        Returns the number of items promoted. Safe to call when there's no
        active item; the in-memory unmatched set still gets cleared.
        """
        targets = [
            item for item in self.collection.get_all_items_flat()
            if item.has_unmatched_autotag(raw_tag)
        ]
        if not targets:
            return 0

        session = self._open_db_session()
        try:
            if session is not None:
                from src.repositories import image_tag_repo
                for item in targets:
                    if item.record_id is not None:
                        image_tag_repo.remove_unmatched(
                            session, item.record_id, raw_tag,
                        )
                session.commit()
        finally:
            if session is not None:
                session.close()

        for item in targets:
            item.promote_unmatched_to_user_tag(raw_tag, user_tag_name)
            self._refresh_indicators_for(item)
        self.tag_vocab.add_tag(user_tag_name)
        self._render_active_item()
        return len(targets)

    def on_unmatched_match_requested(self, raw: str):
        """Flow B: prompt user for an existing user_tag; if found, persist
        mapping and prompt 'apply to N others'."""
        if self._primary_index < 0:
            return
        item = self.collection.get_item(self._primary_index)
        if item is None:
            return

        # Build the list of available user tags for an autocomplete dialog.
        session = self._open_db_session()
        if session is None:
            return
        try:
            from src.repositories import user_tag_repo, autotag_mapping_repo, image_tag_repo
            user_names = user_tag_repo.all_names(session)
        finally:
            session.close()

        from PyQt6.QtWidgets import QInputDialog, QMessageBox
        chosen, ok = QInputDialog.getItem(
            self.view, "Match autotag",
            f'Match raw tag "{raw}" to which user tag?',
            user_names, 0, True,
        )
        if not ok or not chosen.strip():
            return
        chosen = chosen.strip()

        session = self._open_db_session()
        if session is None:
            return
        try:
            ut = user_tag_repo.upsert(session, chosen)
            autotag_mapping_repo.upsert(
                session, raw_tag=raw, user_tag=ut, source_model_id=None,
            )
            session.commit()
        finally:
            session.close()

        # Find OTHER loaded items with the same unmatched raw tag.
        others = [
            it for it in self.collection.get_all_items_flat()
            if it is not item and it.has_unmatched_autotag(raw)
        ]
        apply_to_others = False
        if others:
            reply = QMessageBox.question(
                self.view, "Apply to other images?",
                f'{len(others)} other image(s) currently carry "{raw}" as an '
                f'unmatched autotag. Apply this mapping ("{raw}" → '
                f'"{chosen}") to all of them now?',
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes,
            )
            if reply == QMessageBox.StandardButton.Cancel:
                return
            apply_to_others = reply == QMessageBox.StandardButton.Yes

        if apply_to_others:
            # Promote everywhere via the shared helper.
            self.promote_raw_across_dataset(raw, chosen)
        else:
            # Only the current image. We still go through the helper logic
            # inline so DB + memory + indicators stay consistent.
            session = self._open_db_session()
            try:
                if session is not None and item.record_id is not None:
                    image_tag_repo.remove_unmatched(session, item.record_id, raw)
                    session.commit()
            finally:
                if session is not None:
                    session.close()
            item.promote_unmatched_to_user_tag(raw, chosen)
            self.tag_vocab.add_tag(chosen)
            self._refresh_indicators_for(item)
            self._render_active_item()

    def on_unmatched_deleted(self, raw: str):
        if self._primary_index < 0:
            return
        item = self.collection.get_item(self._primary_index)
        if item is None:
            return
        item.remove_unmatched_autotag(raw)
        if item.record_id is not None:
            session = self._open_db_session()
            if session is not None:
                try:
                    from src.repositories import (
                        image_tag_repo,
                        image_unmatched_dismissed_repo,
                    )
                    image_tag_repo.remove_unmatched(session, item.record_id, raw)
                    # Record dismissal so the next tagger run on THIS
                    # image doesn't reintroduce the same raw. Other images
                    # carrying the same raw are unaffected.
                    image_unmatched_dismissed_repo.add(
                        session, item.record_id, raw,
                    )
                    session.commit()
                finally:
                    session.close()
        self._refresh_indicators_for(item)
        self._render_active_item()

    def on_unmatched_match_suggested(self, raw: str, user_tag_name: str):
        """Accept a fuzzy suggestion: create user_tag + autotag_mapping
        (so future tagger runs auto-match), then promote across the
        loaded dataset just like the existing match flow."""
        if not raw or not user_tag_name:
            return
        session = self._open_db_session()
        try:
            if session is not None:
                from src.repositories import (
                    autotag_mapping_repo, user_tag_repo,
                )
                ut = user_tag_repo.upsert(session, user_tag_name)
                autotag_mapping_repo.upsert(
                    session, raw_tag=raw, user_tag=ut, source_model_id=None,
                )
                session.commit()
        finally:
            if session is not None:
                session.close()
        self.promote_raw_across_dataset(raw, user_tag_name)
        self._invalidate_suggestion_cache()

    def on_unmatched_ignore_requested(self, raw: str):
        """Globally ignore the raw tag. Adds an autotag_ignore row,
        wipes every loaded image's instance of this raw, and refreshes
        indicators."""
        if not raw:
            return
        session = self._open_db_session()
        try:
            if session is not None:
                from src.repositories import (
                    autotag_ignore_repo, image_tag_repo,
                )
                autotag_ignore_repo.add(session, raw)
                # Bulk remove from every loaded image's persisted
                # unmatched rows in one statement.
                record_ids = [
                    it.record_id
                    for it in self.collection.get_all_items_flat()
                    if it.record_id is not None
                ]
                if record_ids:
                    image_tag_repo.remove_unmatched_for_raw_across(
                        session, record_ids, raw,
                    )
                session.commit()
        finally:
            if session is not None:
                session.close()
        # In-memory: drop from every loaded item.
        for it in self.collection.get_all_items_flat():
            if it.has_unmatched_autotag(raw):
                it.remove_unmatched_autotag(raw)
                self._refresh_indicators_for(it)
        self._render_active_item()
        self._invalidate_suggestion_cache()

    def on_unmatched_accept_for_image(self, raw: str):
        """Single-key `a` accept: take the selected unmatched raw on the
        ACTIVE image, normalize it, add to user_tag vocab + this item's
        user_tags, record per-image dismissal so it doesn't come back on
        re-tag. No cross-dataset promotion, no autotag_mapping."""
        if self._primary_index < 0:
            return
        item = self.collection.get_item(self._primary_index)
        if item is None or not item.has_unmatched_autotag(raw):
            return

        from src.utils import fuzzy_match
        from src.repositories import (
            image_tag_repo,
            image_unmatched_dismissed_repo,
            user_tag_repo,
        )
        canonical = fuzzy_match.normalize(raw)
        if not canonical:
            return

        session = self._open_db_session()
        try:
            if session is not None:
                user_tag_repo.upsert(session, canonical)
                if item.record_id is not None:
                    image_tag_repo.remove_unmatched(
                        session, item.record_id, raw,
                    )
                    image_unmatched_dismissed_repo.add(
                        session, item.record_id, raw,
                    )
                session.commit()
        finally:
            if session is not None:
                session.close()

        item.remove_unmatched_autotag(raw)
        item.add_tag(canonical)
        self.tag_vocab.add_tag(canonical)
        self._refresh_indicators_for(item)
        self._refresh_completer_from_user_tags()
        self._render_active_item()
        self._invalidate_suggestion_cache()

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

    def _invalidate_suggestion_cache(self):
        self._suggestion_cache.clear()
        self._user_tag_names_cache = None

    def _refresh_completer_from_user_tags(self):
        """T3-A: the tag-entry completer suggests from `user_tag` table
        names only — NOT from raw unmatched autotags that have appeared
        in loaded datasets. This keeps the autocomplete a tool for picking
        from the canonical vocabulary, not a noise dispenser."""
        names = self._get_user_tag_names()
        try:
            self.view.caption_pane.set_completer_strings(sorted(names))
        except AttributeError:
            # Older view stub in tests: fall back silently.
            pass

    def on_delete_unmatched_for_images(self, indices: list[int]):
        """Right-click → "Delete all unmatched tags" on the thumbnail pane.

        Wipes every unmatched-autotag row (in-memory `CaptionItem` list AND
        the persisted `image_unmatched_autotag` rows) for every image at
        the given displayed-pane indices. Updates thumbnail asterisks +
        subdir highlights + the active item's caption pane in one shot.
        """
        if not indices:
            return
        displayed = self.collection.get_displayed_items()
        targets = [displayed[i] for i in indices if 0 <= i < len(displayed)]
        if not targets:
            return

        session = self._open_db_session()
        try:
            if session is not None:
                from src.repositories import image_tag_repo
                for item in targets:
                    if item.record_id is not None:
                        image_tag_repo.clear_unmatched_for_image(
                            session, item.record_id,
                        )
                session.commit()
        finally:
            if session is not None:
                session.close()

        for item in targets:
            # Clear the in-memory list. (Does NOT touch the .txt — unmatched
            # are never written to disk.)
            item.set_unmatched_autotags([])

        # Refresh indicators for every affected thumbnail row, then re-
        # render the active item so the caption pane drops the red rows.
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
