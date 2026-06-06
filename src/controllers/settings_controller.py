from datetime import datetime, timedelta, timezone

from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtWidgets import QComboBox

from src.models.settings import AppSettings
from src.views.settings_dialog import SettingsDialog
from src.utils.gemini_list_worker import GeminiListWorker


_CACHE_TTL_HOURS = 24


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


class SettingsController(QObject):
    # Emitted whenever the union (cache ∪ extras) of available Gemini models
    # changes. Connected listeners should call populate_gemini_dropdown again.
    gemini_models_changed = pyqtSignal(list)
    # Short human-readable status text for the UI ("Last refreshed: ...",
    # "Refresh failed: ...", "No API key").
    gemini_models_status = pyqtSignal(str)
    # Emitted after a user_tag rename (or merge) has been committed to the
    # DB. AppController routes this to the manual controller so the open
    # dataset's .txt files reflect the new name.
    user_tag_renamed = pyqtSignal(str, str)  # old_name, new_name
    # Emitted when the user picks a new unmatched-tag highlight color. The
    # manual controller pushes the new color into every UI surface that
    # renders the indicator.
    highlight_color_changed = pyqtSignal(str)
    # Emitted when the user picks a new captioned-subdir color. The bulk
    # controller pushes it into the bulk view's subdir list.
    captioned_color_changed = pyqtSignal(str)
    # Emitted when the user picks a new passthrough-block (review-row) color.
    passthrough_block_color_changed = pyqtSignal(str)
    # Emitted when the user picks a new individually-accepted color.
    individually_accepted_color_changed = pyqtSignal(str)
    # Emitted when the harmonization tab creates a new (raw_tag, user_tag)
    # mapping. The manual controller listens and promotes any matching
    # unmatched rows on already-loaded images.
    mapping_added = pyqtSignal(str, str)  # raw_tag, user_tag_name
    # Tag-state actions dispatched from the harmonization tab (right-click
    # on a whitelist row). Routed to the manual controller.
    harmonization_tag_action = pyqtSignal(str, str)  # user_tag, action_id
    # One-click suggestion actions from the suggestions panel.
    harmonization_promote_suggestion = pyqtSignal(str)
    harmonization_delete_from_whitelist = pyqtSignal(str)

    def __init__(self, settings: AppSettings, collection_model=None):
        super().__init__()
        self.settings = settings
        self.collection_model = collection_model
        self._refresh_in_flight: bool = False
        self._refresh_worker: GeminiListWorker | None = None

    # ------------------------------------------------------------------
    # Settings dialog
    # ------------------------------------------------------------------

    def open_dialog(self, parent=None) -> bool:
        """Opens the settings dialog. Returns True if settings were changed."""
        dialog = SettingsDialog(parent)

        # Track API key on entry so we can detect a change on save.
        original_api_key = self.settings.gemini_api_key

        # Wire the refresh button to the live (already-instantiated) controller
        # so users see status updates while the dialog is open.
        dialog.refresh_gemini_models_requested.connect(
            lambda: self.refresh_gemini_models(force=True)
        )
        self.gemini_models_status.connect(dialog.set_gemini_refresh_status)

        # Wire the harmonization tab.
        self._wire_harmonization_tab(dialog)
        # Wire the parallel ignore-list sub-tab.
        self._wire_ignore_tab(dialog)

        dialog.set_settings({
            "gemini_api_key": self.settings.gemini_api_key,
            "gemini_models_cache": list(self.settings.gemini_models_cache),
            "gemini_models_cache_fetched_at": self.settings.gemini_models_cache_fetched_at,
            "gemini_extra_models": list(self.settings.gemini_extra_models),
            "hf_caption_models": list(self.settings.hf_caption_models),
            "hf_tag_models": list(self.settings.hf_tag_models),
            "hf_api_key": self.settings.hf_api_key,
            "gemini_prompts": {p["name"]: p["content"]
                              for p in self.settings.list_gemini_prompts()},
            "hf_prompts": {p["name"]: p["content"]
                          for p in self.settings.list_huggingface_prompts()},
        })

        try:
            if dialog.exec():
                new = dialog.get_settings()
                self.settings.gemini_api_key = new["gemini_api_key"]
                self.settings.gemini_extra_models = new["gemini_extra_models"]
                self.settings.hf_caption_models = new["hf_caption_models"]
                self.settings.hf_tag_models = new["hf_tag_models"]
                self.settings.hf_api_key = new["hf_api_key"]

                for name, content in new.get("gemini_prompts", {}).items():
                    self.settings.save_prompt("gemini", name, content)
                for name, content in new.get("hf_prompts", {}).items():
                    self.settings.save_prompt("huggingface", name, content)

                self.settings.save()

                if new["gemini_api_key"] != original_api_key:
                    self.on_api_key_changed()
                else:
                    # Extras may have changed; ask listeners to repopulate.
                    self.gemini_models_changed.emit(self._available_models())
                return True
            return False
        finally:
            try:
                dialog.refresh_gemini_models_requested.disconnect()
            except TypeError:
                pass
            try:
                self.gemini_models_status.disconnect(dialog.set_gemini_refresh_status)
            except TypeError:
                pass

    # ------------------------------------------------------------------
    # Gemini model cache
    # ------------------------------------------------------------------

    def refresh_gemini_models(self, force: bool = False):
        """Trigger a (single) background refresh of the Gemini model cache.

        No-op if a refresh is already in flight, or if the cache is fresh
        and `force` is False.
        """
        if self._refresh_in_flight:
            return
        if not force:
            fetched_at = _parse_iso(self.settings.gemini_models_cache_fetched_at)
            if fetched_at and _now_utc() - fetched_at < timedelta(hours=_CACHE_TTL_HOURS):
                return
        if not self.settings.gemini_api_key:
            self.gemini_models_status.emit("No API key")
            return

        self._refresh_in_flight = True
        worker = GeminiListWorker(self.settings.gemini_api_key)
        worker.done.connect(self._on_models_fetched)
        worker.failed.connect(self._on_models_failed)
        worker.finished.connect(self._on_refresh_thread_done)
        self._refresh_worker = worker
        worker.start()

    def on_api_key_changed(self):
        """Drop cache freshness and force a refresh — used when the API key
        changes so we don't show stale models tied to the old credential."""
        self.settings.gemini_models_cache_fetched_at = None
        self.settings.save()
        self.refresh_gemini_models(force=True)

    def _on_models_fetched(self, models: list):
        # Runs on the main thread (auto-connected from worker signal).
        self.settings.gemini_models_cache = list(models)
        self.settings.gemini_models_cache_fetched_at = _now_utc().isoformat(timespec="seconds")
        self.settings.save()
        ts = _now_utc().strftime("%Y-%m-%d %H:%M")
        self.gemini_models_changed.emit(self._available_models())
        self.gemini_models_status.emit(f"Last refreshed: {ts}")

    def _on_models_failed(self, msg: str):
        self.gemini_models_status.emit(f"Refresh failed: {msg}")

    def _on_refresh_thread_done(self):
        self._refresh_in_flight = False
        self._refresh_worker = None

    def _available_models(self) -> list[str]:
        return sorted(set(list(self.settings.gemini_models_cache or [])
                          + list(self.settings.gemini_extra_models or [])))

    # ------------------------------------------------------------------
    # Dropdown helper (manual + bulk share this)
    # ------------------------------------------------------------------

    def populate_gemini_dropdown(self, combo: QComboBox, role: str):
        """role: 'manual' or 'bulk'.
        Idempotent: safe to call repeatedly (initial load, post-refresh,
        post-settings-save).
        """
        cache = list(self.settings.gemini_models_cache or [])
        extras = list(self.settings.gemini_extra_models or [])
        extras_set = set(extras)
        models = sorted(set(cache) | extras_set)

        last_attr = ("last_manual_gemini_model"
                     if role == "manual"
                     else "last_bulk_gemini_model")
        persisted = getattr(self.settings, last_attr)
        prior_text = combo.currentText()
        prior_name = _unprefix(prior_text)

        combo.blockSignals(True)
        combo.clear()

        unavailable_shown = False
        if persisted and persisted not in models:
            combo.addItem(f"{persisted} (unavailable)")
            idx = combo.count() - 1
            item_model = combo.model()
            if item_model is not None and hasattr(item_model, "item"):
                m_item = item_model.item(idx)
                if m_item is not None:
                    m_item.setEnabled(False)
            combo.setItemData(idx, {"name": persisted, "unavailable": True},
                              role=Qt.ItemDataRole.UserRole)
            unavailable_shown = True

        for m in models:
            label = ("★ " + m) if m in extras_set else m
            combo.addItem(label)
            combo.setItemData(combo.count() - 1,
                              {"name": m, "is_extra": m in extras_set},
                              role=Qt.ItemDataRole.UserRole)

        # Restore selection. If the persisted selection is genuinely missing
        # AND we showed the (unavailable) placeholder, leave the combo on the
        # placeholder so the user can see what went away — the next user
        # action picks a real model.
        target = None
        if persisted and persisted in models:
            target = persisted
        elif unavailable_shown:
            target = None  # stay on placeholder at index 0
        elif prior_name and prior_name in models:
            target = prior_name
        elif models:
            target = models[0]

        if target is not None:
            target_label = ("★ " + target) if target in extras_set else target
            idx = combo.findText(target_label)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        elif unavailable_shown:
            combo.setCurrentIndex(0)

        combo.blockSignals(False)

        # Wire (once) the persistence of subsequent user-driven changes.
        if not getattr(combo, "_persist_wired", False):
            combo.currentIndexChanged.connect(
                lambda _idx, c=combo, r=role: self._persist_selection_from_combo(c, r)
            )
            combo._persist_wired = True

    def _persist_selection_from_combo(self, combo: QComboBox, role: str):
        data = combo.currentData(role=Qt.ItemDataRole.UserRole)
        if not isinstance(data, dict):
            return
        if data.get("unavailable"):
            return
        name = data.get("name")
        if not name:
            return
        attr = ("last_manual_gemini_model"
                if role == "manual"
                else "last_bulk_gemini_model")
        if getattr(self.settings, attr) != name:
            setattr(self.settings, attr, name)
            self.settings.save()


    # ------------------------------------------------------------------
    # Harmonization tab
    # ------------------------------------------------------------------

    def _compute_per_state_counts(
        self, user_tag_names: set[str],
    ) -> dict[str, dict[str, int]]:
        """For each whitelist name, count loaded `image_tag` rows by state.
        Returns {whitelist_name: {'manual': n, 'whitelist': n, 'accepted': n,
        'blocked': n}}."""
        out: dict[str, dict[str, int]] = {
            n: {"manual": 0, "whitelist": 0, "accepted": 0, "blocked": 0}
            for n in user_tag_names
        }
        if self.collection_model is None or not user_tag_names:
            return out
        try:
            from src.db.engine import get_session_factory
            from src.repositories import image_tag_repo
            session = get_session_factory()()
        except Exception:
            return out
        try:
            ids = [
                it.record_id for it in self.collection_model.get_all_items_flat()
                if it.record_id is not None
            ]
            if not ids:
                return out
            from src.db.schema import ImageTag
            from sqlalchemy import select, func
            lower_set = {n.lower(): n for n in user_tag_names}
            rows = session.execute(
                select(ImageTag.tag_text, ImageTag.state).where(
                    ImageTag.image_id.in_(ids),
                )
            ).all()
            for r in rows:
                canon = lower_set.get((r.tag_text or "").lower())
                if canon is None:
                    continue
                if r.state == "manual":
                    out[canon]["manual"] += 1
                elif r.state == "whitelist":
                    out[canon]["whitelist"] += 1
                elif r.state == "individually_accepted":
                    out[canon]["accepted"] += 1
                elif r.state == "individually_blocked":
                    out[canon]["blocked"] += 1
        finally:
            session.close()
        return out

    def _compute_dataset_counts(self, user_tag_names: set[str]) -> dict[str, int]:
        """For each user tag, count how many images in the currently loaded
        dataset carry that tag (case-insensitive match against the .txt-
        parsed tag list). Returns an empty dict if no collection is wired."""
        if self.collection_model is None:
            return {}
        try:
            items = self.collection_model.get_all_items_flat()
        except Exception:
            return {}
        # Build a lower→canonical map so we can return counts keyed by the
        # canonical (DB) casing while matching case-insensitively.
        lower_to_canonical = {n.lower(): n for n in user_tag_names}
        counts: dict[str, int] = {n: 0 for n in user_tag_names}
        for item in items:
            seen_in_this_item: set[str] = set()
            for tag in item.tags:
                key = tag.strip().lower()
                canonical = lower_to_canonical.get(key)
                if canonical is None:
                    continue
                # Don't double-count if an image has the same tag twice.
                if canonical in seen_in_this_item:
                    continue
                seen_in_this_item.add(canonical)
                counts[canonical] += 1
        return counts

    def _wire_harmonization_tab(self, dialog: SettingsDialog) -> None:
        tab = dialog.harmonization_tab

        def open_session():
            try:
                from src.db.engine import get_session_factory
                return get_session_factory()()
            except Exception:
                return None

        def refresh_table():
            session = open_session()
            if session is None:
                return
            try:
                from src.repositories import (
                    user_tag_repo, autotag_mapping_repo,
                )
                names = user_tag_repo.all_names(session)
                mappings = autotag_mapping_repo.list_all(session)
                by_name: dict[str, list[tuple[int, str]]] = {n: [] for n in names}
                for m, ut in mappings:
                    by_name.setdefault(ut.name, []).append((m.id, m.raw_tag))
                counts = self._compute_dataset_counts(set(by_name.keys()))
                psc = self._compute_per_state_counts(set(by_name.keys()))
                tab.set_data(by_name, counts, per_state_counts=psc)
            finally:
                session.close()
            refresh_suggestions()

        def refresh_suggestions():
            session = open_session()
            if session is None:
                return
            try:
                from src.repositories import image_tag_lineage_repo
                wl = image_tag_lineage_repo.whitelist_suggestions(
                    session, min_accepts=3,
                )
                blk = image_tag_lineage_repo.block_suggestions(
                    session, min_blocks=3,
                )
            finally:
                session.close()
            tab.set_suggestions(
                [(s.raw_key, s.accepts, s.images_touched) for s in wl],
                [(s.tag_text, s.blocks, s.images_touched, s.block_rate)
                 for s in blk],
            )

        def on_add_mapping(user_tag_name: str, raw_tag: str):
            session = open_session()
            if session is None:
                return
            try:
                from src.repositories import user_tag_repo, autotag_mapping_repo
                ut = user_tag_repo.upsert(session, user_tag_name)
                autotag_mapping_repo.upsert(
                    session, raw_tag=raw_tag, user_tag=ut, source_model_id=None,
                )
                session.commit()
            finally:
                session.close()
            refresh_table()
            # Announce so the manual controller can promote any pre-existing
            # unmatched rows in the open dataset that this mapping now
            # covers (otherwise the unmatched red rows stay until next
            # tagger run).
            self.mapping_added.emit(raw_tag, user_tag_name)

        def on_delete_mapping(mapping_id: int):
            session = open_session()
            if session is None:
                return
            try:
                from src.repositories import autotag_mapping_repo
                autotag_mapping_repo.delete_by_id(session, mapping_id)
                session.commit()
            finally:
                session.close()
            refresh_table()

        def on_rename_user_tag(old_name: str, new_name: str):
            old_name = (old_name or "").strip()
            new_name = (new_name or "").strip()
            if not old_name or not new_name or old_name == new_name:
                return
            session = open_session()
            if session is None:
                return
            try:
                from src.repositories import user_tag_repo
                existing = user_tag_repo.get_by_name(session, new_name)
                source = user_tag_repo.get_by_name(session, old_name)
                if source is None:
                    return
                # Pure rename vs case-insensitive merge.
                if existing is not None and existing.id != source.id:
                    user_tag_repo.merge_into(session, old_name, new_name)
                else:
                    user_tag_repo.rename(session, old_name, new_name)
                session.commit()
            finally:
                session.close()
            refresh_table()
            # Route the rename to the open dataset so .txt files agree.
            self.user_tag_renamed.emit(old_name, new_name)

        def on_highlight_color_changed(hex_color: str):
            self.settings.unmatched_highlight_color = hex_color
            self.settings.save()
            self.highlight_color_changed.emit(hex_color)

        def on_captioned_color_changed(hex_color: str):
            self.settings.captioned_highlight_color = hex_color
            self.settings.save()
            self.captioned_color_changed.emit(hex_color)

        def on_passthrough_color_changed(hex_color: str):
            self.settings.passthrough_block_color = hex_color
            self.settings.save()
            self.passthrough_block_color_changed.emit(hex_color)

        def on_indiv_accepted_color_changed(hex_color: str):
            self.settings.individually_accepted_color = hex_color
            self.settings.save()
            self.individually_accepted_color_changed.emit(hex_color)

        def on_tag_action(user_tag: str, action_id: str):
            """Settings-tab action routed via the same dispatch the
            caption pane uses. The manual controller listens for the
            equivalent signal."""
            # Re-emit on a controller-level signal that the app_controller
            # can route into the manual controller's action dispatcher.
            self.harmonization_tag_action.emit(user_tag, action_id)
            refresh_table()

        def on_promote_suggestion(raw_key: str):
            self.harmonization_promote_suggestion.emit(raw_key)
            refresh_table()

        def on_delete_from_whitelist_suggestion(tag_text: str):
            self.harmonization_delete_from_whitelist.emit(tag_text)
            refresh_table()

        tab.set_highlight_color(self.settings.unmatched_highlight_color)
        tab.set_captioned_color(self.settings.captioned_highlight_color)
        tab.set_passthrough_block_color(self.settings.passthrough_block_color)
        tab.set_indiv_accepted_color(self.settings.individually_accepted_color)
        tab.add_mapping_requested.connect(on_add_mapping)
        tab.delete_mapping_requested.connect(on_delete_mapping)
        tab.rename_user_tag_requested.connect(on_rename_user_tag)
        tab.refresh_requested.connect(refresh_table)
        tab.highlight_color_changed.connect(on_highlight_color_changed)
        tab.captioned_color_changed.connect(on_captioned_color_changed)
        tab.passthrough_block_color_changed.connect(on_passthrough_color_changed)
        tab.individually_accepted_color_changed.connect(
            on_indiv_accepted_color_changed
        )
        tab.tag_action_requested.connect(on_tag_action)
        tab.promote_suggestion_requested.connect(on_promote_suggestion)
        tab.delete_from_whitelist_suggestion_requested.connect(
            on_delete_from_whitelist_suggestion
        )

        refresh_table()

    def _wire_ignore_tab(self, dialog: SettingsDialog) -> None:
        """Mirror of the right-click 'Ignore raw tag forever' flow: list
        every autotag_ignore row, support add/remove with a confirmation.
        """
        from src.repositories import autotag_ignore_repo
        from src.db.engine import get_session_factory

        tab = getattr(dialog, "ignore_tab", None)
        if tab is None:
            return

        def refresh_list():
            session = get_session_factory()()
            try:
                rows = autotag_ignore_repo.list_all(session)
                names = sorted({r.raw_tag for r in rows}, key=str.lower)
            finally:
                session.close()
            tab.set_entries(names)

        def on_add(raw: str):
            raw = (raw or "").strip()
            if not raw:
                return
            session = get_session_factory()()
            try:
                autotag_ignore_repo.add(session, raw)
                # Wipe currently-loaded autotag-origin rows for this raw
                # via image_tag.state filter (Phase 5).
                if self.collection_model is not None:
                    record_ids = [
                        it.record_id for it in
                        self.collection_model.get_all_items_flat()
                        if it.record_id is not None
                    ]
                    if record_ids:
                        from sqlalchemy import delete as sql_delete, func, or_
                        from src.db.schema import ImageTag
                        autotag_states = (
                            "whitelist", "individually_accepted",
                            "individually_blocked", "unmatched",
                        )
                        session.execute(
                            sql_delete(ImageTag).where(
                                ImageTag.image_id.in_(record_ids),
                                ImageTag.state.in_(autotag_states),
                                or_(
                                    func.lower(ImageTag.raw_tag) == raw.lower(),
                                    func.lower(ImageTag.tag_text) == raw.lower(),
                                ),
                            )
                        )
                session.commit()
            finally:
                session.close()
            refresh_list()

        def on_remove(raws: list):
            session = get_session_factory()()
            try:
                for r in raws:
                    autotag_ignore_repo.remove(session, r)
                session.commit()
            finally:
                session.close()
            refresh_list()

        tab.add_requested.connect(on_add)
        tab.remove_requested.connect(on_remove)
        refresh_list()


def _unprefix(text: str) -> str:
    """Strip the ★ prefix from a combo display label, if present."""
    if text.startswith("★ "):
        return text[2:]
    return text
