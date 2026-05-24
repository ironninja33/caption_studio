"""Wires `UnmatchedDashboardDialog` signals to the existing services
and `ManualCaptionerController` verbs. The dashboard owns no state —
this controller refreshes from the DB on demand and after every action.
"""
from __future__ import annotations

from src.repositories import (
    autotag_ignore_repo,
    autotag_mapping_repo,
    image_tag_repo,
    user_tag_repo,
)
from src.services import tag_harmonization_service  # noqa: F401  (future use)
from src.utils import fuzzy_match


class UnmatchedDashboardController:
    def __init__(self, dialog, manual_controller, open_session):
        """`open_session` is a zero-arg callable returning a fresh
        SQLAlchemy session (or None)."""
        self.dialog = dialog
        self.manual = manual_controller
        self._open_session = open_session
        self._wire()
        self.refresh()

    def _wire(self):
        self.dialog.refresh_requested.connect(self.refresh)
        self.dialog.promote_requested.connect(self.on_promote)
        self.dialog.map_suggested_requested.connect(self.on_map_suggested)
        self.dialog.map_to_existing_requested.connect(self.on_map_to_existing)
        self.dialog.ignore_requested.connect(self.on_ignore)
        self.dialog.delete_all_requested.connect(self.on_delete_all)

    # ------------------------------------------------------------------
    # Refresh
    # ------------------------------------------------------------------

    def refresh(self):
        collection = self.manual.collection
        record_ids = [
            it.record_id for it in collection.get_all_items_flat()
            if it.record_id is not None
        ]
        if not record_ids:
            self.dialog.set_rows([], {}, [])
            return
        session = self._open_session()
        try:
            rows = image_tag_repo.aggregate_unmatched_for_records(
                session, record_ids,
            )
            user_tag_names = user_tag_repo.all_names(session)
            ignored_lower = autotag_ignore_repo.list_lower(session)
        finally:
            if session is not None:
                session.close()

        # Client-side ignore filter — DB-side too once `apply` is run on a
        # re-tag, but the dashboard surfaces what's IN image_unmatched_autotag
        # right now. If a raw was just ignored its rows may still be there
        # until the user re-runs the tagger — so we filter on display.
        rows = [r for r in rows if r.raw_tag.lower() not in ignored_lower]

        suggestions: dict[str, tuple[str, float] | None] = {}
        for r in rows:
            suggestions[r.raw_tag.lower()] = fuzzy_match.suggest_match(
                r.raw_tag, user_tag_names, threshold=0.85,
            )
        self.dialog.set_rows(rows, suggestions, user_tag_names)

    # ------------------------------------------------------------------
    # Per-row actions
    # ------------------------------------------------------------------

    def on_promote(self, raw: str):
        """Promote as-is — normalize, create user_tag + autotag_mapping,
        promote across dataset."""
        if not raw:
            return
        canonical = fuzzy_match.normalize(raw)
        if not canonical:
            return
        session = self._open_session()
        try:
            if session is not None:
                ut = user_tag_repo.upsert(session, canonical)
                autotag_mapping_repo.upsert(
                    session, raw_tag=raw, user_tag=ut, source_model_id=None,
                )
                session.commit()
        finally:
            if session is not None:
                session.close()
        self.manual.promote_raw_across_dataset(raw, canonical)
        self.manual._invalidate_suggestion_cache()
        self.manual._refresh_completer_from_user_tags()
        self.refresh()

    def on_map_suggested(self, raw: str, user_tag_name: str):
        # Reuse the same flow as the caption-pane right-click.
        self.manual.on_unmatched_match_suggested(raw, user_tag_name)
        self.refresh()

    def on_map_to_existing(self, raw: str, user_tag_name: str):
        if not raw or not user_tag_name:
            return
        session = self._open_session()
        try:
            if session is not None:
                ut = user_tag_repo.upsert(session, user_tag_name)
                autotag_mapping_repo.upsert(
                    session, raw_tag=raw, user_tag=ut, source_model_id=None,
                )
                session.commit()
        finally:
            if session is not None:
                session.close()
        self.manual.promote_raw_across_dataset(raw, user_tag_name)
        self.manual._invalidate_suggestion_cache()
        self.refresh()

    def on_ignore(self, raw: str):
        self.manual.on_unmatched_ignore_requested(raw)
        self.refresh()

    def on_delete_all(self, raw: str):
        """Wipe this raw's unmatched rows from every loaded image, no
        ignore-list addition."""
        if not raw:
            return
        collection = self.manual.collection
        record_ids = [
            it.record_id for it in collection.get_all_items_flat()
            if it.record_id is not None
        ]
        session = self._open_session()
        try:
            if session is not None and record_ids:
                image_tag_repo.remove_unmatched_for_raw_across(
                    session, record_ids, raw,
                )
                session.commit()
        finally:
            if session is not None:
                session.close()
        for it in collection.get_all_items_flat():
            if it.has_unmatched_autotag(raw):
                it.remove_unmatched_autotag(raw)
                self.manual._refresh_indicators_for(it)
        self.manual._render_active_item()
        self.refresh()
