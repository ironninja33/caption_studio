"""Wires `UnmatchedDashboardDialog` signals to `tag_state_service`.

§7.12 cleanup: dashboard uses a single primary-action button per row +
small right-click menu. Backend queries against `image_tag` rows with
`state='unmatched'` (also picks up the legacy `image_unmatched_autotag`
aggregates for back-compat).
"""
from __future__ import annotations

from src.repositories import (
    autotag_ignore_repo,
    image_tag_repo,
    user_tag_repo,
)
from src.utils import fuzzy_match


class UnmatchedDashboardController:
    def __init__(self, dialog, manual_controller, open_session):
        self.dialog = dialog
        self.manual = manual_controller
        self._open_session = open_session
        self._wire()
        self.refresh()

    def _wire(self):
        self.dialog.refresh_requested.connect(self.refresh)
        self.dialog.add_to_whitelist_requested.connect(self.on_add_to_whitelist)
        self.dialog.map_to_suggestion_requested.connect(self.on_map_to_suggestion)
        self.dialog.map_to_whitelist_requested.connect(self.on_map_to_whitelist)
        self.dialog.blacklist_requested.connect(self.on_blacklist)
        self.dialog.delete_all_requested.connect(self.on_delete_all)

    def _loaded_record_ids(self) -> list[int]:
        return [
            it.record_id for it in self.manual.collection.get_all_items_flat()
            if it.record_id is not None
        ]

    def _first_loaded_item(self):
        for it in self.manual.collection.get_all_items_flat():
            if it.record_id is not None:
                return it
        return None

    def refresh(self):
        record_ids = self._loaded_record_ids()
        if not record_ids:
            self.dialog.set_rows([], {}, [])
            return
        session = self._open_session()
        try:
            # Query image_tag with state='unmatched' for the new pipeline.
            from src.db.schema import ImageTag, Model
            from sqlalchemy import func, select
            lower_tag = func.lower(ImageTag.raw_tag)
            stmt = (
                select(
                    lower_tag.label("lower_tag"),
                    func.min(ImageTag.raw_tag).label("display_tag"),
                    func.count().label("cnt"),
                    func.sum(ImageTag.confidence).label("sum_conf"),
                    func.max(ImageTag.confidence).label("max_conf"),
                    func.min(ImageTag.source_model_id).label("min_mid"),
                    func.max(ImageTag.source_model_id).label("max_mid"),
                )
                .where(
                    ImageTag.image_id.in_(record_ids),
                    ImageTag.state == "unmatched",
                )
                .group_by(lower_tag)
                .order_by(
                    func.count().desc(),
                    func.max(ImageTag.confidence).desc().nullslast(),
                )
            )
            rows = []
            for r in session.execute(stmt).all():
                from src.repositories.image_tag_repo import UnmatchedAggregateRow
                min_mid = r.min_mid
                max_mid = r.max_mid
                mid = min_mid if min_mid == max_mid else None
                rows.append(UnmatchedAggregateRow(
                    raw_tag=r.display_tag,
                    count=int(r.cnt),
                    sum_confidence=(
                        float(r.sum_conf) if r.sum_conf is not None else None
                    ),
                    max_confidence=(
                        float(r.max_conf) if r.max_conf is not None else None
                    ),
                    source_model_id=mid,
                ))
            user_tag_names = user_tag_repo.all_names(session)
            ignored_lower = autotag_ignore_repo.list_lower(session)
            model_rows = list(session.execute(
                select(Model).where(Model.kind == "tag")
            ).scalars())
            model_label_for_id = {
                m.id: (m.display_name or m.name) for m in model_rows
            }
        finally:
            if session is not None:
                session.close()

        # Drop already-blacklisted raws from display.
        rows = [r for r in rows if r.raw_tag.lower() not in ignored_lower]

        suggestions: dict[str, tuple[str, float] | None] = {}
        for r in rows:
            suggestions[r.raw_tag.lower()] = fuzzy_match.suggest_match(
                r.raw_tag, user_tag_names, threshold=0.85,
            )
        self.dialog.set_rows(
            rows, suggestions, user_tag_names,
            model_label_for_id=model_label_for_id,
        )

    # ------------------------------------------------------------------
    # Per-row actions — all dispatch to the manual controller's
    # tag_state_service-backed handlers.
    # ------------------------------------------------------------------

    def on_add_to_whitelist(self, raw: str):
        item = self._first_loaded_item()
        if item is None or not raw:
            return
        self.manual._action_add_to_whitelist(item, raw)
        self.refresh()

    def on_map_to_suggestion(self, raw: str, suggested: str):
        if not raw or not suggested:
            return
        from src.services import tag_state_service
        session = self._open_session()
        if session is None:
            return
        try:
            tag_state_service.map_to_whitelist(
                session, raw, suggested,
                model_id=None,
                loaded_image_ids=self._loaded_record_ids(),
            )
            session.commit()
            for it in self.manual.collection.get_all_items_flat():
                if it.record_id is not None:
                    it.sync_from_db(session)
                    it._serialize_and_save()
        finally:
            session.close()
        self.manual._refresh_completer_from_user_tags()
        self.manual._render_active_item()
        self.refresh()

    def on_map_to_whitelist(self, raw: str, chosen: str):
        self.on_map_to_suggestion(raw, chosen)

    def on_blacklist(self, raw: str):
        item = self._first_loaded_item()
        if item is None or not raw:
            return
        self.manual._action_blacklist(item, raw)
        self.refresh()

    def on_delete_all(self, raw: str):
        if not raw:
            return
        record_ids = self._loaded_record_ids()
        session = self._open_session()
        try:
            if session is not None and record_ids:
                from src.db.schema import ImageTag
                from sqlalchemy import delete as sql_delete, func
                session.execute(
                    sql_delete(ImageTag).where(
                        ImageTag.image_id.in_(record_ids),
                        ImageTag.state == "unmatched",
                        func.lower(ImageTag.raw_tag) == raw.lower(),
                    )
                )
                session.commit()
                for it in self.manual.collection.get_all_items_flat():
                    if it.record_id is not None:
                        it.sync_from_db(session)
        finally:
            if session is not None:
                session.close()
        for it in self.manual.collection.get_all_items_flat():
            self.manual._refresh_indicators_for(it)
        self.manual._render_active_item()
        self.refresh()
