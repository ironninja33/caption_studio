"""Reconciles CaptionItem (.txt-backed in-memory state) with the DB.

§4.4 rules: disk wins when both disk and DB have content. DB is preserved
when `.txt` is missing.

Two public entry points:
- `reconcile_items(session, items)` — runs §4.4 against a list of CaptionItems
   already loaded from disk. Used at directory-load time (called from
   DirectoryLoadWorker after items are constructed).
- `on_item_changed(session, item)` — called via CaptionItem.changed signal
   whenever a single image's .txt is written; mirrors the new state into the
   DB and creates a revision.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image
from sqlalchemy.orm import Session

from src.models.caption_item import CaptionItem
from src.repositories import (
    image_record_repo,
    image_tag_repo,
    image_caption_repo,
    image_state_repo,
)
from src.utils.image_hash import image_hash


@dataclass
class HistorySummary:
    matched_images: int = 0
    tagged_in_history: int = 0
    captioned_in_history: int = 0


def reconcile_items(
    session: Session,
    items: list[CaptionItem],
    *,
    default_new_image_state: str = "manual",
) -> None:
    """Reconcile a batch of items with the DB. Called from the worker
    thread that loaded them. Commits should be done by the caller after
    this returns (one transaction per subdir is the recommended
    granularity).

    `default_new_image_state` (Q7) controls how `.txt` tags are classified
    for images whose `image_record` is being created for the first time
    in this call. Valid values: 'manual' | 'whitelist' | 'unmatched'.
    Existing images keep their saved per-tag state — the parameter
    affects only newly-seen images.
    """
    for item in items:
        _reconcile_one(
            session, item,
            default_new_image_state=default_new_image_state,
        )


def _reconcile_one(
    session: Session, item: CaptionItem,
    *, default_new_image_state: str = "manual",
) -> None:
    image_path = item.image_path
    if not image_path.exists():
        return

    width, height = _safe_dimensions(image_path)
    h = image_hash(image_path)
    # Detect new-vs-known BEFORE upsert so Q7's per-image default-state
    # decision is applied only to genuinely-new image records.
    is_new_record = image_record_repo.get_by_hash(session, h) is None
    rec = image_record_repo.upsert(
        session,
        image_hash=h,
        path=image_path,
        width=width,
        height=height,
    )
    item.set_record_id(rec.id)

    txt_path = item.caption_path
    if not txt_path.exists():
        # No .txt on disk → leave DB rows alone. (§4.4 step 3.)
        return

    if is_new_record and default_new_image_state != "manual":
        # Q7 — new image, non-default classification. Apply the user's
        # choice once, then return. No revision created (there was
        # nothing to revert from).
        _ingest_new_with_default_state(
            session, rec.id, item, state=default_new_image_state,
        )
        _reconcile_caption(session, rec.id, item.caption)
        _refresh_state(session, rec.id, item)
        return

    _reconcile_tags(session, rec.id, item)
    _reconcile_caption(session, rec.id, item.caption)
    _refresh_state(session, rec.id, item)


def _ingest_new_with_default_state(
    session: Session, image_id: int, item: CaptionItem, *, state: str,
) -> None:
    """Q7's "Whitelist" / "Unmatched" branches. For each tag in the
    parsed `.txt`, insert an `image_tag` row with the chosen state. For
    'whitelist', also upsert the name into `user_tag`. For 'unmatched',
    the tags are moved out of the writeable bucket; rewrite the `.txt`
    to drop them so disk and DB agree on what's writeable."""
    from datetime import datetime, timezone
    from src.db.schema import ImageTag
    from src.repositories import (
        image_tag_lineage_repo, user_tag_repo,
    )
    from src.repositories.image_tag_repo import (
        STATE_UNMATCHED, STATE_WHITELIST,
    )

    if state not in (STATE_WHITELIST, STATE_UNMATCHED):
        raise ValueError(f"unexpected default state: {state}")

    disk_tags = item.tags
    if not disk_tags:
        return
    now = datetime.now(timezone.utc)
    origin = "autotag" if state == STATE_UNMATCHED else "autotag-harmonized"
    base_pos = 1000 if state == STATE_UNMATCHED else 0

    for pos, tag_text in enumerate(disk_tags):
        user_tag_id = None
        if state == STATE_WHITELIST:
            ut = user_tag_repo.upsert(session, tag_text)
            user_tag_id = ut.id
        session.add(ImageTag(
            image_id=image_id,
            tag_text=tag_text,
            position=base_pos + pos,
            origin=origin,
            state=state,
            user_tag_id=user_tag_id,
            raw_tag=tag_text if state == STATE_UNMATCHED else None,
            updated_at=now,
        ))
        image_tag_lineage_repo.record(
            session, image_id, tag_text,
            from_state=None, to_state=state,
            raw_tag=tag_text if state == STATE_UNMATCHED else None,
        )
    session.flush()

    if state == STATE_UNMATCHED:
        # Strip tags from .txt so disk + DB writeable sets agree.
        item._tags = []
        item._serialize_and_save()


def _reconcile_tags(session: Session, image_id: int, item: CaptionItem) -> None:
    """Mirror the item's writeable tag list into `image_tag` rows in
    WRITEABLE_STATES, preserving non-writeable (unmatched,
    individually_blocked) rows.

    The Phase-3 rewrite (vs. v1):
    - **State preservation across `.txt` edits.** When a `.txt` tag
      matches an existing DB row in `whitelist` or
      `individually_accepted`, the state is preserved (the old code
      flattened every reload back to `origin='user'`).
    - **Non-destructive on non-writeable.** Rows with state
      `unmatched` / `individually_blocked` are never touched —
      they're invisible to the `.txt` by design and only change via
      tagger runs / explicit user actions.
    - **Lineage on transitions.** Every state change recorded.
    """
    from src.repositories.image_tag_repo import (
        STATE_INDIV_ACCEPTED, STATE_MANUAL, STATE_WHITELIST,
        WRITEABLE_STATES,
    )
    from src.repositories import image_tag_lineage_repo

    disk_tags = item.tags
    metadata = item.tag_metadata()

    # Only touch writeable rows. Non-writeable (unmatched / blocked) are
    # invisible to .txt and are managed exclusively by tagger runs +
    # explicit user actions through tag_state_service.
    existing_writeable = image_tag_repo.list_for_image_in_states(
        session, image_id, WRITEABLE_STATES,
    )
    existing_by_lower: dict[str, "ImageTag"] = {
        (t.tag_text or "").lower(): t for t in existing_writeable
    }

    # Quick-path A: same names + same positions → just refresh metadata.
    existing_keys = [(t.tag_text.lower(), t.position) for t in existing_writeable]
    disk_keys = [(t.lower(), pos) for pos, t in enumerate(disk_tags)]
    if existing_keys == disk_keys:
        changed_any = False
        for row in existing_writeable:
            meta_origin, meta_conf = metadata.get(
                row.tag_text.lower(), ("user", None),
            )
            # Manual-to-autotag re-classification (a tagger emitted a
            # name that matches a prior manual row): upgrade state +
            # origin in place.
            if (row.state == STATE_MANUAL
                    and meta_origin == "autotag-harmonized"):
                image_tag_lineage_repo.record(
                    session, image_id, row.tag_text,
                    from_state=STATE_MANUAL, to_state=STATE_WHITELIST,
                    raw_tag=row.raw_tag, source_model_id=row.source_model_id,
                    confidence=meta_conf,
                )
                row.state = STATE_WHITELIST
                row.origin = "autotag-harmonized"
                row.confidence = meta_conf
                changed_any = True
            elif (row.origin != meta_origin and meta_origin != "user"):
                row.origin = meta_origin
                row.confidence = meta_conf
                changed_any = True
            elif row.confidence != meta_conf and meta_origin != "user":
                row.confidence = meta_conf
                changed_any = True
        if changed_any:
            session.flush()
        return

    # Quick-path B: same name set but positions changed (a drag-reorder).
    # Update positions in place; no revision created per the existing
    # §4.4 diff rules that test_reorder_updates_position_no_revision relies on.
    if {k[0] for k in existing_keys} == {k[0] for k in disk_keys}:
        for pos, tag_text in enumerate(disk_tags):
            row = existing_by_lower.get(tag_text.lower())
            if row is None:
                continue
            row.position = pos
            row.tag_text = tag_text
            meta_origin, meta_conf = metadata.get(
                tag_text.lower(), ("user", None),
            )
            # Same re-classification logic as path A.
            if (row.state == STATE_MANUAL
                    and meta_origin == "autotag-harmonized"):
                row.state = STATE_WHITELIST
                row.origin = "autotag-harmonized"
                row.confidence = meta_conf
            elif meta_origin != "user":
                row.origin = meta_origin
                row.confidence = meta_conf
        session.flush()
        return

    # Snapshot the writeable rows into a revision *before* mutating, so
    # the user can revert just the writeable layer (unmatched/blocked
    # are unaffected by revert because they're not in the snapshot).
    if existing_writeable:
        _push_writeable_revision(session, image_id, existing_writeable)

    disk_lower = {t.lower() for t in disk_tags}
    now = datetime.now(timezone.utc)

    # 1) Delete writeable rows whose tag_text is no longer on disk.
    for low_name, row in existing_by_lower.items():
        if low_name not in disk_lower:
            image_tag_lineage_repo.record(
                session, image_id, row.tag_text,
                from_state=row.state, to_state=None,
                raw_tag=row.raw_tag, source_model_id=row.source_model_id,
                confidence=row.confidence,
            )
            session.delete(row)
    session.flush()

    # 2) Upsert each disk tag at its position.
    for pos, tag_text in enumerate(disk_tags):
        low = tag_text.lower()
        meta_origin, meta_conf = metadata.get(low, ("user", None))
        row = existing_by_lower.get(low)
        if row is not None and not _is_deleted(session, row):
            row.tag_text = tag_text
            row.position = pos
            if (row.state == STATE_MANUAL
                    and meta_origin == "autotag-harmonized"):
                image_tag_lineage_repo.record(
                    session, image_id, row.tag_text,
                    from_state=STATE_MANUAL, to_state=STATE_WHITELIST,
                    raw_tag=row.raw_tag, source_model_id=row.source_model_id,
                    confidence=meta_conf,
                )
                row.state = STATE_WHITELIST
                row.origin = "autotag-harmonized"
                row.confidence = meta_conf
            elif meta_origin != "user":
                row.origin = meta_origin
                row.confidence = meta_conf
            row.updated_at = now
        else:
            # New row. Default state = manual unless the in-memory
            # metadata says this name came from a tagger run.
            if meta_origin == "autotag-harmonized":
                state = STATE_WHITELIST
                origin = "autotag-harmonized"
            else:
                state = STATE_MANUAL
                origin = "user"
            from src.db.schema import ImageTag
            new_row = ImageTag(
                image_id=image_id,
                tag_text=tag_text,
                position=pos,
                origin=origin,
                state=state,
                confidence=meta_conf,
                updated_at=now,
            )
            session.add(new_row)
            image_tag_lineage_repo.record(
                session, image_id, tag_text,
                from_state=None, to_state=state,
                confidence=meta_conf,
            )
    session.flush()


def _is_deleted(session: Session, obj) -> bool:
    return obj in session.deleted


def _push_writeable_revision(
    session: Session, image_id: int,
    existing_writeable: list["ImageTag"],
) -> None:
    """Append a revision snapshot of just the writeable rows."""
    import json
    from src.db.schema import ImageTagRevision
    from sqlalchemy import delete as sql_delete, select

    snapshot = [
        {
            "tag_text": t.tag_text,
            "origin": t.origin,
            "state": t.state,
            "source_model_id": t.source_model_id,
            "user_tag_id": t.user_tag_id,
            "raw_tag": t.raw_tag,
            "confidence": t.confidence,
        }
        for t in existing_writeable
    ]
    row = ImageTagRevision(
        image_id=image_id,
        snapshot_json=json.dumps(snapshot),
        created_at=datetime.now(timezone.utc),
    )
    session.add(row)
    session.flush()
    # Cap at REVISION_CAP per-image.
    keep = session.execute(
        select(ImageTagRevision.id)
        .where(ImageTagRevision.image_id == image_id)
        .order_by(ImageTagRevision.id.desc())
        .limit(image_tag_repo.REVISION_CAP)
    ).scalars().all()
    if keep:
        session.execute(
            sql_delete(ImageTagRevision)
            .where(ImageTagRevision.image_id == image_id)
            .where(ImageTagRevision.id.notin_(keep))
        )
        session.flush()


def _reconcile_caption(session: Session, image_id: int, disk_caption: str) -> None:
    existing = image_caption_repo.get(session, image_id)
    if not disk_caption:
        if existing is not None:
            image_caption_repo.delete(session, image_id)
        return
    if existing is not None and existing.text == disk_caption:
        return
    origin = existing.origin if existing is not None else "user"
    source_model_id = existing.source_model_id if existing is not None else None
    image_caption_repo.upsert(
        session, image_id, disk_caption,
        origin=origin, source_model_id=source_model_id,
    )


def _refresh_state(session: Session, image_id: int, item: CaptionItem) -> None:
    if item.tags:
        # Reconciliation can't know whether the disk content is user- or
        # auto-origin; the state row is updated to reflect that *something*
        # is tagged but doesn't claim a specific origin if it wasn't already
        # known.
        image_state_repo.mark_tagged(session, image_id, origin="user")
    else:
        image_state_repo.mark_untagged(session, image_id)

    if item.caption:
        image_state_repo.mark_captioned(session, image_id, origin="user")
    else:
        image_state_repo.mark_uncaptioned(session, image_id)


def on_item_changed(session: Session, item: CaptionItem) -> None:
    """Called when CaptionItem.changed fires (the item just wrote its .txt).

    Updates DB to match the new in-memory state. Creates revisions through
    the repository helpers.
    """
    if item.record_id is None:
        # Item wasn't reconciled yet; do a full reconcile now.
        _reconcile_one(session, item)
        return
    _reconcile_tags(session, item.record_id, item)
    _reconcile_caption(session, item.record_id, item.caption)
    _refresh_state(session, item.record_id, item)


def matching_history_summary(
    session: Session, items: list[CaptionItem],
) -> HistorySummary:
    """Used for the §3.5 auto-populate-from-history popup. Examines the DB
    for images by hash and reports how many already have tag/caption history.
    """
    from src.db.schema import ImageRecord, ImageTag, ImageCaptionCurrent
    from sqlalchemy import select, exists

    summary = HistorySummary()
    for item in items:
        if not item.image_path.exists():
            continue
        h = image_hash(item.image_path)
        rec = session.execute(
            select(ImageRecord).where(ImageRecord.image_hash == h)
        ).scalar_one_or_none()
        if rec is None:
            continue
        summary.matched_images += 1
        has_tags = session.execute(
            select(exists().where(ImageTag.image_id == rec.id))
        ).scalar_one()
        has_caption = session.execute(
            select(exists().where(ImageCaptionCurrent.image_id == rec.id))
        ).scalar_one()
        if has_tags:
            summary.tagged_in_history += 1
        if has_caption:
            summary.captioned_in_history += 1
    return summary


def _safe_dimensions(path: Path) -> tuple[int | None, int | None]:
    try:
        with Image.open(path) as img:
            return img.width, img.height
    except Exception:
        return None, None
