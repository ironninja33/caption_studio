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


def reconcile_items(session: Session, items: list[CaptionItem]) -> None:
    """Reconcile a batch of items with the DB. Called from the worker thread
    that loaded them. Commits should be done by the caller after this returns
    (one transaction per subdir is the recommended granularity).
    """
    for item in items:
        _reconcile_one(session, item)


def _reconcile_one(session: Session, item: CaptionItem) -> None:
    image_path = item.image_path
    if not image_path.exists():
        return

    width, height = _safe_dimensions(image_path)
    h = image_hash(image_path)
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

    _reconcile_tags(session, rec.id, item)
    _reconcile_caption(session, rec.id, item.caption)
    _refresh_state(session, rec.id, item)


def _reconcile_tags(session: Session, image_id: int, item: CaptionItem) -> None:
    """Mirror the item's current tag list (and per-tag origin/confidence
    metadata) into `image_tag`. Uses `item.tag_metadata()` so autotag-origin
    rows get `origin='autotag-harmonized'` + `confidence=N` instead of the
    blanket `origin='user'`."""
    disk_tags = item.tags
    metadata = item.tag_metadata()
    existing = image_tag_repo.list_for_image(session, image_id)
    existing_keys = [(t.tag_text.lower(), t.position) for t in existing]
    disk_keys = [(t.lower(), pos) for pos, t in enumerate(disk_tags)]

    if existing_keys == disk_keys:
        # Same names + positions. Don't create a revision, but DO update
        # origin/confidence if the in-memory metadata diverges (e.g. an
        # existing user row gets re-classified after a tagger run).
        changed_any = False
        for row in existing:
            meta_origin, meta_conf = metadata.get(
                row.tag_text.lower(), ("user", None),
            )
            if row.origin != meta_origin or row.confidence != meta_conf:
                row.origin = meta_origin
                row.confidence = meta_conf
                changed_any = True
        if changed_any:
            session.flush()
        return

    # If the disk set (ignoring order) matches the DB set, do a position-only
    # update — no revision created, per §4.4 diff rules. Also update origin /
    # confidence in place since the source-of-truth metadata may have changed.
    existing_by_text = {t.tag_text.lower(): t for t in existing}
    if {k[0] for k in existing_keys} == {k[0] for k in disk_keys}:
        for pos, t in enumerate(disk_tags):
            row = existing_by_text.get(t.lower())
            if row is not None:
                row.position = pos
                row.tag_text = t  # in case the casing changed
                meta_origin, meta_conf = metadata.get(
                    t.lower(), ("user", None),
                )
                row.origin = meta_origin
                row.confidence = meta_conf
        session.flush()
        return

    # Otherwise: full replace. replace_all writes a revision before mutating.
    image_tag_repo.replace_all(
        session, image_id,
        [
            {
                "tag_text": t,
                "origin": metadata.get(t.lower(), ("user", None))[0],
                "confidence": metadata.get(t.lower(), ("user", None))[1],
            }
            for t in disk_tags
        ],
    )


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
