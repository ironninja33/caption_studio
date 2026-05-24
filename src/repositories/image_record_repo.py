"""image_record table operations."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.db.schema import ImageRecord


def upsert(
    session: Session,
    *,
    image_hash: str,
    path: Path | str,
    width: int | None = None,
    height: int | None = None,
) -> ImageRecord:
    now = datetime.now(timezone.utc)
    row = session.execute(
        select(ImageRecord).where(ImageRecord.image_hash == image_hash)
    ).scalar_one_or_none()
    if row is None:
        row = ImageRecord(
            image_hash=image_hash,
            last_path=str(path),
            first_seen_at=now,
            last_seen_at=now,
            width=width,
            height=height,
        )
        session.add(row)
        session.flush()
        return row
    row.last_path = str(path)
    row.last_seen_at = now
    if width is not None:
        row.width = width
    if height is not None:
        row.height = height
    session.flush()
    return row


def get_by_hash(session: Session, image_hash: str) -> ImageRecord | None:
    return session.execute(
        select(ImageRecord).where(ImageRecord.image_hash == image_hash)
    ).scalar_one_or_none()


def update_path(
    session: Session, image_hash: str, new_path: Path | str,
) -> bool:
    """Update the `last_path` of an existing record (e.g. after a file move
    on disk). The hash does not change, so this is an in-place update — no
    re-key needed. Returns True if a row was updated, False if no record
    with that hash exists."""
    row = get_by_hash(session, image_hash)
    if row is None:
        return False
    row.last_path = str(new_path)
    row.last_seen_at = datetime.now(timezone.utc)
    session.flush()
    return True


def update_path_by_id(
    session: Session, record_id: int, new_path: Path | str,
) -> bool:
    """Same as `update_path` but keyed by primary key — preferred from
    code paths that already hold a `CaptionItem.record_id` (avoids
    re-hashing the file just to look up the row)."""
    row = session.get(ImageRecord, record_id)
    if row is None:
        return False
    row.last_path = str(new_path)
    row.last_seen_at = datetime.now(timezone.utc)
    session.flush()
    return True
