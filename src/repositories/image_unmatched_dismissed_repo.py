"""image_unmatched_dismissed table operations.

Per-image markers recording that the user has already decided not to
keep a given raw tag on a given image. The harmonization service
consults this list (via `list_lower_for_image`) when re-running the
tagger so dismissed raws don't reappear on the next pass.
"""
from __future__ import annotations

from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.db.schema import ImageUnmatchedDismissed


def add(session: Session, image_id: int, raw_tag: str) -> ImageUnmatchedDismissed:
    """Insert a dismissal. Idempotent under the (image_id, raw_tag)
    unique constraint — returns the existing row on duplicate."""
    name = (raw_tag or "").strip()
    if not name:
        raise ValueError("raw_tag must be non-empty")
    existing = get(session, image_id, name)
    if existing is not None:
        return existing
    row = ImageUnmatchedDismissed(image_id=image_id, raw_tag=name)
    session.add(row)
    try:
        session.flush()
    except IntegrityError:
        session.rollback()
        return get(session, image_id, name)
    return row


def remove(session: Session, image_id: int, raw_tag: str) -> bool:
    """Return True if a row was deleted."""
    row = get(session, image_id, raw_tag)
    if row is None:
        return False
    session.delete(row)
    session.flush()
    return True


def get(
    session: Session, image_id: int, raw_tag: str,
) -> ImageUnmatchedDismissed | None:
    return session.execute(
        select(ImageUnmatchedDismissed).where(
            ImageUnmatchedDismissed.image_id == image_id,
            func.lower(ImageUnmatchedDismissed.raw_tag) == raw_tag.lower(),
        )
    ).scalar_one_or_none()


def list_lower_for_image(session: Session, image_id: int) -> set[str]:
    """Lowercased raw_tag set for cheap membership checks."""
    return {
        name.lower()
        for name in session.execute(
            select(ImageUnmatchedDismissed.raw_tag).where(
                ImageUnmatchedDismissed.image_id == image_id,
            )
        ).scalars()
    }


def clear_for_image(session: Session, image_id: int) -> int:
    """Delete all dismissals for an image. Returns rows deleted."""
    result = session.execute(
        delete(ImageUnmatchedDismissed).where(
            ImageUnmatchedDismissed.image_id == image_id,
        )
    )
    session.flush()
    return result.rowcount or 0
