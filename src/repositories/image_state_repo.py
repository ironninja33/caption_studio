"""image_processing_state operations."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.db.schema import ImageProcessingState


def get(session: Session, image_id: int) -> ImageProcessingState:
    row = session.execute(
        select(ImageProcessingState).where(ImageProcessingState.image_id == image_id)
    ).scalar_one_or_none()
    if row is None:
        row = ImageProcessingState(image_id=image_id)
        session.add(row)
        session.flush()
    return row


def mark_tagged(session: Session, image_id: int, *,
                origin: str, model_id: int | None = None):
    """origin in ('user', 'autotag')."""
    now = datetime.now(timezone.utc)
    row = get(session, image_id)
    row.tagged_at = now
    if origin == "user":
        row.user_tagged_at = now
    elif origin == "autotag":
        row.autotagged_at = now
        if model_id is not None:
            row.last_autotag_model = model_id
    session.flush()


def mark_untagged(session: Session, image_id: int):
    """Clear tag-related state (after reconciliation deletes all tags)."""
    row = get(session, image_id)
    row.tagged_at = None
    row.user_tagged_at = None
    row.autotagged_at = None
    row.last_autotag_model = None
    session.flush()


def mark_captioned(session: Session, image_id: int, *,
                   origin: str, model_id: int | None = None):
    """origin in ('user','auto')."""
    now = datetime.now(timezone.utc)
    row = get(session, image_id)
    row.captioned_at = now
    if origin == "auto":
        row.autocaptioned_at = now
        if model_id is not None:
            row.last_caption_model = model_id
    session.flush()


def mark_uncaptioned(session: Session, image_id: int):
    row = get(session, image_id)
    row.captioned_at = None
    row.autocaptioned_at = None
    row.last_caption_model = None
    session.flush()


def is_tagged(session: Session, image_id: int) -> bool:
    row = session.execute(
        select(ImageProcessingState.tagged_at)
        .where(ImageProcessingState.image_id == image_id)
    ).scalar_one_or_none()
    return row is not None


def is_captioned(session: Session, image_id: int) -> bool:
    row = session.execute(
        select(ImageProcessingState.captioned_at)
        .where(ImageProcessingState.image_id == image_id)
    ).scalar_one_or_none()
    return row is not None


# ----------------------------------------------------------------------
# Review tracking. An image becomes eligible to be marked reviewed only
# after an auto event (autotag or autocaption); a fresh auto event after
# the last review makes the review "stale" so the badge disappears.
# ----------------------------------------------------------------------


def mark_reviewed(session: Session, image_id: int) -> None:
    """Bump reviewed_at to now. Caller is expected to have already
    confirmed eligibility (see `eligible_for_review`)."""
    row = get(session, image_id)
    row.reviewed_at = datetime.now(timezone.utc)
    session.flush()


def clear_reviewed(session: Session, image_id: int) -> None:
    """Reset review state for a single image — the user can re-review."""
    row = get(session, image_id)
    row.reviewed_at = None
    session.flush()


def clear_reviewed_bulk(session: Session, image_ids: list[int]) -> int:
    """Reset review state for many images (e.g. "Reset all reviews in
    dataset"). Returns rows affected. Skips rows that don't exist."""
    if not image_ids:
        return 0
    n = 0
    for iid in image_ids:
        row = session.execute(
            select(ImageProcessingState).where(
                ImageProcessingState.image_id == iid,
            )
        ).scalar_one_or_none()
        if row is None or row.reviewed_at is None:
            continue
        row.reviewed_at = None
        n += 1
    session.flush()
    return n


def _as_naive_utc(dt):
    """SQLite roundtrips DateTime(timezone=True) as naive Python datetimes
    even though we set tz-aware values. Comparison would raise. Strip tz
    to a uniform naive-UTC representation before comparing."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt
    return dt.astimezone(timezone.utc).replace(tzinfo=None)


def _latest_auto(*, autotagged_at, autocaptioned_at):
    """Most recent of the two auto events; None if neither has fired."""
    a = _as_naive_utc(autotagged_at)
    c = _as_naive_utc(autocaptioned_at)
    candidates = [t for t in (a, c) if t is not None]
    if not candidates:
        return None
    return max(candidates)


def eligible_for_review_row(row: ImageProcessingState | None) -> bool:
    if row is None:
        return False
    return row.autotagged_at is not None or row.autocaptioned_at is not None


def is_reviewed_current_row(row: ImageProcessingState | None) -> bool:
    """True iff there's a review timestamp AND it is newer than the most
    recent auto event. False when no auto event has happened yet (the
    image is not yet eligible — nothing to review)."""
    if row is None or row.reviewed_at is None:
        return False
    latest = _latest_auto(
        autotagged_at=row.autotagged_at,
        autocaptioned_at=row.autocaptioned_at,
    )
    if latest is None:
        return False  # never autotagged/autocaptioned → not eligible
    return _as_naive_utc(row.reviewed_at) > latest


def eligible_for_review(session: Session, image_id: int) -> bool:
    row = session.execute(
        select(ImageProcessingState).where(
            ImageProcessingState.image_id == image_id,
        )
    ).scalar_one_or_none()
    return eligible_for_review_row(row)


def is_reviewed_current(session: Session, image_id: int) -> bool:
    row = session.execute(
        select(ImageProcessingState).where(
            ImageProcessingState.image_id == image_id,
        )
    ).scalar_one_or_none()
    return is_reviewed_current_row(row)


def bulk_review_status(
    session: Session, image_ids: list[int],
) -> dict[int, bool]:
    """Per-image "is the current review still valid" map. Used by the
    thumbnail pane to paint review badges on load. Images not in the
    state table (no auto event ever) get False."""
    if not image_ids:
        return {}
    rows = list(session.execute(
        select(
            ImageProcessingState.image_id,
            ImageProcessingState.autotagged_at,
            ImageProcessingState.autocaptioned_at,
            ImageProcessingState.reviewed_at,
        ).where(ImageProcessingState.image_id.in_(image_ids))
    ).all())
    out: dict[int, bool] = {iid: False for iid in image_ids}
    for r in rows:
        latest = _latest_auto(
            autotagged_at=r.autotagged_at,
            autocaptioned_at=r.autocaptioned_at,
        )
        if r.reviewed_at is None or latest is None:
            continue
        if _as_naive_utc(r.reviewed_at) > latest:
            out[r.image_id] = True
    return out
