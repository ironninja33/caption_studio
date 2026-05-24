"""image_caption_current + image_caption_revision."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import delete as sql_delete, select
from sqlalchemy.orm import Session

from src.db.schema import ImageCaptionCurrent, ImageCaptionRevision


REVISION_CAP = 5


def upsert(
    session: Session,
    image_id: int,
    text: str,
    *,
    origin: str,
    source_model_id: int | None = None,
) -> ImageCaptionCurrent:
    row = session.execute(
        select(ImageCaptionCurrent).where(ImageCaptionCurrent.image_id == image_id)
    ).scalar_one_or_none()
    now = datetime.now(timezone.utc)
    if row is None:
        row = ImageCaptionCurrent(
            image_id=image_id,
            text=text,
            origin=origin,
            source_model_id=source_model_id,
            updated_at=now,
        )
        session.add(row)
        session.flush()
        return row

    # Snapshot prior before overwriting.
    _push_revision(session, image_id, row.text, row.origin, row.source_model_id)

    row.text = text
    row.origin = origin
    row.source_model_id = source_model_id
    row.updated_at = now
    session.flush()
    return row


def delete(session: Session, image_id: int) -> bool:
    row = session.execute(
        select(ImageCaptionCurrent).where(ImageCaptionCurrent.image_id == image_id)
    ).scalar_one_or_none()
    if row is None:
        return False
    _push_revision(session, image_id, row.text, row.origin, row.source_model_id)
    session.delete(row)
    session.flush()
    return True


def get(session: Session, image_id: int) -> ImageCaptionCurrent | None:
    return session.execute(
        select(ImageCaptionCurrent).where(ImageCaptionCurrent.image_id == image_id)
    ).scalar_one_or_none()


def _push_revision(
    session: Session, image_id: int, text: str,
    origin: str, source_model_id: int | None,
) -> None:
    row = ImageCaptionRevision(
        image_id=image_id,
        text=text,
        origin=origin,
        source_model_id=source_model_id,
        created_at=datetime.now(timezone.utc),
    )
    session.add(row)
    session.flush()

    keep = session.execute(
        select(ImageCaptionRevision.id)
        .where(ImageCaptionRevision.image_id == image_id)
        .order_by(ImageCaptionRevision.id.desc())
        .limit(REVISION_CAP)
    ).scalars().all()
    if keep:
        session.execute(
            sql_delete(ImageCaptionRevision)
            .where(ImageCaptionRevision.image_id == image_id)
            .where(ImageCaptionRevision.id.notin_(keep))
        )
        session.flush()


def revisions(session: Session, image_id: int) -> list[ImageCaptionRevision]:
    return list(session.execute(
        select(ImageCaptionRevision)
        .where(ImageCaptionRevision.image_id == image_id)
        .order_by(ImageCaptionRevision.id.desc())
    ).scalars())


def pop_latest_revision(session: Session, image_id: int) -> ImageCaptionRevision | None:
    row = session.execute(
        select(ImageCaptionRevision)
        .where(ImageCaptionRevision.image_id == image_id)
        .order_by(ImageCaptionRevision.id.desc())
        .limit(1)
    ).scalar_one_or_none()
    if row is None:
        return None
    captured = ImageCaptionRevision(
        image_id=row.image_id,
        text=row.text,
        origin=row.origin,
        source_model_id=row.source_model_id,
        created_at=row.created_at,
    )
    session.delete(row)
    session.flush()
    return captured


def revert(session: Session, image_id: int) -> str | None:
    """Pop the most recent revision and make it the current caption.

    Walks BACK through history — does not snapshot the current value, so
    each revert moves one step into the past. Once you've reverted past a
    state, it's gone (capped at 5-deep history per image, §4.3).

    Returns the new current caption text, or None if there's no revision.
    """
    prior = pop_latest_revision(session, image_id)
    if prior is None:
        return None
    row = session.execute(
        select(ImageCaptionCurrent).where(ImageCaptionCurrent.image_id == image_id)
    ).scalar_one_or_none()
    now = datetime.now(timezone.utc)
    if row is None:
        row = ImageCaptionCurrent(
            image_id=image_id,
            text=prior.text,
            origin=prior.origin,
            source_model_id=prior.source_model_id,
            updated_at=now,
        )
        session.add(row)
    else:
        row.text = prior.text
        row.origin = prior.origin
        row.source_model_id = prior.source_model_id
        row.updated_at = now
    session.flush()
    return prior.text
