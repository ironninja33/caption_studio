"""image_tag, image_unmatched_autotag, image_tag_revision."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import delete as sql_delete, func, select
from sqlalchemy.orm import Session

from src.db.schema import (
    ImageTag, ImageUnmatchedAutotag, ImageTagRevision,
)


REVISION_CAP = 5


def list_for_image(session: Session, image_id: int) -> list[ImageTag]:
    return list(session.execute(
        select(ImageTag).where(ImageTag.image_id == image_id)
        .order_by(ImageTag.position)
    ).scalars())


def replace_all(
    session: Session, image_id: int, tags: list[dict],
) -> None:
    """Replace the full tag set for `image_id`.

    Each tag dict must have: tag_text, origin. Optional: source_model_id,
    user_tag_id, raw_tag.

    Snapshots prior state into image_tag_revision before mutating.
    """
    prior = list_for_image(session, image_id)
    if prior:
        snapshot = [
            {
                "tag_text": t.tag_text,
                "origin": t.origin,
                "source_model_id": t.source_model_id,
                "user_tag_id": t.user_tag_id,
                "raw_tag": t.raw_tag,
                "confidence": t.confidence,
            }
            for t in prior
        ]
        _push_revision(session, image_id, snapshot)

    session.execute(sql_delete(ImageTag).where(ImageTag.image_id == image_id))
    now = datetime.now(timezone.utc)
    for pos, t in enumerate(tags):
        session.add(ImageTag(
            image_id=image_id,
            tag_text=t["tag_text"],
            position=pos,
            origin=t["origin"],
            source_model_id=t.get("source_model_id"),
            user_tag_id=t.get("user_tag_id"),
            raw_tag=t.get("raw_tag"),
            confidence=t.get("confidence"),
            updated_at=now,
        ))
    session.flush()


def _push_revision(session: Session, image_id: int, snapshot: list[dict]) -> None:
    """Append a revision; trim to REVISION_CAP rows for this image."""
    row = ImageTagRevision(
        image_id=image_id,
        snapshot_json=json.dumps(snapshot),
        created_at=datetime.now(timezone.utc),
    )
    session.add(row)
    session.flush()

    # Drop anything beyond REVISION_CAP most-recent rows for this image.
    keep = session.execute(
        select(ImageTagRevision.id)
        .where(ImageTagRevision.image_id == image_id)
        .order_by(ImageTagRevision.id.desc())
        .limit(REVISION_CAP)
    ).scalars().all()
    if keep:
        session.execute(
            sql_delete(ImageTagRevision)
            .where(ImageTagRevision.image_id == image_id)
            .where(ImageTagRevision.id.notin_(keep))
        )
        session.flush()


def latest_revision(session: Session, image_id: int) -> ImageTagRevision | None:
    return session.execute(
        select(ImageTagRevision)
        .where(ImageTagRevision.image_id == image_id)
        .order_by(ImageTagRevision.id.desc())
        .limit(1)
    ).scalar_one_or_none()


def pop_latest_revision(session: Session, image_id: int) -> list[dict] | None:
    """Remove and return the latest snapshot for `image_id`."""
    row = latest_revision(session, image_id)
    if row is None:
        return None
    snapshot = json.loads(row.snapshot_json)
    session.delete(row)
    session.flush()
    return snapshot


def revisions(session: Session, image_id: int) -> list[ImageTagRevision]:
    return list(session.execute(
        select(ImageTagRevision)
        .where(ImageTagRevision.image_id == image_id)
        .order_by(ImageTagRevision.id.desc())
    ).scalars())


def revert(session: Session, image_id: int) -> list[dict] | None:
    """Pop the most recent tag revision and make it the current tag set.

    Walks BACK through history — does not snapshot the current value, so
    each revert moves one step into the past. Once you've reverted past a
    state, it's gone (capped at 5-deep history per image, §4.3).

    Returns the snapshot as a list of dicts, or None if nothing to revert.
    """
    snap = pop_latest_revision(session, image_id)
    if snap is None:
        return None
    # Directly write the snapshot WITHOUT calling replace_all (which would
    # create a new revision row).
    session.execute(sql_delete(ImageTag).where(ImageTag.image_id == image_id))
    now = datetime.now(timezone.utc)
    for pos, t in enumerate(snap):
        session.add(ImageTag(
            image_id=image_id,
            tag_text=t["tag_text"],
            position=pos,
            origin=t["origin"],
            source_model_id=t.get("source_model_id"),
            user_tag_id=t.get("user_tag_id"),
            raw_tag=t.get("raw_tag"),
            confidence=t.get("confidence"),
            updated_at=now,
        ))
    session.flush()
    return snap


# ----- Unmatched autotags ------------------------------------------------

def add_unmatched(
    session: Session, image_id: int, raw_tag: str,
    *, source_model_id: int | None = None, confidence: float | None = None,
) -> ImageUnmatchedAutotag:
    existing = session.execute(
        select(ImageUnmatchedAutotag).where(
            ImageUnmatchedAutotag.image_id == image_id,
            ImageUnmatchedAutotag.raw_tag == raw_tag,
            ImageUnmatchedAutotag.source_model_id.is_(source_model_id) if source_model_id is None
                else ImageUnmatchedAutotag.source_model_id == source_model_id,
        )
    ).scalar_one_or_none()
    if existing is not None:
        if confidence is not None:
            existing.confidence = confidence
        session.flush()
        return existing
    row = ImageUnmatchedAutotag(
        image_id=image_id,
        raw_tag=raw_tag,
        source_model_id=source_model_id,
        confidence=confidence,
    )
    session.add(row)
    session.flush()
    return row


def list_unmatched(session: Session, image_id: int) -> list[ImageUnmatchedAutotag]:
    return list(session.execute(
        select(ImageUnmatchedAutotag)
        .where(ImageUnmatchedAutotag.image_id == image_id)
        .order_by(ImageUnmatchedAutotag.raw_tag)
    ).scalars())


def remove_unmatched(
    session: Session, image_id: int, raw_tag: str,
) -> int:
    """Remove all unmatched rows for (image_id, raw_tag) across all source
    models. Matches `raw_tag` case-insensitively so a user-typed `cat`
    deletes a stored `Cat` row from the tagger."""
    from sqlalchemy import func
    result = session.execute(
        sql_delete(ImageUnmatchedAutotag).where(
            ImageUnmatchedAutotag.image_id == image_id,
            func.lower(ImageUnmatchedAutotag.raw_tag) == raw_tag.lower(),
        )
    )
    session.flush()
    return result.rowcount or 0


def clear_unmatched_for_image(session: Session, image_id: int) -> int:
    result = session.execute(
        sql_delete(ImageUnmatchedAutotag).where(
            ImageUnmatchedAutotag.image_id == image_id
        )
    )
    session.flush()
    return result.rowcount or 0


def find_images_with_unmatched(
    session: Session, raw_tag: str,
) -> list[int]:
    """Return image_ids that currently carry `raw_tag` as unmatched."""
    return list(session.execute(
        select(ImageUnmatchedAutotag.image_id)
        .where(ImageUnmatchedAutotag.raw_tag == raw_tag)
    ).scalars())


@dataclass
class UnmatchedAggregateRow:
    """One row in the unmatched-tag dashboard. `source_model_id` is None
    when rows for this raw came from a mix of models — UI surfaces that
    as an em-dash."""
    raw_tag: str          # canonical case (first-seen)
    count: int
    sum_confidence: float | None
    max_confidence: float | None
    source_model_id: int | None


def aggregate_unmatched_for_records(
    session: Session, record_ids: list[int],
) -> list[UnmatchedAggregateRow]:
    """`GROUP BY LOWER(raw_tag)` over `image_unmatched_autotag` rows
    whose image_id is in `record_ids`. Sorted DESC by count, then DESC
    by max_confidence so the dashboard surfaces the heaviest noise
    first."""
    if not record_ids:
        return []
    lower_tag = func.lower(ImageUnmatchedAutotag.raw_tag)
    stmt = (
        select(
            lower_tag.label("lower_tag"),
            func.min(ImageUnmatchedAutotag.raw_tag).label("display_tag"),
            func.count().label("cnt"),
            func.sum(ImageUnmatchedAutotag.confidence).label("sum_conf"),
            func.max(ImageUnmatchedAutotag.confidence).label("max_conf"),
            func.min(ImageUnmatchedAutotag.source_model_id).label("min_mid"),
            func.max(ImageUnmatchedAutotag.source_model_id).label("max_mid"),
        )
        .where(ImageUnmatchedAutotag.image_id.in_(record_ids))
        .group_by(lower_tag)
        .order_by(func.count().desc(), func.max(ImageUnmatchedAutotag.confidence).desc().nullslast())
    )
    rows: list[UnmatchedAggregateRow] = []
    for r in session.execute(stmt).all():
        min_mid = r.min_mid
        max_mid = r.max_mid
        # If min == max (including both NULL), it's a single distinct
        # source model (or NULL); otherwise mixed.
        if min_mid == max_mid:
            mid = min_mid
        else:
            mid = None
        rows.append(UnmatchedAggregateRow(
            raw_tag=r.display_tag,
            count=int(r.cnt),
            sum_confidence=(float(r.sum_conf) if r.sum_conf is not None else None),
            max_confidence=(float(r.max_conf) if r.max_conf is not None else None),
            source_model_id=mid,
        ))
    return rows


def remove_unmatched_for_raw_across(
    session: Session, record_ids: list[int], raw_tag: str,
) -> int:
    """Delete every `image_unmatched_autotag` row whose `image_id` is in
    `record_ids` and `LOWER(raw_tag)` matches `LOWER(raw_tag)`. Returns
    the number of rows deleted. No-op (returns 0) for empty inputs."""
    if not record_ids or not raw_tag:
        return 0
    result = session.execute(
        sql_delete(ImageUnmatchedAutotag).where(
            ImageUnmatchedAutotag.image_id.in_(record_ids),
            func.lower(ImageUnmatchedAutotag.raw_tag) == raw_tag.lower(),
        )
    )
    session.flush()
    return result.rowcount or 0
