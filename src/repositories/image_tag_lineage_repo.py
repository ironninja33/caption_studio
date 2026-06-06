"""image_tag_lineage — append-only audit log of state transitions.

Used later for dataset metrics, autotagger evaluation, and the
"should-be-whitelisted / should-be-blocked" suggestion panels in the
harmonization settings tab.

Two SELECT-side helpers (`whitelist_suggestions`, `block_suggestions`)
expose the suggestion stats from the plan §7.8.1.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from src.db.schema import ImageTagLineage, UserTag


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def record(
    session: Session,
    image_id: int,
    tag_text: str,
    *,
    from_state: str | None,
    to_state: str | None,
    raw_tag: str | None = None,
    source_model_id: int | None = None,
    confidence: float | None = None,
) -> ImageTagLineage:
    """Insert one lineage row. `from_state=None` ⇒ creation;
    `to_state=None` ⇒ deletion."""
    row = ImageTagLineage(
        image_id=image_id,
        tag_text=tag_text,
        from_state=from_state,
        to_state=to_state,
        raw_tag=raw_tag,
        source_model_id=source_model_id,
        confidence=confidence,
        created_at=_utcnow(),
    )
    session.add(row)
    session.flush()
    return row


def list_for_image(
    session: Session, image_id: int,
) -> list[ImageTagLineage]:
    return list(session.execute(
        select(ImageTagLineage)
        .where(ImageTagLineage.image_id == image_id)
        .order_by(ImageTagLineage.created_at)
    ).scalars())


@dataclass
class WhitelistSuggestion:
    raw_key: str
    accepts: int
    promotes: int
    images_touched: int


def whitelist_suggestions(
    session: Session, *, min_accepts: int = 3, limit: int = 50,
) -> list[WhitelistSuggestion]:
    """Plan §7.8.1 (a): raws not currently on the whitelist that have been
    individually-accepted at least `min_accepts` times. Sorted DESC by
    accepts then by images_touched.

    A raw is "on the whitelist" iff its lowercased name equals a
    `user_tag.name`. We filter those out via a NOT EXISTS subquery.
    """
    user_tag_lower = select(func.lower(UserTag.name)).scalar_subquery()

    raw_lower = func.lower(ImageTagLineage.raw_tag)
    accepts = func.sum(
        case((ImageTagLineage.to_state == "individually_accepted", 1), else_=0)
    ).label("accepts")
    promotes = func.sum(
        case(
            (ImageTagLineage.to_state.in_(
                ("whitelist", "individually_accepted")), 1),
            else_=0,
        )
    ).label("promotes")
    images = func.count(func.distinct(ImageTagLineage.image_id)).label("images")

    stmt = (
        select(
            raw_lower.label("raw_key"),
            accepts, promotes, images,
        )
        .where(ImageTagLineage.raw_tag.is_not(None))
        .where(raw_lower.notin_(user_tag_lower))
        .group_by(raw_lower)
        .having(accepts >= min_accepts)
        .order_by(accepts.desc(), images.desc())
        .limit(limit)
    )
    out: list[WhitelistSuggestion] = []
    for row in session.execute(stmt).all():
        out.append(WhitelistSuggestion(
            raw_key=row.raw_key,
            accepts=int(row.accepts or 0),
            promotes=int(row.promotes or 0),
            images_touched=int(row.images or 0),
        ))
    return out


@dataclass
class BlockSuggestion:
    tag_text: str
    blocks: int
    images_touched: int
    block_rate: float | None


def block_suggestions(
    session: Session, *, min_blocks: int = 3, limit: int = 50,
) -> list[BlockSuggestion]:
    """Plan §7.8.1 (b): whitelist names that have been demoted to
    `individually_blocked` at least `min_blocks` times. Sorted DESC by
    blocks then by images_touched.
    """
    blocks = func.sum(
        case((ImageTagLineage.to_state == "individually_blocked", 1), else_=0)
    ).label("blocks")
    whitelist_seen = func.sum(
        case(
            (ImageTagLineage.from_state == "whitelist", 1),
            (ImageTagLineage.to_state == "whitelist", 1),
            else_=0,
        )
    ).label("whitelist_seen")
    images = func.count(func.distinct(ImageTagLineage.image_id)).label("images")

    user_tag_lower = select(func.lower(UserTag.name)).scalar_subquery()
    tag_lower = func.lower(ImageTagLineage.tag_text)

    stmt = (
        select(
            ImageTagLineage.tag_text.label("tag_text"),
            blocks, whitelist_seen, images,
        )
        .where(tag_lower.in_(user_tag_lower))
        .group_by(tag_lower, ImageTagLineage.tag_text)
        .having(blocks >= min_blocks)
        .order_by(blocks.desc(), images.desc())
        .limit(limit)
    )
    out: list[BlockSuggestion] = []
    for row in session.execute(stmt).all():
        b = int(row.blocks or 0)
        w = int(row.whitelist_seen or 0)
        rate = (b / w) if w else None
        out.append(BlockSuggestion(
            tag_text=row.tag_text,
            blocks=b,
            images_touched=int(row.images or 0),
            block_rate=rate,
        ))
    return out
