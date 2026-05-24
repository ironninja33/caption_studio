"""autotag_mapping table operations.

v1 policy: all mappings written via `upsert` use `source_model_id=None`
(global / model-agnostic). `lookup_all` returns one mapping per raw_tag,
preferring model-scoped rows over NULL-scoped fallbacks (forward-compat for
when per-model rules ship).
"""
from __future__ import annotations

from sqlalchemy import select, func, or_, and_, delete as sql_delete
from sqlalchemy.orm import Session

from src.db.schema import AutotagMapping, UserTag


def upsert(
    session: Session,
    *,
    raw_tag: str,
    user_tag: UserTag,
    source_model_id: int | None = None,
) -> AutotagMapping:
    raw_tag = (raw_tag or "").strip()
    if not raw_tag:
        raise ValueError("raw_tag cannot be empty")

    if source_model_id is None:
        existing = session.execute(
            select(AutotagMapping).where(
                and_(
                    func.lower(AutotagMapping.raw_tag) == raw_tag.lower(),
                    AutotagMapping.source_model_id.is_(None),
                )
            )
        ).scalar_one_or_none()
    else:
        existing = session.execute(
            select(AutotagMapping).where(
                and_(
                    func.lower(AutotagMapping.raw_tag) == raw_tag.lower(),
                    AutotagMapping.source_model_id == source_model_id,
                )
            )
        ).scalar_one_or_none()

    if existing is not None:
        existing.user_tag_id = user_tag.id
        session.flush()
        return existing

    row = AutotagMapping(
        raw_tag=raw_tag,
        user_tag_id=user_tag.id,
        source_model_id=source_model_id,
    )
    session.add(row)
    session.flush()
    return row


def lookup_all(
    session: Session, raw_tags: list[str], model_id: int | None = None
) -> dict[str, str]:
    """Return dict[raw_tag -> user_tag.name].

    Order of preference per raw_tag:
        1. mapping with this specific model_id
        2. mapping with NULL model_id (global fallback)
    """
    if not raw_tags:
        return {}
    lowered = [r.lower() for r in raw_tags]

    if model_id is None:
        # Only the NULL-scoped path is reachable when caller has no model.
        rows = session.execute(
            select(AutotagMapping.raw_tag, UserTag.name)
            .join(UserTag, AutotagMapping.user_tag_id == UserTag.id)
            .where(
                and_(
                    func.lower(AutotagMapping.raw_tag).in_(lowered),
                    AutotagMapping.source_model_id.is_(None),
                )
            )
        ).all()
    else:
        rows = session.execute(
            select(AutotagMapping.raw_tag, UserTag.name,
                   AutotagMapping.source_model_id)
            .join(UserTag, AutotagMapping.user_tag_id == UserTag.id)
            .where(
                and_(
                    func.lower(AutotagMapping.raw_tag).in_(lowered),
                    or_(
                        AutotagMapping.source_model_id == model_id,
                        AutotagMapping.source_model_id.is_(None),
                    ),
                )
            )
            # Sort: model-scoped rows first (NULL last) so the dict
            # comprehension below keeps the *latest* assignment which we
            # want to be the model-scoped one.
            .order_by(AutotagMapping.source_model_id.is_(None).asc())
        ).all()

    out: dict[str, str] = {}
    for row in rows:
        raw = row[0]
        name = row[1]
        # First-seen wins for each raw_tag (after the ORDER BY above, that's
        # the model-scoped row when one exists).
        if raw.lower() not in {k.lower() for k in out}:
            out[raw] = name
    return out


def list_all(session: Session) -> list[tuple[AutotagMapping, UserTag]]:
    rows = session.execute(
        select(AutotagMapping, UserTag)
        .join(UserTag, AutotagMapping.user_tag_id == UserTag.id)
        .order_by(UserTag.name, AutotagMapping.raw_tag)
    ).all()
    return [(m, u) for m, u in rows]


def delete_by_id(session: Session, mapping_id: int) -> bool:
    row = session.get(AutotagMapping, mapping_id)
    if row is None:
        return False
    session.delete(row)
    session.flush()
    return True


def delete_for_raw(session: Session, raw_tag: str,
                   source_model_id: int | None = None) -> int:
    """Delete mapping(s) matching (raw_tag, source_model_id). Returns count."""
    stmt = sql_delete(AutotagMapping).where(
        func.lower(AutotagMapping.raw_tag) == raw_tag.lower()
    )
    if source_model_id is None:
        stmt = stmt.where(AutotagMapping.source_model_id.is_(None))
    else:
        stmt = stmt.where(AutotagMapping.source_model_id == source_model_id)
    result = session.execute(stmt)
    session.flush()
    return result.rowcount or 0
