"""user_tag table operations.

Case-insensitive uniqueness is enforced at the DB level (COLLATE NOCASE).
`upsert(name)` returns the existing row if one matches case-insensitively;
otherwise inserts. The stored case is whatever was inserted first.
"""
from __future__ import annotations

from sqlalchemy import select, func
from sqlalchemy.orm import Session

from src.db.schema import UserTag


def upsert(session: Session, name: str) -> UserTag:
    name = (name or "").strip()
    if not name:
        raise ValueError("user tag name cannot be empty")
    existing = session.execute(
        select(UserTag).where(func.lower(UserTag.name) == name.lower())
    ).scalar_one_or_none()
    if existing is not None:
        return existing
    row = UserTag(name=name)
    session.add(row)
    session.flush()
    return row


def get_by_name(session: Session, name: str) -> UserTag | None:
    return session.execute(
        select(UserTag).where(func.lower(UserTag.name) == (name or "").strip().lower())
    ).scalar_one_or_none()


def list_all(session: Session) -> list[UserTag]:
    return list(session.execute(select(UserTag).order_by(UserTag.name)).scalars())


def all_names(session: Session) -> list[str]:
    return [r[0] for r in session.execute(select(UserTag.name).order_by(UserTag.name))]


def get_by_names(session: Session, names) -> dict[str, str]:
    """Bulk case-insensitive lookup.

    Returns `{lower_name: canonical_name}` for every `user_tag` row whose
    name matches (case-insensitive) any string in `names`. Used by the
    harmonization service to auto-match raw tags whose name exactly equals
    a user tag, without needing an explicit `autotag_mapping` row.
    """
    if not names:
        return {}
    lowered = {n.lower() for n in names if n}
    if not lowered:
        return {}
    rows = session.execute(
        select(UserTag.name).where(func.lower(UserTag.name).in_(lowered))
    ).scalars()
    return {name.lower(): name for name in rows}


def count(session: Session) -> int:
    return session.execute(select(func.count()).select_from(UserTag)).scalar_one()


def rename(session: Session, old: str, new: str) -> bool:
    """Rename. Returns False if `new` collides with another user_tag
    (case-insensitive) — caller is responsible for the merge UX."""
    new = (new or "").strip()
    if not new:
        raise ValueError("new name cannot be empty")
    row = get_by_name(session, old)
    if row is None:
        return False
    if row.name == new:
        return True
    collision = get_by_name(session, new)
    if collision is not None and collision.id != row.id:
        return False
    row.name = new
    session.flush()
    return True


def delete(session: Session, name: str) -> bool:
    row = get_by_name(session, name)
    if row is None:
        return False
    session.delete(row)
    session.flush()
    return True


def merge_into(session: Session, source_name: str, target_name: str) -> bool:
    """Merge the user_tag `source_name` into `target_name`.

    All `autotag_mapping` rows pointing at `source` get re-pointed to
    `target`. All `image_tag` rows referencing `source.user_tag_id` get
    re-pointed too. Any autotag mapping that collides on `(raw_tag, NULL)`
    with an existing target-scoped mapping is dropped (target wins). The
    `source` row is then deleted.

    Returns True on a successful merge; False if `source` doesn't exist.
    """
    from src.db.schema import AutotagMapping, ImageTag
    from sqlalchemy import select, delete as sql_delete, update

    source = get_by_name(session, source_name)
    if source is None:
        return False
    target = get_by_name(session, target_name)
    if target is None:
        # No collision — caller should use `rename` instead. Defensive
        # fallback: rename source to target_name.
        source.name = target_name
        session.flush()
        return True
    if target.id == source.id:
        # Same row (case-only rename).
        source.name = target_name
        session.flush()
        return True

    # Find raw_tag values where the target already has a NULL-scoped row.
    target_raws = set(session.execute(
        select(AutotagMapping.raw_tag)
        .where(AutotagMapping.user_tag_id == target.id)
        .where(AutotagMapping.source_model_id.is_(None))
    ).scalars())

    # Drop colliding source-mapped rows (target wins).
    if target_raws:
        session.execute(
            sql_delete(AutotagMapping)
            .where(AutotagMapping.user_tag_id == source.id)
            .where(AutotagMapping.source_model_id.is_(None))
            .where(AutotagMapping.raw_tag.in_(target_raws))
        )

    # Re-point remaining mappings (NULL- and model-scoped both move).
    session.execute(
        update(AutotagMapping)
        .where(AutotagMapping.user_tag_id == source.id)
        .values(user_tag_id=target.id)
    )

    # Re-point image_tag rows referencing source.
    session.execute(
        update(ImageTag)
        .where(ImageTag.user_tag_id == source.id)
        .values(user_tag_id=target.id)
    )

    session.delete(source)
    session.flush()
    return True
