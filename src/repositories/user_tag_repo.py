"""user_tag table operations.

Case-insensitive uniqueness is enforced at the DB level (COLLATE NOCASE).
`upsert(name)` returns the existing row if one matches case-insensitively;
otherwise inserts. The stored case is whatever was inserted first.
"""
from __future__ import annotations

from sqlalchemy import select, func
from sqlalchemy.orm import Session

from src.db.schema import UserTag


TIER_WHITELIST = "whitelist"
TIER_INDIV_ACCEPTED = "individually_accepted"


class TierError(ValueError):
    """Raised when a merge would demote a whitelist user_tag into an
    individually-accepted one — i.e. `merge_into(whitelist_source,
    ia_target)`. Demote via rename is forbidden because it's too easy
    to do by accident; the user has explicit demote actions if they
    want that. The matching promote direction (IA → whitelist) is
    allowed and state-bumps re-pointed image_tag rows."""


def upsert(session: Session, name: str, *, tier: str = TIER_WHITELIST) -> UserTag:
    """Upsert a user_tag by name (case-insensitive). The `tier` kwarg
    only takes effect for NEW rows — existing rows preserve their
    stored tier so accidental upserts can't silently change whitelist
    rows into IA (or vice versa). Use `promote_to_whitelist` or a
    direct service call for explicit tier changes."""
    name = (name or "").strip()
    if not name:
        raise ValueError("user tag name cannot be empty")
    if tier not in (TIER_WHITELIST, TIER_INDIV_ACCEPTED):
        raise ValueError(f"invalid tier: {tier!r}")
    existing = session.execute(
        select(UserTag).where(func.lower(UserTag.name) == name.lower())
    ).scalar_one_or_none()
    if existing is not None:
        return existing
    row = UserTag(name=name, tier=tier)
    session.add(row)
    session.flush()
    return row


def get_by_name(session: Session, name: str) -> UserTag | None:
    return session.execute(
        select(UserTag).where(func.lower(UserTag.name) == (name or "").strip().lower())
    ).scalar_one_or_none()


def list_all(session: Session) -> list[UserTag]:
    return list(session.execute(select(UserTag).order_by(UserTag.name)).scalars())


def all_names(session: Session, *, tier: str | None = TIER_WHITELIST) -> list[str]:
    """Return every user_tag name (case-preserved). `tier=None` returns
    every row; otherwise filters to one tier. Default `tier='whitelist'`
    preserves the pre-IA semantic so existing callers (autocomplete,
    autotag harmonization) keep behaving as today without code changes."""
    stmt = select(UserTag.name)
    if tier is not None:
        stmt = stmt.where(UserTag.tier == tier)
    stmt = stmt.order_by(UserTag.name)
    return [r[0] for r in session.execute(stmt)]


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

    Tier rule (target's tier wins):
      - whitelist → whitelist: result whitelist (unchanged).
      - IA → IA: result IA (unchanged).
      - IA → whitelist: result whitelist. Re-pointed image_tag rows
        whose state was `individually_accepted` are promoted to
        `whitelist` in the same transaction — this is the rename's
        deliberate cross-tier promote.
      - whitelist → IA: raises `TierError`. Demoting a whitelist
        canonical via rename is forbidden because it's a footgun;
        the user has explicit demote actions if they want it.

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
        # fallback: rename source to target_name. Tier preserved.
        source.name = target_name
        session.flush()
        return True
    if target.id == source.id:
        # Same row (case-only rename).
        source.name = target_name
        session.flush()
        return True

    # Tier rule: refuse the demote-via-rename direction.
    if source.tier == TIER_WHITELIST and target.tier == TIER_INDIV_ACCEPTED:
        raise TierError(
            f"refusing to demote whitelist '{source.name}' into "
            f"individually-accepted '{target.name}' via rename"
        )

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

    # IA → whitelist cross-tier promote: state-bump re-pointed rows.
    if (source.tier == TIER_INDIV_ACCEPTED
            and target.tier == TIER_WHITELIST):
        from src.repositories.image_tag_repo import (
            STATE_INDIV_ACCEPTED, STATE_WHITELIST,
        )
        session.execute(
            update(ImageTag)
            .where(ImageTag.user_tag_id == target.id)
            .where(ImageTag.state == STATE_INDIV_ACCEPTED)
            .values(state=STATE_WHITELIST)
        )

    session.delete(source)
    session.flush()
    return True
