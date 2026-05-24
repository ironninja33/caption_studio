"""autotag_ignore table operations.

Single global list of raw tag strings (case-insensitive uniqueness via
the `String(collation="NOCASE")` column). Used by
`tag_harmonization_service.apply` to drop ignored raws before they
reach the threshold/harmonize logic.
"""
from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.db.schema import AutotagIgnore


def add(session: Session, raw_tag: str) -> AutotagIgnore:
    """Insert (or fetch existing — case-insensitive) the raw tag. Always
    returns the row (the existing one on duplicate)."""
    name = (raw_tag or "").strip()
    if not name:
        raise ValueError("raw_tag must be non-empty")
    existing = get(session, name)
    if existing is not None:
        return existing
    row = AutotagIgnore(raw_tag=name)
    session.add(row)
    try:
        session.flush()
    except IntegrityError:
        session.rollback()
        return get(session, name)
    return row


def remove(session: Session, raw_tag: str) -> bool:
    """Delete the row whose raw_tag matches case-insensitively.
    Returns True if a row was deleted."""
    row = get(session, raw_tag)
    if row is None:
        return False
    session.delete(row)
    session.flush()
    return True


def get(session: Session, raw_tag: str) -> AutotagIgnore | None:
    return session.execute(
        select(AutotagIgnore).where(
            func.lower(AutotagIgnore.raw_tag) == raw_tag.lower(),
        )
    ).scalar_one_or_none()


def is_ignored(session: Session, raw_tag: str) -> bool:
    return get(session, raw_tag) is not None


def list_all(session: Session) -> list[AutotagIgnore]:
    """All rows, sorted by raw_tag ascending."""
    return list(
        session.execute(
            select(AutotagIgnore).order_by(func.lower(AutotagIgnore.raw_tag))
        ).scalars()
    )


def list_lower(session: Session) -> set[str]:
    """Lowercase set for cheap membership checks in harmonization."""
    return {
        name.lower()
        for name in session.execute(select(AutotagIgnore.raw_tag)).scalars()
    }
