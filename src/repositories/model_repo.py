"""model table operations.

`register_tag_model(name, card_default)` is idempotent: on first call it
inserts a row with both `default_confidence` and `card_default_confidence`
equal to the card's recommended value; subsequent calls are no-ops UNLESS
the card default is missing, in which case it gets backfilled.

`set_default_confidence(...)` updates the user-editable value only; the
card_default_confidence is frozen.

`reset_default_confidence(...)` restores `default_confidence` from
`card_default_confidence`.
"""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.db.schema import Model


def register_tag_model(
    session: Session,
    name: str,
    *,
    card_default_confidence: float | None = None,
    display_name: str | None = None,
) -> Model:
    return _register(session, kind="tag", provider="huggingface", name=name,
                     card_default_confidence=card_default_confidence,
                     display_name=display_name)


def register_caption_model(
    session: Session,
    name: str,
    provider: str = "huggingface",
    *,
    display_name: str | None = None,
) -> Model:
    return _register(session, kind="caption", provider=provider, name=name,
                     card_default_confidence=None, display_name=display_name)


def _register(
    session: Session,
    *,
    kind: str,
    provider: str,
    name: str,
    card_default_confidence: float | None,
    display_name: str | None,
) -> Model:
    row = session.execute(
        select(Model).where(Model.provider == provider, Model.name == name)
    ).scalar_one_or_none()
    if row is None:
        row = Model(
            kind=kind,
            provider=provider,
            name=name,
            display_name=display_name,
            active=True,
            default_confidence=card_default_confidence,
            card_default_confidence=card_default_confidence,
        )
        session.add(row)
        session.flush()
        return row
    # Backfill the card default if missing AND we now know it.
    if row.card_default_confidence is None and card_default_confidence is not None:
        row.card_default_confidence = card_default_confidence
        if row.default_confidence is None:
            row.default_confidence = card_default_confidence
    session.flush()
    return row


def set_default_confidence(session: Session, model_id: int, value: float) -> None:
    row = session.get(Model, model_id)
    if row is None:
        raise ValueError(f"unknown model id {model_id}")
    row.default_confidence = value
    session.flush()


def reset_default_confidence(session: Session, model_id: int) -> None:
    row = session.get(Model, model_id)
    if row is None:
        raise ValueError(f"unknown model id {model_id}")
    row.default_confidence = row.card_default_confidence
    session.flush()


def get_by_provider_name(session: Session, provider: str, name: str) -> Model | None:
    return session.execute(
        select(Model).where(Model.provider == provider, Model.name == name)
    ).scalar_one_or_none()
