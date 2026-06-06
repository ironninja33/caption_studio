"""Cross-image tag state operations (Phase 2).

The manual controller dispatches every state-changing user action to one
of the functions in this module. They:

- compose `image_tag_repo` (per-row writes) + `image_tag_lineage_repo`
  (audit) + the whitelist/blacklist repos (cross-image policy);
- handle the "walk + transition" cases that span multiple loaded images
  (Q2 — promote/map/blacklist/delete-from-whitelist);
- enforce the rank rule via `image_tag_repo.dedup` after every mutation.

Per-image actions (block, unblock, accept, demote, set_manual) are also
here so the controller has one consistent entry point.

NOTE: writes to `.txt` files live on the caller (CaptionItem /
manual_controller) — this service is DB-only. Phase 3 wires the
CaptionItem mutations to fire alongside these calls.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from src.repositories import (
    autotag_ignore_repo,
    autotag_mapping_repo,
    image_tag_lineage_repo,
    image_tag_repo,
    user_tag_repo,
)
from src.repositories.image_tag_repo import (
    STATE_INDIV_ACCEPTED,
    STATE_INDIV_BLOCKED,
    STATE_MANUAL,
    STATE_UNMATCHED,
    STATE_WHITELIST,
)
from src.services.tag_harmonization_service import (
    HarmonizedRun, harmonize,
)


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class PerImageChange:
    image_id: int
    tag_text: str
    from_state: str | None
    to_state: str | None


@dataclass
class PromoteSummary:
    name: str
    user_tag_id: int
    changes: list[PerImageChange] = field(default_factory=list)

    @property
    def affected_images(self) -> int:
        return len({c.image_id for c in self.changes})


@dataclass
class BlacklistSummary:
    raw_tag: str
    changes: list[PerImageChange] = field(default_factory=list)

    @property
    def affected_images(self) -> int:
        return len({c.image_id for c in self.changes})


@dataclass
class DeleteWhitelistSummary:
    """Result of `delete_whitelist_globally`. `sub_mode` is one of
    'just_this' | 'demote_others' | 'demote_to_unmatched' | 'hard_delete'."""
    name: str
    sub_mode: str
    changes: list[PerImageChange] = field(default_factory=list)
    user_tag_deleted: bool = False


# ---------------------------------------------------------------------------
# Local (single-image) operations
# ---------------------------------------------------------------------------


def add_manual(
    session: Session, image_id: int, tag_text: str,
) -> image_tag_repo.ImageTag:
    """Insert/upgrade a row to `manual`. Idempotent — if the row exists
    in any state, it transitions to manual (rank-1 wins per spec §1.3).
    """
    name = (tag_text or "").strip()
    if not name:
        raise ValueError("tag_text must be non-empty")
    prev = image_tag_repo.get_row_by_name(session, image_id, name)
    prev_state = prev.state if prev else None
    user_tag_id = prev.user_tag_id if prev else None
    if user_tag_id is None:
        ut = user_tag_repo.get_by_name(session, name)
        if ut is not None:
            user_tag_id = ut.id
    row = image_tag_repo.set_state(
        session, image_id, name, STATE_MANUAL,
        origin="user",
        user_tag_id=user_tag_id,
    )
    image_tag_lineage_repo.record(
        session, image_id, row.tag_text,
        from_state=prev_state, to_state=STATE_MANUAL,
    )
    image_tag_repo.dedup(session, image_id)
    return row


def accept_unmatched(
    session: Session, image_id: int, raw_tag: str,
) -> image_tag_repo.ImageTag | None:
    """`a`-key path for an unmatched row. Transitions to
    `individually_accepted`. If an IA mapping exists for the raw, the
    row's `tag_text` is set to the mapped canonical name and the row
    points at that user_tag; otherwise the raw text is preserved
    (today's behavior). Returns the updated row, or None if no
    unmatched row matches the raw."""
    row = image_tag_repo.get_row_by_name(session, image_id, raw_tag)
    if row is None or row.state != STATE_UNMATCHED:
        return None
    # Look up an IA mapping for the row's raw_tag (not its current
    # tag_text — for unmatched rows raw_tag and tag_text usually agree
    # but the raw_tag field is the authoritative key on the mapping).
    raw_for_lookup = (row.raw_tag or raw_tag or "").strip()
    mapped_ut = _lookup_ia_mapping(session, raw_for_lookup)
    if mapped_ut is not None:
        row.tag_text = mapped_ut.name
        row.user_tag_id = mapped_ut.id
    image_tag_repo.transition(session, row.id, STATE_INDIV_ACCEPTED)
    image_tag_lineage_repo.record(
        session, image_id, row.tag_text,
        from_state=STATE_UNMATCHED, to_state=STATE_INDIV_ACCEPTED,
        raw_tag=row.raw_tag, source_model_id=row.source_model_id,
        confidence=row.confidence,
    )
    return row


def _lookup_ia_mapping(session: Session, raw_tag: str):
    """Return the IA-tier `user_tag` row for `raw_tag` if a mapping
    exists, else None. The autotag_mapping table is keyed by raw_tag
    (case-insensitive) and stores `user_tag_id`; we follow the FK and
    filter by `tier='individually_accepted'`. Whitelist-tier mappings
    are intentionally invisible here — those go through the autotag
    resolver, not the manual accept path."""
    if not raw_tag:
        return None
    from sqlalchemy import select, func
    from src.db.schema import AutotagMapping, UserTag
    row = session.execute(
        select(UserTag).join(
            AutotagMapping, AutotagMapping.user_tag_id == UserTag.id,
        ).where(
            func.lower(AutotagMapping.raw_tag) == raw_tag.lower(),
            UserTag.tier == "individually_accepted",
        ).limit(1)
    ).scalar_one_or_none()
    return row


@dataclass
class AcceptUnmatchedMappingSummary:
    """Result of `accept_unmatched_with_mapping`."""
    canonical_name: str
    user_tag_id: int
    raw_tag: str
    changes: list[PerImageChange] = field(default_factory=list)

    @property
    def affected_images(self) -> int:
        return len({c.image_id for c in self.changes})


class ConflictingTierError(ValueError):
    """Raised when `accept_unmatched_with_mapping` is asked to create
    an IA mapping pointing at a canonical name that already exists at
    `tier='whitelist'`. The caller (the controller's dialog) should
    surface this as an inline error and ask the user to pick a
    different name or use 'Map to whitelist…' instead."""


def create_ia_mapping(
    session: Session, *, raw_tag: str, canonical_name: str,
):
    """Create just the IA mapping (`autotag_mapping` row +
    IA-tier `user_tag`) — no per-image work, no cross-image promote.
    Used by the "Map to individually accept…" right-click flow which
    only wants to register the canonical name and IA *this one* row;
    subsequent `accept_unmatched` calls (e.g. 'a' on a different
    image) will resolve through this mapping.

    Raises `ConflictingTierError` if `canonical_name` already exists
    at `tier='whitelist'`. Returns the upserted user_tag."""
    raw_tag = (raw_tag or "").strip()
    canonical_name = (canonical_name or "").strip()
    if not raw_tag:
        raise ValueError("raw_tag must be non-empty")
    if not canonical_name:
        raise ValueError("canonical_name must be non-empty")
    existing = user_tag_repo.get_by_name(session, canonical_name)
    if existing is not None and existing.tier == "whitelist":
        raise ConflictingTierError(
            f"'{canonical_name}' is already on the whitelist; use "
            "'Map to whitelist…' instead or pick a different name"
        )
    ut = user_tag_repo.upsert(
        session, canonical_name, tier="individually_accepted",
    )
    autotag_mapping_repo.upsert(
        session, raw_tag=raw_tag, user_tag=ut, source_model_id=None,
    )
    return ut


def accept_unmatched_with_mapping(
    session: Session, *, raw_tag: str, canonical_name: str,
    loaded_image_ids: list[int],
) -> AcceptUnmatchedMappingSummary:
    """Create an IA mapping `raw_tag → canonical_name` and apply it to
    every loaded image's unmatched row that matches `raw_tag`. Mirrors
    `map_to_whitelist` but writes IA-tier `user_tag` rows and lands the
    per-image transitions in `state='individually_accepted'`. Raises
    `ConflictingTierError` if `canonical_name` already exists at
    `tier='whitelist'`.

    Future autotag runs that emit `raw_tag` still produce `unmatched`
    rows — IA mappings are not auto-applied by the resolver; the user
    must accept each new occurrence explicitly. The IA mapping's role
    is purely to remember the normalized canonical so subsequent
    accepts use it automatically."""
    raw_tag = (raw_tag or "").strip()
    canonical_name = (canonical_name or "").strip()
    if not raw_tag:
        raise ValueError("raw_tag must be non-empty")
    if not canonical_name:
        raise ValueError("canonical_name must be non-empty")

    # Guard against creating an IA mapping pointing at an existing
    # whitelist user_tag.
    existing = user_tag_repo.get_by_name(session, canonical_name)
    if existing is not None and existing.tier == "whitelist":
        raise ConflictingTierError(
            f"'{canonical_name}' is already on the whitelist; use "
            "'Map to whitelist…' instead or pick a different name"
        )

    ut = user_tag_repo.upsert(
        session, canonical_name, tier="individually_accepted",
    )
    autotag_mapping_repo.upsert(
        session, raw_tag=raw_tag, user_tag=ut, source_model_id=None,
    )
    summary = AcceptUnmatchedMappingSummary(
        canonical_name=ut.name, user_tag_id=ut.id, raw_tag=raw_tag,
    )

    if not loaded_image_ids:
        return summary

    # Promote matching unmatched rows by raw_tag, mirroring map_to_whitelist's
    # raw-side resolution.
    from sqlalchemy import select, func
    from src.db.schema import ImageTag
    rows = list(session.execute(
        select(ImageTag).where(
            ImageTag.image_id.in_(loaded_image_ids),
            func.lower(ImageTag.raw_tag) == raw_tag.lower(),
            ImageTag.state == STATE_UNMATCHED,
        )
    ).scalars())
    for row in rows:
        prev_state = row.state
        row.state = STATE_INDIV_ACCEPTED
        row.tag_text = ut.name
        row.user_tag_id = ut.id
        row.updated_at = datetime.now(timezone.utc)
        session.flush()
        image_tag_lineage_repo.record(
            session, row.image_id, row.tag_text,
            from_state=prev_state, to_state=STATE_INDIV_ACCEPTED,
            raw_tag=row.raw_tag, source_model_id=row.source_model_id,
            confidence=row.confidence,
        )
        # Dedup in case the image already had a manual or whitelist
        # row with the same canonical name.
        image_tag_repo.dedup(session, row.image_id)
        summary.changes.append(PerImageChange(
            image_id=row.image_id, tag_text=row.tag_text,
            from_state=prev_state, to_state=STATE_INDIV_ACCEPTED,
        ))
    return summary


def demote_to_unmatched(
    session: Session, image_id: int, tag_text: str,
) -> image_tag_repo.ImageTag | None:
    """Move a `whitelist` or `individually_accepted` row to `unmatched`.
    Delete-key path for those states. No-op if the row isn't in a
    demoteable state."""
    row = image_tag_repo.get_row_by_name(session, image_id, tag_text)
    if row is None or row.state not in (STATE_WHITELIST, STATE_INDIV_ACCEPTED):
        return None
    prev_state = row.state
    image_tag_repo.transition(session, row.id, STATE_UNMATCHED)
    image_tag_lineage_repo.record(
        session, image_id, row.tag_text,
        from_state=prev_state, to_state=STATE_UNMATCHED,
        raw_tag=row.raw_tag, source_model_id=row.source_model_id,
        confidence=row.confidence,
    )
    return row


def block_per_image(
    session: Session, image_id: int, tag_text: str,
) -> image_tag_repo.ImageTag | None:
    """Transition a `whitelist` (or `individually_accepted`) row to
    `individually_blocked` on this image only. No-op if the row is
    already blocked or doesn't exist in a blockable state."""
    row = image_tag_repo.get_row_by_name(session, image_id, tag_text)
    if row is None or row.state not in (STATE_WHITELIST, STATE_INDIV_ACCEPTED):
        return None
    prev_state = row.state
    image_tag_repo.transition(session, row.id, STATE_INDIV_BLOCKED)
    image_tag_lineage_repo.record(
        session, image_id, row.tag_text,
        from_state=prev_state, to_state=STATE_INDIV_BLOCKED,
        raw_tag=row.raw_tag, source_model_id=row.source_model_id,
        confidence=row.confidence,
    )
    return row


def unblock_per_image(
    session: Session, image_id: int, tag_text: str,
) -> image_tag_repo.ImageTag | None:
    """Move an `individually_blocked` row back to `whitelist`."""
    row = image_tag_repo.get_row_by_name(session, image_id, tag_text)
    if row is None or row.state != STATE_INDIV_BLOCKED:
        return None
    image_tag_repo.transition(session, row.id, STATE_WHITELIST)
    image_tag_lineage_repo.record(
        session, image_id, row.tag_text,
        from_state=STATE_INDIV_BLOCKED, to_state=STATE_WHITELIST,
        raw_tag=row.raw_tag, source_model_id=row.source_model_id,
        confidence=row.confidence,
    )
    return row


def delete_tag(
    session: Session, image_id: int, tag_text: str,
) -> bool:
    """Hard-delete every row for (image_id, lower(tag_text)). Records
    one lineage entry per deleted row. Returns True if anything was
    deleted."""
    rows = [
        r for r in image_tag_repo.list_for_image(session, image_id)
        if (r.tag_text or "").lower() == (tag_text or "").lower()
    ]
    if not rows:
        return False
    for r in rows:
        image_tag_lineage_repo.record(
            session, image_id, r.tag_text,
            from_state=r.state, to_state=None,
            raw_tag=r.raw_tag, source_model_id=r.source_model_id,
            confidence=r.confidence,
        )
    image_tag_repo.delete_by_name(session, image_id, tag_text)
    return True


# ---------------------------------------------------------------------------
# Cross-image (bulk) operations
# ---------------------------------------------------------------------------


def promote_to_whitelist(
    session: Session, name: str, *, loaded_image_ids: list[int],
) -> PromoteSummary:
    """Add `name` to `user_tag` (the whitelist) if not present. For every
    image in `loaded_image_ids` carrying `name` in state `unmatched` OR
    `individually_accepted`, transition to `whitelist`. Skip
    `individually_blocked` (the user already rejected per image).
    `manual` rows are kept manual (per spec line 24 / Q6) — they get
    their `user_tag_id` filled in for joinability."""
    name = (name or "").strip()
    if not name:
        raise ValueError("name must be non-empty")
    ut = user_tag_repo.upsert(session, name)
    summary = PromoteSummary(name=ut.name, user_tag_id=ut.id)

    if not loaded_image_ids:
        return summary

    # Transition unmatched + individually_accepted rows.
    rows = image_tag_repo.find_across(
        session, loaded_image_ids, ut.name,
        states=(STATE_UNMATCHED, STATE_INDIV_ACCEPTED),
    )
    for image_id, row in rows.items():
        prev_state = row.state
        image_tag_repo.transition(session, row.id, STATE_WHITELIST)
        row.user_tag_id = ut.id
        session.flush()
        image_tag_lineage_repo.record(
            session, image_id, row.tag_text,
            from_state=prev_state, to_state=STATE_WHITELIST,
            raw_tag=row.raw_tag, source_model_id=row.source_model_id,
            confidence=row.confidence,
        )
        summary.changes.append(PerImageChange(
            image_id=image_id, tag_text=row.tag_text,
            from_state=prev_state, to_state=STATE_WHITELIST,
        ))

    # Backfill user_tag_id on any `manual` rows with this name (no
    # state change — just joinability).
    manual_rows = image_tag_repo.find_across(
        session, loaded_image_ids, ut.name, states=(STATE_MANUAL,),
    )
    for image_id, row in manual_rows.items():
        if row.user_tag_id == ut.id:
            continue
        row.user_tag_id = ut.id
        session.flush()
    return summary


def map_to_whitelist(
    session: Session, raw_tag: str, target_user_tag: str, *,
    model_id: int | None,
    loaded_image_ids: list[int],
) -> PromoteSummary:
    """Insert `autotag_mapping(raw_tag → target_user_tag)`. For every
    loaded image: any row whose raw_tag matches `raw_tag` and is in
    state `unmatched` OR `individually_accepted` transitions to
    `whitelist` with tag_text = target name."""
    raw_tag = (raw_tag or "").strip()
    target_user_tag = (target_user_tag or "").strip()
    if not raw_tag or not target_user_tag:
        raise ValueError("raw_tag and target_user_tag must be non-empty")

    ut = user_tag_repo.upsert(session, target_user_tag)
    autotag_mapping_repo.upsert(
        session, raw_tag=raw_tag, user_tag=ut, source_model_id=None,
    )

    summary = PromoteSummary(name=ut.name, user_tag_id=ut.id)
    if not loaded_image_ids:
        return summary

    # Find rows by raw_tag (case-insensitive) in transitioning states.
    from sqlalchemy import select, func
    from src.db.schema import ImageTag
    rows = list(session.execute(
        select(ImageTag).where(
            ImageTag.image_id.in_(loaded_image_ids),
            func.lower(ImageTag.raw_tag) == raw_tag.lower(),
            ImageTag.state.in_((STATE_UNMATCHED, STATE_INDIV_ACCEPTED)),
        )
    ).scalars())
    for row in rows:
        prev_state = row.state
        row.state = STATE_WHITELIST
        row.tag_text = ut.name
        row.user_tag_id = ut.id
        row.updated_at = datetime.now(timezone.utc)
        session.flush()
        image_tag_lineage_repo.record(
            session, row.image_id, row.tag_text,
            from_state=prev_state, to_state=STATE_WHITELIST,
            raw_tag=row.raw_tag, source_model_id=row.source_model_id,
            confidence=row.confidence,
        )
        # Dedup in case the image already had a manual `ut.name` row.
        image_tag_repo.dedup(session, row.image_id)
        summary.changes.append(PerImageChange(
            image_id=row.image_id, tag_text=ut.name,
            from_state=prev_state, to_state=STATE_WHITELIST,
        ))
    return summary


def blacklist_raw(
    session: Session, raw_tag: str, *, loaded_image_ids: list[int],
) -> BlacklistSummary:
    """Add `raw_tag` to `autotag_ignore` (the blacklist). Delete every
    autotag-state `image_tag` row across loaded images whose raw_tag OR
    tag_text matches (case-insensitive)."""
    raw_tag = (raw_tag or "").strip()
    if not raw_tag:
        raise ValueError("raw_tag must be non-empty")
    autotag_ignore_repo.add(session, raw_tag)

    summary = BlacklistSummary(raw_tag=raw_tag)
    if not loaded_image_ids:
        return summary

    from sqlalchemy import select, func, or_
    from src.db.schema import ImageTag
    raw_l = raw_tag.lower()
    autotag_states = (
        STATE_WHITELIST, STATE_INDIV_ACCEPTED, STATE_INDIV_BLOCKED,
        STATE_UNMATCHED,
    )
    rows = list(session.execute(
        select(ImageTag).where(
            ImageTag.image_id.in_(loaded_image_ids),
            ImageTag.state.in_(autotag_states),
            or_(
                func.lower(ImageTag.raw_tag) == raw_l,
                func.lower(ImageTag.tag_text) == raw_l,
            ),
        )
    ).scalars())
    for row in rows:
        image_tag_lineage_repo.record(
            session, row.image_id, row.tag_text,
            from_state=row.state, to_state=None,
            raw_tag=row.raw_tag, source_model_id=row.source_model_id,
            confidence=row.confidence,
        )
        summary.changes.append(PerImageChange(
            image_id=row.image_id, tag_text=row.tag_text,
            from_state=row.state, to_state=None,
        ))
        session.delete(row)
    session.flush()
    return summary


def delete_whitelist_globally(
    session: Session, name: str, *,
    loaded_image_ids: list[int],
    sub_mode: str = "demote_others",
) -> DeleteWhitelistSummary:
    """Spec §"Delete from whitelist…" — four sub-modes:

      'just_this'          → no-op at this layer (handled by `block_per_image`).
      'demote_others'      → every loaded image's whitelist row for this
                              name becomes `individually_accepted`. The
                              `user_tag` row is deleted (so future tagger
                              runs no longer auto-match).
      'demote_to_unmatched'→ every loaded image's *autotag-origin* row for
                              this name (whitelist / individually_accepted
                              / individually_blocked) becomes `unmatched`.
                              `state == 'manual'` rows are left intact so
                              the user's typed instances survive. `user_tag`
                              row is deleted.
      'hard_delete'        → every loaded image's row for this name (any
                              autotag state) is deleted. `user_tag` row
                              is deleted.
    """
    name = (name or "").strip()
    if not name:
        raise ValueError("name must be non-empty")
    if sub_mode not in (
        "just_this", "demote_others", "demote_to_unmatched", "hard_delete",
    ):
        raise ValueError(f"invalid sub_mode: {sub_mode}")

    summary = DeleteWhitelistSummary(name=name, sub_mode=sub_mode)
    ut = user_tag_repo.get_by_name(session, name)
    if sub_mode == "just_this":
        return summary  # caller handles per-image block

    from sqlalchemy import select, func
    from src.db.schema import ImageTag

    if sub_mode == "demote_others":
        rows = list(session.execute(
            select(ImageTag).where(
                ImageTag.image_id.in_(loaded_image_ids) if loaded_image_ids else False,
                func.lower(ImageTag.tag_text) == name.lower(),
                ImageTag.state == STATE_WHITELIST,
            )
        ).scalars()) if loaded_image_ids else []
        for row in rows:
            image_tag_repo.transition(session, row.id, STATE_INDIV_ACCEPTED)
            row.user_tag_id = None
            session.flush()
            image_tag_lineage_repo.record(
                session, row.image_id, row.tag_text,
                from_state=STATE_WHITELIST, to_state=STATE_INDIV_ACCEPTED,
                raw_tag=row.raw_tag, source_model_id=row.source_model_id,
                confidence=row.confidence,
            )
            summary.changes.append(PerImageChange(
                image_id=row.image_id, tag_text=row.tag_text,
                from_state=STATE_WHITELIST, to_state=STATE_INDIV_ACCEPTED,
            ))
    elif sub_mode == "demote_to_unmatched":
        # Touch every autotag-origin row (whitelist / accepted / blocked);
        # leave `manual` rows alone so the user's typed instances stay
        # intact. `unmatched` rows are already at the bottom — skip to
        # avoid creating spurious lineage entries.
        autotag_states = (
            STATE_WHITELIST, STATE_INDIV_ACCEPTED, STATE_INDIV_BLOCKED,
        )
        rows = list(session.execute(
            select(ImageTag).where(
                ImageTag.image_id.in_(loaded_image_ids) if loaded_image_ids else False,
                func.lower(ImageTag.tag_text) == name.lower(),
                ImageTag.state.in_(autotag_states),
            )
        ).scalars()) if loaded_image_ids else []
        for row in rows:
            prev_state = row.state
            image_tag_repo.transition(session, row.id, STATE_UNMATCHED)
            row.user_tag_id = None
            session.flush()
            image_tag_lineage_repo.record(
                session, row.image_id, row.tag_text,
                from_state=prev_state, to_state=STATE_UNMATCHED,
                raw_tag=row.raw_tag, source_model_id=row.source_model_id,
                confidence=row.confidence,
            )
            summary.changes.append(PerImageChange(
                image_id=row.image_id, tag_text=row.tag_text,
                from_state=prev_state, to_state=STATE_UNMATCHED,
            ))
    else:  # hard_delete
        autotag_states = (
            STATE_WHITELIST, STATE_INDIV_ACCEPTED, STATE_INDIV_BLOCKED,
            STATE_UNMATCHED,
        )
        rows = list(session.execute(
            select(ImageTag).where(
                ImageTag.image_id.in_(loaded_image_ids) if loaded_image_ids else False,
                func.lower(ImageTag.tag_text) == name.lower(),
                ImageTag.state.in_(autotag_states),
            )
        ).scalars()) if loaded_image_ids else []
        for row in rows:
            image_tag_lineage_repo.record(
                session, row.image_id, row.tag_text,
                from_state=row.state, to_state=None,
                raw_tag=row.raw_tag, source_model_id=row.source_model_id,
                confidence=row.confidence,
            )
            summary.changes.append(PerImageChange(
                image_id=row.image_id, tag_text=row.tag_text,
                from_state=row.state, to_state=None,
            ))
            session.delete(row)
        session.flush()

    # Remove the whitelist entry. user_tag_repo.delete cascades
    # autotag_mapping; image_tag rows with user_tag_id pointing to it
    # become NULL (FK SET NULL).
    if ut is not None:
        user_tag_repo.delete(session, ut.name)
        summary.user_tag_deleted = True
    return summary


# ---------------------------------------------------------------------------
# Tagger-run integration
# ---------------------------------------------------------------------------


def apply_autotag_run(
    session: Session,
    image_id: int,
    *,
    model_id: int | None,
    raw_tags: list[tuple[str, float]],
    confidence_threshold: float = 0.35,
) -> HarmonizedRun:
    """End-to-end: harmonize → persist via
    `image_tag_repo.replace_autotag_results` → lineage entries for each
    new row. Preserves manual + individually_accepted +
    individually_blocked rows untouched."""
    run = harmonize(
        session, raw_tags,
        model_id=model_id,
        confidence_threshold=confidence_threshold,
        image_id=image_id,
    )

    # Translate to the dict shape replace_autotag_results expects.
    wl_entries = [
        {
            "tag_text": r.display_name,
            "raw_tag": r.raw_tag,
            "confidence": r.confidence,
            "user_tag_id": r.user_tag_id,
        }
        for r in run.whitelist
    ]
    um_entries = [
        {
            "tag_text": r.raw_tag,
            "raw_tag": r.raw_tag,
            "confidence": r.confidence,
        }
        for r in run.unmatched
    ]
    wl_rows, um_rows = image_tag_repo.replace_autotag_results(
        session, image_id,
        whitelist=wl_entries, unmatched=um_entries, model_id=model_id,
    )

    for row in wl_rows:
        image_tag_lineage_repo.record(
            session, image_id, row.tag_text,
            from_state=None, to_state=STATE_WHITELIST,
            raw_tag=row.raw_tag, source_model_id=row.source_model_id,
            confidence=row.confidence,
        )
    for row in um_rows:
        image_tag_lineage_repo.record(
            session, image_id, row.tag_text,
            from_state=None, to_state=STATE_UNMATCHED,
            raw_tag=row.raw_tag, source_model_id=row.source_model_id,
            confidence=row.confidence,
        )
    return run
