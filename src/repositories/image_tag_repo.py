"""image_tag, image_unmatched_autotag, image_tag_revision.

Phase 2 of the tag state refactor adds state-aware functions alongside
the existing API. Old callers continue to work on `replace_all` etc.;
new callers use `set_state` / `transition` / `replace_autotag_results`
/ `dedup`. Phase 3 swaps consumers; Phase 5 removes the old surface.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import delete as sql_delete, func, select, update as sql_update
from sqlalchemy.orm import Session

from src.db.schema import (
    ImageTag, ImageTagRevision,
)


REVISION_CAP = 5


# ---------------------------------------------------------------------------
# Tag state constants (Phase 2)
# ---------------------------------------------------------------------------

STATE_MANUAL = "manual"
STATE_WHITELIST = "whitelist"
STATE_INDIV_ACCEPTED = "individually_accepted"
STATE_INDIV_BLOCKED = "individually_blocked"
STATE_UNMATCHED = "unmatched"

ALL_STATES = (
    STATE_MANUAL, STATE_WHITELIST, STATE_INDIV_ACCEPTED,
    STATE_INDIV_BLOCKED, STATE_UNMATCHED,
)

# Lower = higher rank. Used by `dedup` to pick the survivor when two rows
# would have the same (image_id, lower(tag_text)).
STATE_RANK = {
    STATE_MANUAL: 1,
    STATE_WHITELIST: 2,
    STATE_INDIV_ACCEPTED: 3,
    STATE_INDIV_BLOCKED: 4,
    STATE_UNMATCHED: 5,
}

WRITEABLE_STATES = (STATE_MANUAL, STATE_WHITELIST, STATE_INDIV_ACCEPTED)
NON_WRITEABLE_STATES = (STATE_INDIV_BLOCKED, STATE_UNMATCHED)
AUTOTAG_STATES = (
    STATE_WHITELIST, STATE_INDIV_ACCEPTED, STATE_INDIV_BLOCKED, STATE_UNMATCHED,
)
# States whose rows are wiped + regenerated on every tagger run.
REGENERABLE_AUTOTAG_STATES = (STATE_WHITELIST, STATE_UNMATCHED)
# States the tagger preserves across runs (the user has already curated them).
PRESERVED_AUTOTAG_STATES = (STATE_INDIV_ACCEPTED, STATE_INDIV_BLOCKED)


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

@dataclass
class UnmatchedAggregateRow:
    """One row in the unmatched-tag dashboard. `source_model_id` is None
    when rows for this raw came from a mix of models — the UI surfaces that
    as an em-dash. Populated by `unmatched_dashboard_controller.refresh`
    from `image_tag` rows where `state='unmatched'`."""
    raw_tag: str
    count: int
    sum_confidence: float | None
    max_confidence: float | None
    source_model_id: int | None


# ===========================================================================
# Phase 2 — state-aware API
# ===========================================================================


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def list_for_image_in_states(
    session: Session, image_id: int, states: tuple[str, ...] | list[str],
) -> list[ImageTag]:
    """All `image_tag` rows for this image whose `state` is in `states`,
    ordered by position."""
    if not states:
        return []
    return list(session.execute(
        select(ImageTag)
        .where(ImageTag.image_id == image_id, ImageTag.state.in_(tuple(states)))
        .order_by(ImageTag.position)
    ).scalars())


def writeable_tags_for_image(session: Session, image_id: int) -> list[ImageTag]:
    """Tags that go into the `.txt`, in pure `position` order across all
    three writeable states (manual / whitelist / individually_accepted).
    Position is the single source of truth for `.txt` ordering — the user
    drags rows freely between states, and the disk order matches the UI
    order, which matches this query."""
    return list_for_image_in_states(session, image_id, WRITEABLE_STATES)


def get_row_by_name(
    session: Session, image_id: int, tag_text: str,
) -> ImageTag | None:
    """Return the row for this (image, tag_text) match (case-insensitive),
    or None. There should be at most one — `dedup` enforces this."""
    return session.execute(
        select(ImageTag).where(
            ImageTag.image_id == image_id,
            func.lower(ImageTag.tag_text) == (tag_text or "").lower(),
        ).limit(1)
    ).scalar_one_or_none()


def has_state(
    session: Session, image_id: int, tag_text: str, state: str,
) -> bool:
    row = get_row_by_name(session, image_id, tag_text)
    return row is not None and row.state == state


def find_across(
    session: Session, image_ids: list[int], tag_text: str,
    states: tuple[str, ...] | list[str],
) -> dict[int, ImageTag]:
    """For each image_id in `image_ids` that has an `image_tag` row whose
    tag_text matches (case-insensitive) AND state is in `states`,
    return image_id → row."""
    if not image_ids or not tag_text or not states:
        return {}
    rows = session.execute(
        select(ImageTag).where(
            ImageTag.image_id.in_(image_ids),
            func.lower(ImageTag.tag_text) == tag_text.lower(),
            ImageTag.state.in_(tuple(states)),
        )
    ).scalars()
    return {r.image_id: r for r in rows}


def distinct_manual_tag_names(session: Session) -> list[str]:
    """Return one display string per distinct manual tag name across the
    whole DB. Manual rows preserve user-typed casing, so two images that
    each typed `"asian"` and `"Asian"` would otherwise both surface — we
    fold case-insensitively and keep whichever casing the DB returns
    first. Used to feed the manual side of the tag autocomplete (the
    whitelist side comes from `user_tag_repo.all_names`)."""
    rows = session.execute(
        select(ImageTag.tag_text).where(ImageTag.state == STATE_MANUAL)
    ).scalars()
    out: list[str] = []
    seen: set[str] = set()
    for text in rows:
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
    out.sort(key=str.lower)
    return out


def distinct_previously_ia_raws(session: Session) -> set[str]:
    """Return the set of `raw_tag` values (lowercased) that have at
    least one `state='individually_accepted'` row anywhere in the DB.
    Used to lift unmatched candidates whose raw was already accepted
    on some image to the top of the unmatched section in the caption
    pane, with a "previously accepted" visual marker."""
    rows = session.execute(
        select(ImageTag.raw_tag).where(
            ImageTag.state == STATE_INDIV_ACCEPTED,
            ImageTag.raw_tag.is_not(None),
        )
    ).scalars()
    return {(r or "").lower() for r in rows if r}


def _next_position_for(session: Session, image_id: int, state: str) -> int:
    """Pick a position value for a freshly-inserted row. Manual + whitelist +
    accepted start at the back of the writeable run; blocked + unmatched
    park at 1000+ so they don't interleave."""
    if state in WRITEABLE_STATES:
        rows = list_for_image_in_states(session, image_id, WRITEABLE_STATES)
        return max((r.position for r in rows), default=-1) + 1
    base = 1000 if state == STATE_UNMATCHED else 2000
    rows = list_for_image_in_states(session, image_id, (state,))
    return max((r.position for r in rows), default=base - 1) + 1


def set_state(
    session: Session,
    image_id: int,
    tag_text: str,
    state: str,
    *,
    origin: str | None = None,
    raw_tag: str | None = None,
    source_model_id: int | None = None,
    confidence: float | None = None,
    user_tag_id: int | None = None,
) -> ImageTag:
    """Upsert a single row at (image_id, lower(tag_text)) with the given
    state. Inserts when missing, updates when present. Does NOT record
    lineage — callers that want a lineage entry should call
    `image_tag_lineage_repo.record` themselves (or use `transition` /
    higher-level helpers in `tag_state_service`)."""
    if state not in ALL_STATES:
        raise ValueError(f"invalid state: {state}")
    tag_text = (tag_text or "").strip()
    if not tag_text:
        raise ValueError("tag_text must be non-empty")
    if origin is None:
        origin = "user" if state == STATE_MANUAL else "autotag"

    row = get_row_by_name(session, image_id, tag_text)
    if row is not None:
        row.state = state
        row.origin = origin
        if raw_tag is not None:
            row.raw_tag = raw_tag
        if source_model_id is not None:
            row.source_model_id = source_model_id
        if confidence is not None:
            row.confidence = confidence
        if user_tag_id is not None:
            row.user_tag_id = user_tag_id
        row.updated_at = _utcnow()
        session.flush()
        return row

    row = ImageTag(
        image_id=image_id,
        tag_text=tag_text,
        position=_next_position_for(session, image_id, state),
        origin=origin,
        state=state,
        raw_tag=raw_tag,
        source_model_id=source_model_id,
        confidence=confidence,
        user_tag_id=user_tag_id,
        updated_at=_utcnow(),
    )
    session.add(row)
    session.flush()
    return row


def transition(
    session: Session, row_id: int, to_state: str,
) -> ImageTag:
    """Update an existing row to a new state. Returns the row."""
    if to_state not in ALL_STATES:
        raise ValueError(f"invalid state: {to_state}")
    row = session.get(ImageTag, row_id)
    if row is None:
        raise LookupError(f"image_tag id={row_id} not found")
    row.state = to_state
    if to_state == STATE_MANUAL:
        row.origin = "user"
    elif row.origin == "user":
        # Promoting a manual row to an autotag state is unusual but
        # supported; flip origin so the invariants in §3 still hold.
        row.origin = "autotag"
    row.updated_at = _utcnow()
    session.flush()
    return row


def delete_row(session: Session, row_id: int) -> None:
    row = session.get(ImageTag, row_id)
    if row is not None:
        session.delete(row)
        session.flush()


def delete_by_name(session: Session, image_id: int, tag_text: str) -> int:
    """Hard-delete every row matching (image_id, lower(tag_text))."""
    result = session.execute(
        sql_delete(ImageTag).where(
            ImageTag.image_id == image_id,
            func.lower(ImageTag.tag_text) == (tag_text or "").lower(),
        )
    )
    session.flush()
    return result.rowcount or 0


def dedup(session: Session, image_id: int) -> int:
    """Enforce one row per (image_id, lower(tag_text)). When duplicates
    exist, keep the highest-rank survivor (the lowest STATE_RANK value);
    delete the rest. Returns count deleted."""
    rows = list(session.execute(
        select(ImageTag).where(ImageTag.image_id == image_id)
    ).scalars())
    by_name: dict[str, list[ImageTag]] = {}
    for r in rows:
        by_name.setdefault((r.tag_text or "").lower(), []).append(r)

    deleted = 0
    for _name, group in by_name.items():
        if len(group) <= 1:
            continue
        group.sort(key=lambda r: STATE_RANK.get(r.state, 99))
        survivor = group[0]
        for loser in group[1:]:
            # Promote useful fields from the loser onto the survivor when
            # the survivor lacks them (e.g., a manual survivor gains the
            # user_tag_id from a deleted whitelist row).
            if survivor.user_tag_id is None and loser.user_tag_id is not None:
                survivor.user_tag_id = loser.user_tag_id
            if survivor.raw_tag is None and loser.raw_tag is not None:
                survivor.raw_tag = loser.raw_tag
            session.delete(loser)
            deleted += 1
    if deleted:
        session.flush()
    return deleted


def replace_autotag_results(
    session: Session,
    image_id: int,
    *,
    whitelist: list[dict],
    unmatched: list[dict],
    model_id: int | None,
) -> tuple[list[ImageTag], list[ImageTag]]:
    """Apply a tagger run's results to this image. Each `whitelist` /
    `unmatched` dict has: `tag_text`, optional `raw_tag`, `confidence`,
    and (for whitelist) `user_tag_id`.

    Additive, position-preserving for prior runs:

    - Whitelist emissions whose name is already in any writeable row
      (manual / individually_accepted / whitelist) are skipped entirely
      (no confidence refresh, no duplicate). Whitelist rows from prior
      runs persist across re-runs.
    - Truly-new whitelist names append after the existing writeable run
      at positions n..n+k-1 (where n = current writeable count), sorted
      DESC by confidence.
    - Unmatched: existing unmatched rows are merged with new emissions
      (dedup by lower(raw_tag), keeping the max confidence). The merged
      set is then re-packed into positions starting at
      max(individually_blocked.position) + 1 (default 2000), sorted
      DESC by confidence.
    - `individually_blocked` / `individually_accepted` / `manual` rows
      are untouched.

    Returns (whitelist_rows_written, unmatched_rows_written) — whitelist
    is the newly-inserted rows from this run only; unmatched is every
    row in the merged set (existing + new).
    """
    # 1) Whitelist — additive append by DESC confidence.
    existing_writeable = list_for_image_in_states(
        session, image_id, WRITEABLE_STATES,
    )
    # Suppression set for autotag emissions: any prior writeable row
    # (manual / accepted / whitelist) OR an individually_blocked row
    # (rank rule — the user has already curated this name).
    existing_blocked = list_for_image_in_states(
        session, image_id, (STATE_INDIV_BLOCKED,),
    )
    claimed_lower = {
        (r.tag_text or "").lower()
        for r in existing_writeable + existing_blocked
    }
    next_writeable_pos = max(
        (r.position for r in existing_writeable), default=-1,
    ) + 1

    new_wl_entries: list[dict] = []
    for entry in whitelist:
        tag_text = (entry.get("tag_text") or "").strip()
        if not tag_text:
            continue
        key = tag_text.lower()
        if key in claimed_lower:
            continue
        claimed_lower.add(key)
        new_wl_entries.append(entry)
    new_wl_entries.sort(
        key=lambda e: -(float(e.get("confidence") or 0.0)),
    )

    now = _utcnow()
    wl_written: list[ImageTag] = []
    for offset, entry in enumerate(new_wl_entries):
        tag_text = (entry.get("tag_text") or "").strip()
        row = ImageTag(
            image_id=image_id,
            tag_text=tag_text,
            position=next_writeable_pos + offset,
            origin="autotag",
            state=STATE_WHITELIST,
            raw_tag=entry.get("raw_tag"),
            source_model_id=model_id,
            confidence=entry.get("confidence"),
            user_tag_id=entry.get("user_tag_id"),
            updated_at=now,
        )
        session.add(row)
        wl_written.append(row)
    session.flush()

    # 2) Unmatched — merge with existing, dedupe by lower(raw_tag),
    #    keep max confidence, re-pack positions DESC by confidence
    #    starting after the highest individually_blocked position.
    existing_um = list_for_image_in_states(
        session, image_id, (STATE_UNMATCHED,),
    )
    by_raw: dict[str, ImageTag] = {}
    for row in existing_um:
        key = (row.raw_tag or row.tag_text or "").lower()
        if not key:
            continue
        by_raw[key] = row

    for entry in unmatched:
        tag_text = (entry.get("tag_text") or "").strip()
        if not tag_text:
            continue
        # Don't shadow names already in the writeable run.
        if tag_text.lower() in claimed_lower:
            continue
        raw = (entry.get("raw_tag") or tag_text).strip()
        key = raw.lower()
        new_conf = entry.get("confidence")
        prev = by_raw.get(key)
        if prev is None:
            row = ImageTag(
                image_id=image_id,
                tag_text=tag_text,
                position=0,  # placeholder; re-packed below
                origin="autotag",
                state=STATE_UNMATCHED,
                raw_tag=raw,
                source_model_id=model_id,
                confidence=new_conf,
                updated_at=now,
            )
            session.add(row)
            by_raw[key] = row
        else:
            prev_conf = prev.confidence
            if new_conf is not None and (
                prev_conf is None or new_conf > prev_conf
            ):
                prev.confidence = new_conf
                prev.raw_tag = raw
                if model_id is not None:
                    prev.source_model_id = model_id
                prev.updated_at = now
    session.flush()

    start = max(
        (r.position for r in existing_blocked), default=1999,
    ) + 1

    merged = sorted(
        by_raw.values(), key=lambda r: -(float(r.confidence or 0.0)),
    )
    for offset, row in enumerate(merged):
        row.position = start + offset
    session.flush()

    return wl_written, merged
