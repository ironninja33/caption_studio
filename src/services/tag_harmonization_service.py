"""Translate raw autotagger outputs into user-canonical tag lists.

**Legacy API (`apply`)** — returns matched / unmatched / blocked_passthrough.
Used by today's manual_controller `_on_tag_result`. Will be removed in
Phase 5 of the tag state refactor.

**New API (`harmonize`)** — returns a `HarmonizedRun` partitioned into
two buckets: `whitelist` (resolved via autotag_mapping or user_tag.name
fallback) and `unmatched` (everything else above the confidence
threshold, after the blacklist filter). Per-image `individually_blocked`
and `individually_accepted` state is NOT in scope here — those live in
`image_tag` and are merged in by `tag_state_service.apply_autotag_run`.

When `harmonize=True` on the legacy API, raw tags that match a row in
`autotag_mapping` get replaced with their user-canonical name; raw tags
with no match become "unmatched" and surface in the UI without being
written to the .txt file.

When `harmonize=False`, every raw tag above the confidence threshold is
returned as-is (no mapping lookup, no unmatched bucket).

Both matched and unmatched lists carry the per-tag confidence value (the
maximum confidence across all raws that map to a given user tag) and are
returned sorted DESC by confidence so callers can paint them in
highest-probability-first order.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from src.repositories import (
    autotag_ignore_repo,
    autotag_mapping_repo,
    image_unmatched_dismissed_repo,
    user_tag_repo,
)


# ---------------------------------------------------------------------------
# Phase 2 — new state-partitioned API
# ---------------------------------------------------------------------------


@dataclass
class ResolvedTag:
    """A raw that matched the whitelist (via mapping or name fallback)."""
    display_name: str           # canonical user_tag.name
    raw_tag: str
    confidence: float
    user_tag_id: int
    source_model_id: int | None


@dataclass
class UnresolvedTag:
    raw_tag: str
    confidence: float
    source_model_id: int | None


@dataclass
class HarmonizedRun:
    whitelist: list[ResolvedTag] = field(default_factory=list)
    unmatched: list[UnresolvedTag] = field(default_factory=list)


def harmonize(
    session: Session,
    raw_tags: list[tuple[str, float]],
    *,
    model_id: int | None,
    confidence_threshold: float = 0.35,
    image_id: int | None = None,
) -> HarmonizedRun:
    """Run the tag state refactor's v2 harmonization pipeline.

    Steps:
      1. Drop globally-blacklisted raws (`autotag_ignore`).
      2. If `image_id` is supplied, drop per-image dismissals.
      3. Apply the confidence threshold.
      4. Lookup raws in `autotag_mapping` (model-scoped > NULL-scoped).
      5. For unmapped raws, exact-name fallback against `user_tag`.
      6. Resolved raws → `whitelist` (deduped by user_tag, keeping max conf).
      7. Unresolved raws → `unmatched` (deduped by raw, keeping max conf).

    Returns a `HarmonizedRun` sorted DESC by confidence in each bucket.
    """
    # 1. Blacklist filter.
    ignored_lower = autotag_ignore_repo.list_lower(session)
    if ignored_lower:
        raw_tags = [(r, c) for r, c in raw_tags if r.lower() not in ignored_lower]

    # 2. Per-image dismissal filter.
    if image_id is not None:
        dismissed = image_unmatched_dismissed_repo.list_lower_for_image(
            session, image_id,
        )
        if dismissed:
            raw_tags = [(r, c) for r, c in raw_tags if r.lower() not in dismissed]

    # 3. Confidence threshold (None = treat as missing → keep).
    above = [(r, float(c or 0.0)) for r, c in raw_tags
             if (c is None) or (c >= confidence_threshold)]
    if not above:
        return HarmonizedRun()

    # 4. Explicit autotag_mapping lookup.
    raw_only = [r for r, _ in above]
    mapped = autotag_mapping_repo.lookup_all(session, raw_only, model_id=model_id)

    # 5. user_tag exact-name fallback for unmapped raws.
    unmapped = [r for r in raw_only if r not in mapped]
    name_matches = (
        user_tag_repo.get_by_names(session, unmapped) if unmapped else {}
    )

    # Build a lookup of canonical (name, id) for both resolved paths.
    # Only WHITELIST-tier user_tags are eligible to land raws in the
    # whitelist bucket — IA-tier mappings keep their raws unmatched, so
    # we silently skip them here and the raw falls through to the
    # unresolved → unmatched branch below. The user must manually accept
    # each IA-mapped raw via the 'a' key / right-click; the mapping just
    # remembers the normalized canonical name.
    canonical: dict[str, tuple[str, int]] = {}
    if mapped:
        all_names = list({n for n in mapped.values()})
        # user_tag_repo.get_by_names returns {lower_name: canonical_name}; we
        # need ids, so query the table directly via get_by_name.
        for n in all_names:
            ut = user_tag_repo.get_by_name(session, n)
            if ut is not None and ut.tier == "whitelist":
                canonical[n.lower()] = (ut.name, ut.id)
    for low_name, canon_name in name_matches.items():
        if low_name in canonical:
            continue
        ut = user_tag_repo.get_by_name(session, canon_name)
        if ut is not None and ut.tier == "whitelist":
            canonical[low_name] = (ut.name, ut.id)

    # 6 & 7. Partition.
    whitelist_max: dict[int, ResolvedTag] = {}
    unmatched_max: dict[str, UnresolvedTag] = {}

    for raw, conf in above:
        # Try explicit mapping first.
        resolved_name = mapped.get(raw)
        if resolved_name is None:
            resolved_name = name_matches.get(raw.lower())
        landed_in_whitelist = False
        if resolved_name is not None:
            entry = canonical.get(resolved_name.lower())
            if entry is not None:
                display, user_tag_id = entry
                prev = whitelist_max.get(user_tag_id)
                if prev is None or conf > prev.confidence:
                    whitelist_max[user_tag_id] = ResolvedTag(
                        display_name=display,
                        raw_tag=raw,
                        confidence=conf,
                        user_tag_id=user_tag_id,
                        source_model_id=model_id,
                    )
                landed_in_whitelist = True
            # else: `resolved_name` exists but the user_tag is IA-tier
            # (or missing). Fall through to the unmatched bucket so the
            # user can still accept the raw per image — the mapping just
            # didn't auto-promote it.
        if landed_in_whitelist:
            continue
        # Unresolved (or IA-mapped) → unmatched.
        key = raw.lower()
        prev = unmatched_max.get(key)
        if prev is None or conf > prev.confidence:
            unmatched_max[key] = UnresolvedTag(
                raw_tag=raw, confidence=conf, source_model_id=model_id,
            )

    whitelist = sorted(whitelist_max.values(), key=lambda r: -r.confidence)
    unmatched = sorted(unmatched_max.values(), key=lambda r: -r.confidence)
    return HarmonizedRun(whitelist=whitelist, unmatched=unmatched)


# Legacy `apply` and `HarmonizationResult` removed in Phase 5 — all
# callers now go through `harmonize` (which returns a state-partitioned
# `HarmonizedRun`).

