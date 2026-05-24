"""Translate raw autotagger outputs into user-canonical tag lists.

When `harmonize=True`, raw tags that match a row in `autotag_mapping` get
replaced with their user-canonical name; raw tags with no match become
"unmatched" and surface in the UI without being written to the .txt file.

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


@dataclass
class HarmonizationResult:
    matched: list[tuple[str, float]] = field(default_factory=list)
    unmatched: list[tuple[str, float]] = field(default_factory=list)


def apply(
    session: Session,
    raw_tags: list[tuple[str, float]],
    *,
    model_id: int | None,
    harmonize: bool,
    confidence_threshold: float = 0.35,
    image_id: int | None = None,
) -> HarmonizationResult:
    """Translate `raw_tags` (list of (raw_tag, confidence)) into a result.

    - `harmonize=False`: every tag with confidence >= threshold is returned
       in `matched` (verbatim raw text); `unmatched` is empty. Matched is
       sorted DESC by confidence.
    - `harmonize=True`: tags above the threshold are looked up in
       `autotag_mapping`. Matched → user-tag name (paired with the max raw
       confidence across all raws that mapped to it). Unmatched → kept in
       the unmatched list, also sorted DESC.

    Two new filters run BEFORE harmonization, so dropped raws never
    surface as either matched or unmatched:
      - Global `autotag_ignore` rows (always applied).
      - Per-image `image_unmatched_dismissed` rows (only applied when
        `image_id` is supplied — used during tagger re-runs so a raw the
        user has already deleted from this image doesn't come back).
    """
    # Cheap drops first; everything below operates on a smaller list.
    ignored_lower = autotag_ignore_repo.list_lower(session)
    if ignored_lower:
        raw_tags = [(r, c) for r, c in raw_tags
                    if r.lower() not in ignored_lower]
    if image_id is not None:
        dismissed_lower = image_unmatched_dismissed_repo.list_lower_for_image(
            session, image_id,
        )
        if dismissed_lower:
            raw_tags = [(r, c) for r, c in raw_tags
                        if r.lower() not in dismissed_lower]

    above = [(r, float(c or 0.0)) for r, c in raw_tags
             if (c is None) or (c >= confidence_threshold)]

    if not harmonize:
        matched = sorted(above, key=lambda x: -x[1])
        return HarmonizationResult(matched=matched, unmatched=[])

    raw_only = [r for r, _ in above]
    mappings = autotag_mapping_repo.lookup_all(session, raw_only, model_id=model_id)

    # Fall back to user-tag exact-name match (case-insensitive) for any raw
    # that doesn't have an explicit autotag_mapping. Explicit mappings still
    # win — the user might have created `cute_cat → cat` even though a
    # `cute_cat` user tag exists, and that intent should be honored.
    unmapped = [r for r in raw_only if r not in mappings]
    name_matches = user_tag_repo.get_by_names(session, unmapped) if unmapped else {}

    # Aggregate: per user_tag_name, keep the max confidence across all raws
    # that mapped to it. This way two raws mapping to "cat" don't produce
    # two rows; we keep the best probability.
    matched_max: dict[str, float] = {}
    unmatched: list[tuple[str, float]] = []
    # Track canonical casing from both sources so we surface the user's
    # preferred name (whatever was stored in user_tag.name first).
    canonical_name: dict[str, str] = {}
    for raw, name in mappings.items():
        canonical_name.setdefault(name.lower(), name)
    for low, canon in name_matches.items():
        canonical_name.setdefault(low, canon)

    for raw, conf in above:
        user_name = mappings.get(raw)
        if user_name is None:
            # Try exact-name fallback against user_tag.
            user_name = name_matches.get(raw.lower())
        if user_name is None:
            unmatched.append((raw, conf))
            continue
        key = user_name.lower()
        existing = matched_max.get(key)
        if existing is None or conf > existing:
            matched_max[key] = conf

    matched = [
        (canonical_name[k], v) for k, v in matched_max.items()
    ]
    matched.sort(key=lambda x: -x[1])
    unmatched.sort(key=lambda x: -x[1])
    return HarmonizationResult(matched=matched, unmatched=unmatched)
