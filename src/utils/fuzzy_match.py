"""Fuzzy tag-name matching helpers.

Used by:
    - The unmatched-tag dashboard, to suggest a likely user_tag for each
      pending raw tag.
    - The caption pane right-click menu, to surface a "Match to '<name>'
      (suggested)" item.
    - All three accept paths (Promote as-is, fuzzy-suggest accept,
      single-image `a`-key accept) call `normalize()` so accepted tags
      land in the user_tag vocabulary in a consistent form.

Scoring blends three signals (max of):
    1. Exact normalized match → 1.0
    2. rapidfuzz token_sort_ratio / 100
    3. Substring containment (with a length-ratio guard so very short
       prefixes don't match very long tag names) → 0.7
"""
from __future__ import annotations

import re

from rapidfuzz import fuzz, process


_NORMALIZE_RE = re.compile(r"[\s_\-]+")


def normalize(s: str) -> str:
    """Canonical form for fuzzy comparison and for user_tag insertion.

    Lowercase, collapse any run of whitespace / underscore / hyphen into
    a single space, trim. Idempotent.
    """
    if not s:
        return ""
    return _NORMALIZE_RE.sub(" ", s.lower()).strip()


def _containment_score(a: str, b: str) -> float:
    """Bidirectional substring containment with a length guard."""
    if not a or not b:
        return 0.0
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    if shorter not in longer:
        return 0.0
    if len(shorter) / len(longer) < 0.5:
        return 0.0
    return 0.7


def score_pair(raw: str, candidate: str) -> float:
    """Composite score in [0, 1] for raw vs candidate."""
    r = normalize(raw)
    c = normalize(candidate)
    if not r or not c:
        return 0.0
    if r == c:
        return 1.0
    token = fuzz.token_sort_ratio(r, c) / 100.0
    cont = _containment_score(r, c)
    return max(token, cont)


def suggest_match(
    raw: str,
    candidates: list[str],
    threshold: float = 0.85,
) -> tuple[str, float] | None:
    """Return `(best_candidate, score)` if the best score ≥ threshold,
    otherwise None. Candidates with the same top score break ties by the
    candidate that scores highest on `token_sort_ratio` alone — ie. the
    closer-overall match wins. Empty inputs return None."""
    if not raw or not candidates:
        return None
    r = normalize(raw)
    if not r:
        return None

    # Fast path: exact normalized match wins outright.
    for c in candidates:
        if normalize(c) == r:
            return (c, 1.0)

    # Use rapidfuzz `process.extract` for the bulk scan, then layer the
    # containment bonus on top.
    extracted = process.extract(
        r,
        [normalize(c) for c in candidates],
        scorer=fuzz.token_sort_ratio,
        limit=10,
    )
    if not extracted:
        return None

    # Map back to original candidate strings (process.extract returns
    # (string, score, index)). Also apply containment score and take max.
    best: tuple[str, float] | None = None
    for normed, token_score, idx in extracted:
        original = candidates[idx]
        token_score = token_score / 100.0
        cont = _containment_score(r, normed)
        score = max(token_score, cont)
        if best is None or score > best[1]:
            best = (original, score)

    if best is not None and best[1] >= threshold:
        return best
    return None
