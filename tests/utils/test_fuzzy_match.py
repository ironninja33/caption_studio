"""Unit tests for src.utils.fuzzy_match."""
from src.utils.fuzzy_match import normalize, score_pair, suggest_match


def test_normalize_idempotent():
    assert normalize("long_hair") == "long hair"
    assert normalize("long hair") == "long hair"
    assert normalize("  Long-Hair  ") == "long hair"
    assert normalize("Score_9_Up") == "score 9 up"
    assert normalize("") == ""
    # idempotent
    n = normalize("Long-Hair")
    assert normalize(n) == n


def test_score_pair_exact_normalized_is_one():
    assert score_pair("long_hair", "long hair") == 1.0
    assert score_pair("LONG-HAIR", "long_hair") == 1.0


def test_score_pair_unrelated_is_low():
    assert score_pair("cat", "dog") < 0.5


def test_suggest_match_finds_normalized_exact():
    out = suggest_match("long_hair", ["short hair", "long hair", "blue eyes"])
    assert out is not None
    assert out[0] == "long hair"
    assert out[1] == 1.0


def test_suggest_match_fuzzy_above_threshold():
    out = suggest_match(
        "blue_eyess",  # typo: extra 's'
        ["red eyes", "blue eyes", "green eyes"],
        threshold=0.8,
    )
    assert out is not None
    assert out[0] == "blue eyes"
    assert out[1] >= 0.8


def test_suggest_match_returns_none_below_threshold():
    out = suggest_match(
        "completely_unrelated_xyz",
        ["red eyes", "blue eyes", "green eyes"],
        threshold=0.85,
    )
    assert out is None


def test_suggest_match_empty_inputs():
    assert suggest_match("", ["a", "b"]) is None
    assert suggest_match("foo", []) is None


def test_suggest_match_containment_long_substring():
    # 'long hair' is fully contained in 'very long hair' but only at
    # length ratio 9/14 ≈ 0.64 — above the 0.5 guard, so containment
    # contributes its 0.7 bonus. Should clear a 0.65 threshold.
    out = suggest_match(
        "long_hair",
        ["very long hair"],
        threshold=0.65,
    )
    assert out is not None
    assert out[0] == "very long hair"


def test_suggest_match_containment_rejects_very_short_prefix():
    # 'a' is contained in 'aesthetic' but the length ratio is far below
    # 0.5; the containment bonus shouldn't fire.
    out = suggest_match("a", ["aesthetic"], threshold=0.5)
    assert out is None
