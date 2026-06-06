"""Unmatched-section sort: unmatched candidates whose `raw_tag` has
been individually accepted at least once somewhere in the dataset
sort to the **top** of the unmatched section, are rendered in a
darker red, and carry the suffix "(unmatched, previously accepted)".
The rest follow in plain `(unmatched)` form. Each group sorts DESC
by confidence."""
from PyQt6.QtCore import Qt

from src.views.manual.caption_pane import (
    CaptionPane, DEFAULT_HIGHLIGHT_FG, DEFAULT_PREV_IA_UNMATCHED_FG,
    ROLE_STATE, ROLE_RAW_TAG,
)


def _row_texts(pane) -> list[str]:
    return [pane.tag_list.item(i).text() for i in range(pane.tag_list.count())]


def _row_color(pane, row: int):
    return pane.tag_list.item(row).foreground().color().name().lower()


def test_previously_ia_rows_sort_above_others_each_group_desc_by_conf(qapp):
    pane = CaptionPane()
    pane.set_tags(
        [],
        unmatched=[
            ("alpha", 0.30),     # plain unmatched
            ("beta",  0.95),     # previously accepted (highest conf)
            ("gamma", 0.40),     # previously accepted
            ("delta", 0.60),     # plain unmatched (highest of plains)
        ],
        previously_ia_raws={"beta", "gamma"},
    )
    rows = _row_texts(pane)
    # Group 1: previously-accepted, DESC by conf: beta (0.95), gamma (0.40).
    # Group 2: plain unmatched, DESC by conf: delta (0.60), alpha (0.30).
    assert rows == [
        "beta  (unmatched, previously accepted)",
        "gamma  (unmatched, previously accepted)",
        "delta  (unmatched)",
        "alpha  (unmatched)",
    ]


def test_previously_ia_rows_use_darker_red_color(qapp):
    pane = CaptionPane()
    pane.set_tags(
        [],
        unmatched=[("beta", 0.9), ("alpha", 0.5)],
        previously_ia_raws={"beta"},
    )
    # Row 0 is previously-accepted → darker red.
    assert _row_color(pane, 0) == DEFAULT_PREV_IA_UNMATCHED_FG.name().lower()
    # Row 1 is plain unmatched → normal highlight red.
    assert _row_color(pane, 1) == DEFAULT_HIGHLIGHT_FG.name().lower()


def test_previously_ia_rows_carry_distinct_tooltip(qapp):
    pane = CaptionPane()
    pane.set_tags(
        [],
        unmatched=[("beta", 0.91)],
        previously_ia_raws={"beta"},
    )
    item = pane.tag_list.item(0)
    assert "previously accepted" in item.toolTip()


def test_no_previously_ia_set_renders_today_behavior(qapp):
    """Regression guard: when no previously_ia_raws is passed, every
    unmatched row renders as it always did — same suffix, same color."""
    pane = CaptionPane()
    pane.set_tags(
        [],
        unmatched=[("alpha", 0.9), ("beta", 0.5)],
        # previously_ia_raws omitted → None.
    )
    rows = _row_texts(pane)
    # No previously_ia partitioning; the caller's order is reapplied as
    # DESC by confidence (the only sort within the "others" bucket).
    assert rows == [
        "alpha  (unmatched)",
        "beta  (unmatched)",
    ]
    assert _row_color(pane, 0) == DEFAULT_HIGHLIGHT_FG.name().lower()
    assert _row_color(pane, 1) == DEFAULT_HIGHLIGHT_FG.name().lower()


def test_previously_ia_matching_is_case_insensitive(qapp):
    """`raw_tag` casing in the DB doesn't always match the unmatched
    display casing — make sure we still partition correctly."""
    pane = CaptionPane()
    pane.set_tags(
        [],
        unmatched=[("Score_9", 0.95), ("ordinary", 0.5)],
        previously_ia_raws={"score_9"},   # lowercase in the set
    )
    rows = _row_texts(pane)
    assert rows == [
        "Score_9  (unmatched, previously accepted)",
        "ordinary  (unmatched)",
    ]


def test_role_state_remains_unmatched_for_keybind_compat(qapp):
    """The previously-accepted unmatched row is still an unmatched row
    semantically — keyboard shortcuts (`a`, Delete, etc.) must keep
    routing through the existing unmatched dispatch. The visual
    distinction is purely cosmetic."""
    pane = CaptionPane()
    pane.set_tags(
        [],
        unmatched=[("beta", 0.9)],
        previously_ia_raws={"beta"},
    )
    item = pane.tag_list.item(0)
    assert item.data(ROLE_STATE) == "unmatched"
    assert item.data(ROLE_RAW_TAG) == "beta"
