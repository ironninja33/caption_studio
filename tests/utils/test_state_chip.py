"""Pure-function tests for the `[MAC]` state chip formatter, the
aggregate calculator, and the human-readable tooltip helper."""
import pytest

from src.utils.state_chip import (
    ABSENT, SlotColor, StateChip,
    aggregate_states, chip_tooltip,
    format_aggregate_chip, format_image_chip,
)


# ---------------------------------------------------------------------------
# Single-image chip — exhaustive over the 8-combo space.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("m,a,c,expected_text", [
    (False, False, False, f"[{ABSENT}{ABSENT}{ABSENT}]"),
    (True,  False, False, f"[M{ABSENT}{ABSENT}]"),
    (False, True,  False, f"[{ABSENT}A{ABSENT}]"),
    (False, False, True,  f"[{ABSENT}{ABSENT}C]"),
    (True,  True,  False, f"[MA{ABSENT}]"),
    (True,  False, True,  f"[M{ABSENT}C]"),
    (False, True,  True,  f"[{ABSENT}AC]"),
    (True,  True,  True,  "[MAC]"),
])
def test_format_image_chip_all_eight_combos(m, a, c, expected_text):
    chip = format_image_chip(manually_tagged=m, autotagged=a, captioned=c)
    assert str(chip) == expected_text


def test_image_chip_slot_colors_present_or_absent_only():
    """Single-image chips never use the lowercase/partial form."""
    chip = format_image_chip(manually_tagged=True, autotagged=False, captioned=True)
    assert chip.slot_colors == (
        SlotColor.PRESENT, SlotColor.ABSENT, SlotColor.PRESENT,
    )


# ---------------------------------------------------------------------------
# Aggregate chip — covers the lattice (none / some / all) per axis.
# ---------------------------------------------------------------------------

def test_aggregate_all_uppercase_when_every_image_has_it():
    chip = format_aggregate_chip(
        m_all=True, m_some=True,
        a_all=True, a_some=True,
        c_all=True, c_some=True,
    )
    assert str(chip) == "[MAC]"


def test_aggregate_lowercase_for_partial_coverage():
    chip = format_aggregate_chip(
        m_all=False, m_some=True,    # some images
        a_all=False, a_some=False,   # none
        c_all=False, c_some=True,    # some
    )
    assert str(chip) == f"[m{ABSENT}c]"
    assert chip.slot_colors == (
        SlotColor.PARTIAL, SlotColor.ABSENT, SlotColor.PARTIAL,
    )


def test_aggregate_dash_when_no_image_has_it():
    chip = format_aggregate_chip(
        m_all=False, m_some=False,
        a_all=False, a_some=False,
        c_all=False, c_some=False,
    )
    assert str(chip) == f"[{ABSENT}{ABSENT}{ABSENT}]"
    assert chip.slot_colors == (SlotColor.ABSENT,) * 3


def test_aggregate_mixed_some_and_all():
    chip = format_aggregate_chip(
        m_all=True,  m_some=True,    # all
        a_all=False, a_some=True,    # some
        c_all=False, c_some=False,   # none
    )
    assert str(chip) == f"[Ma{ABSENT}]"


# ---------------------------------------------------------------------------
# aggregate_states — convenience over iterables of CaptionItem-shaped objs.
# ---------------------------------------------------------------------------

class _StubItem:
    def __init__(self, *, m=False, a=False, c=False):
        self.is_user_tagged = m
        self.is_autotagged = a
        self.is_captioned = c


def test_aggregate_states_empty_returns_none_so_caller_omits_chip():
    assert aggregate_states([]) is None


def test_aggregate_states_single_item_acts_like_an_image_chip():
    chip = aggregate_states([_StubItem(m=True, a=False, c=True)])
    # One item: all-or-nothing reduces to uppercase / dash.
    assert str(chip) == f"[M{ABSENT}C]"


def test_aggregate_states_mixed_collapses_to_partial():
    items = [
        _StubItem(m=True, a=True, c=False),
        _StubItem(m=False, a=True, c=True),
        _StubItem(m=True, a=False, c=False),
    ]
    chip = aggregate_states(items)
    # M: 2 of 3 → lowercase. A: 2 of 3 → lowercase. C: 1 of 3 → lowercase.
    assert str(chip) == "[mac]"


def test_aggregate_states_all_set_all_uppercase():
    items = [_StubItem(m=True, a=True, c=True) for _ in range(4)]
    chip = aggregate_states(items)
    assert str(chip) == "[MAC]"


# ---------------------------------------------------------------------------
# Tooltip text.
# ---------------------------------------------------------------------------

def test_tooltip_single_image_says_plain_attribute():
    chip = format_image_chip(manually_tagged=True, autotagged=False, captioned=True)
    txt = chip_tooltip(chip, aggregate=False)
    assert "manually tagged" in txt
    assert "not autotagged" in txt
    assert "captioned" in txt and "not captioned" not in txt


def test_tooltip_aggregate_distinguishes_all_some_none():
    chip = format_aggregate_chip(
        m_all=True, m_some=True,
        a_all=False, a_some=True,
        c_all=False, c_some=False,
    )
    txt = chip_tooltip(chip, aggregate=True)
    assert "all images manually tagged" in txt
    assert "some images autotagged" in txt
    assert "no images captioned" in txt


def test_tooltip_separator_is_consistent():
    """Tooltip text joins on ` · ` — keep this stable so callers can
    show / log / search reliably."""
    chip = format_image_chip(manually_tagged=True, autotagged=True, captioned=True)
    parts = chip_tooltip(chip, aggregate=False).split(" · ")
    assert len(parts) == 3
