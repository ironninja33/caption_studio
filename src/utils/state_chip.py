"""Per-image and per-subdir state chip — the `[MAC]` indicator that
runs across the bulk + manual subdir lists and the manual thumbnail
column. One source of truth so the three panes can't drift apart.

Slots, left to right:
  M — manually tagged   (state='manual' in image_tag terms)
  A — autotagged        (any whitelist / accepted / blocked / unmatched row)
  C — captioned         (image has a caption string)

For single-image chips each slot is uppercase letter (`M`/`A`/`C`) when
the attribute is set, or `–` (EN DASH) when not.

For subdir aggregates the lowercase form (`m`/`a`/`c`) means "some
images in the subdir have it"; uppercase means "all images do"; dash
means "none". Empty subdirs return `None` so callers omit the chip
entirely (per the design's decision).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Protocol


ABSENT = "–"  # EN DASH, not hyphen — visually distinct from letters


class SlotColor(Enum):
    PRESENT = "present"   # uppercase letter — saturated green
    PARTIAL = "partial"   # lowercase letter — pale green (aggregates only)
    ABSENT  = "absent"    # dash — dim grey


@dataclass(frozen=True)
class StateChip:
    m: str
    a: str
    c: str

    def __str__(self) -> str:
        return f"[{self.m}{self.a}{self.c}]"

    @property
    def slot_colors(self) -> tuple[SlotColor, SlotColor, SlotColor]:
        return (_color_for(self.m), _color_for(self.a), _color_for(self.c))


def _color_for(slot: str) -> SlotColor:
    if slot == ABSENT:
        return SlotColor.ABSENT
    return SlotColor.PRESENT if slot.isupper() else SlotColor.PARTIAL


def format_image_chip(
    *, manually_tagged: bool, autotagged: bool, captioned: bool,
) -> StateChip:
    """Single-image chip: each slot is uppercase letter or dash. No
    lowercase ever — partial only makes sense for aggregates."""
    return StateChip(
        m="M" if manually_tagged else ABSENT,
        a="A" if autotagged    else ABSENT,
        c="C" if captioned     else ABSENT,
    )


def format_aggregate_chip(
    *, m_all: bool, m_some: bool, a_all: bool, a_some: bool,
    c_all: bool, c_some: bool,
) -> StateChip:
    """Subdir-aggregate chip. Uppercase = every image has it,
    lowercase = some do, dash = none. Caller is responsible for
    skipping the chip on empty subdirs (use `aggregate_states` to get
    `None` for empty input)."""
    def slot(letter: str, all_: bool, some: bool) -> str:
        if all_: return letter
        if some: return letter.lower()
        return ABSENT
    return StateChip(
        m=slot("M", m_all, m_some),
        a=slot("A", a_all, a_some),
        c=slot("C", c_all, c_some),
    )


class _HasStateFlags(Protocol):
    is_user_tagged: bool
    is_autotagged:  bool
    is_captioned:   bool


def aggregate_states(items: Iterable[_HasStateFlags]) -> StateChip | None:
    """Returns None for empty input — caller omits the chip entirely
    (decision: empty subdirs render no chip, not `[–––]`)."""
    item_list = list(items)
    if not item_list:
        return None
    n = len(item_list)
    m_c = sum(1 for it in item_list if it.is_user_tagged)
    a_c = sum(1 for it in item_list if it.is_autotagged)
    c_c = sum(1 for it in item_list if it.is_captioned)
    return format_aggregate_chip(
        m_all=(m_c == n), m_some=(m_c > 0),
        a_all=(a_c == n), a_some=(a_c > 0),
        c_all=(c_c == n), c_some=(c_c > 0),
    )


def chip_tooltip(chip: StateChip, *, aggregate: bool) -> str:
    """Human-readable description for hover / screen readers. For
    aggregates, lowercase reads as 'some images', uppercase as 'all
    images', dash as 'no images'. For single images it's plain
    'manually tagged' / 'not manually tagged'."""
    parts: list[str] = []
    for slot, label in (
        (chip.m, "manually tagged"),
        (chip.a, "autotagged"),
        (chip.c, "captioned"),
    ):
        if aggregate:
            if slot.isupper():
                parts.append(f"all images {label}")
            elif slot.islower():
                parts.append(f"some images {label}")
            else:
                parts.append(f"no images {label}")
        else:
            parts.append(label if slot != ABSENT else f"not {label}")
    return " · ".join(parts)
