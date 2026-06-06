"""ThumbnailListModel populates `StateChipRole` from each
CaptionItem's three derived booleans, and `refresh_state_chip(index)`
re-reads them in place. Lock in the chip contract so a downstream
mutation that flips, say, `is_captioned` shows up on the next paint."""
import pytest
from PIL import Image

from src.models.caption_item import (
    CaptionItem, STATE_MANUAL, TagInstance,
)
from src.utils.state_chip import ABSENT, StateChip
from src.views.manual.thumbnail_delegate import StateChipRole
from src.views.manual.thumbnail_pane import ThumbnailListModel


def _make_item(tmp_path, name="img.png", *, manual=False, autotag=False,
               caption=False):
    p = tmp_path / name
    Image.new("RGB", (8, 8)).save(p)
    ci = CaptionItem(p, "sub")
    if manual:
        ci._tags = [TagInstance(tag_text="cat", state=STATE_MANUAL)]
    if autotag:
        ci._unmatched_autotags = [("noise", 0.3)]
    if caption:
        ci._caption = "a caption"
    return ci


def test_set_items_populates_chip_from_in_memory_flags(qapp, tmp_path):
    items = [
        _make_item(tmp_path, "a.png", manual=True, autotag=False, caption=True),
        _make_item(tmp_path, "b.png", manual=False, autotag=True, caption=False),
        _make_item(tmp_path, "c.png", manual=False, autotag=False, caption=False),
    ]
    model = ThumbnailListModel()
    model.set_items(items)

    chip0 = model.data(model.index(0, 0), StateChipRole)
    chip1 = model.data(model.index(1, 0), StateChipRole)
    chip2 = model.data(model.index(2, 0), StateChipRole)
    assert isinstance(chip0, StateChip)
    assert str(chip0) == f"[M{ABSENT}C]"
    assert str(chip1) == f"[{ABSENT}A{ABSENT}]"
    assert str(chip2) == f"[{ABSENT}{ABSENT}{ABSENT}]"


def test_refresh_state_chip_picks_up_new_caption(qapp, tmp_path):
    """A mid-session change to the underlying CaptionItem (e.g. user
    typed in the caption box) should be reflected by calling
    `refresh_state_chip(index)` — no need to rebuild the whole list."""
    ci = _make_item(tmp_path)
    model = ThumbnailListModel()
    model.set_items([ci])
    assert str(model.data(model.index(0, 0), StateChipRole)) == \
        f"[{ABSENT}{ABSENT}{ABSENT}]"

    ci._caption = "now captioned"

    captured: list[list[int]] = []
    model.dataChanged.connect(lambda tl, br, roles: captured.append(list(roles)))
    model.refresh_state_chip(0)

    assert str(model.data(model.index(0, 0), StateChipRole)) == \
        f"[{ABSENT}{ABSENT}C]"
    # The refresh emitted dataChanged for the chip role only.
    assert StateChipRole in captured[-1]


def test_refresh_state_chip_out_of_range_is_no_op(qapp, tmp_path):
    model = ThumbnailListModel()
    model.set_items([])
    model.refresh_state_chip(0)  # must not raise
    model.refresh_state_chip(-1)


def test_any_unmatched_among_uses_caption_item_directly(qapp, tmp_path):
    """The right-click `Delete all unmatched tags` menu entry depends
    on `any_unmatched_among` — verify it reads through to the live
    `_unmatched_autotags` on the CaptionItem (not a stale cached
    flag)."""
    items = [
        _make_item(tmp_path, "a.png"),
        _make_item(tmp_path, "b.png", autotag=True),
    ]
    model = ThumbnailListModel()
    model.set_items(items)
    assert model.any_unmatched_among([0]) is False
    assert model.any_unmatched_among([1]) is True
    assert model.any_unmatched_among([0, 1]) is True
