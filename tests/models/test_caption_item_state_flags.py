"""CaptionItem's `is_user_tagged`, `is_autotagged`, `is_captioned`
properties derive from in-memory state (per the state-indicators
plan G1 amendment). No DB call required — the chip refreshes
whenever `_tags` / `_caption` change."""
import pytest
from PIL import Image

from src.models.caption_item import (
    CaptionItem, STATE_INDIV_ACCEPTED, STATE_INDIV_BLOCKED, STATE_MANUAL,
    STATE_UNMATCHED, STATE_WHITELIST, TagInstance,
)


@pytest.fixture
def empty_item(tmp_path):
    p = tmp_path / "img.png"
    Image.new("RGB", (8, 8)).save(p)
    return CaptionItem(p, "sub")


def test_flags_default_false_for_fresh_item(empty_item):
    assert empty_item.is_user_tagged is False
    assert empty_item.is_autotagged is False
    assert empty_item.is_captioned is False


def test_is_user_tagged_true_when_any_manual_row_present(empty_item):
    empty_item._tags = [TagInstance(tag_text="cat", state=STATE_MANUAL)]
    assert empty_item.is_user_tagged is True


def test_is_user_tagged_false_when_only_whitelist_rows(empty_item):
    empty_item._tags = [
        TagInstance(tag_text="asian", state=STATE_WHITELIST),
        TagInstance(tag_text="freckles", state=STATE_INDIV_ACCEPTED),
    ]
    assert empty_item.is_user_tagged is False


def test_is_autotagged_picks_up_whitelist(empty_item):
    empty_item._tags = [TagInstance(tag_text="asian", state=STATE_WHITELIST)]
    assert empty_item.is_autotagged is True


def test_is_autotagged_picks_up_individually_accepted(empty_item):
    empty_item._tags = [TagInstance(tag_text="x", state=STATE_INDIV_ACCEPTED)]
    assert empty_item.is_autotagged is True


def test_is_autotagged_picks_up_blocked_passthrough(empty_item):
    empty_item._blocked_passthrough_autotags = [("raw_blocked", 0.5, "Blocked")]
    assert empty_item.is_autotagged is True


def test_is_autotagged_picks_up_unmatched_candidate(empty_item):
    empty_item._unmatched_autotags = [("noise", 0.4)]
    assert empty_item.is_autotagged is True


def test_is_autotagged_false_for_manual_only(empty_item):
    """A purely user-typed image isn't `autotagged`."""
    empty_item._tags = [TagInstance(tag_text="redhead", state=STATE_MANUAL)]
    assert empty_item.is_autotagged is False


def test_is_captioned_follows_caption_string(empty_item):
    assert empty_item.is_captioned is False
    empty_item._caption = "A photo of a cat."
    assert empty_item.is_captioned is True
    empty_item._caption = ""
    assert empty_item.is_captioned is False


def test_flags_combine_independently(empty_item):
    """The three flags are orthogonal — set them in every combo and
    check none interferes with the others."""
    empty_item._tags = [
        TagInstance(tag_text="manual_tag", state=STATE_MANUAL),
        TagInstance(tag_text="white_tag", state=STATE_WHITELIST),
    ]
    empty_item._caption = "with a caption"
    assert empty_item.is_user_tagged is True
    assert empty_item.is_autotagged is True
    assert empty_item.is_captioned is True
