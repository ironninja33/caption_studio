"""`CaptionItem.search_text_for(*, writeable, non_writeable, captions)`
is the scope-aware feed for the search bar's dropdown. It must
include exactly the categories whose flag is True and nothing else."""
import pytest
from PIL import Image

from src.models.caption_item import (
    CaptionItem, STATE_INDIV_ACCEPTED, STATE_MANUAL, STATE_WHITELIST,
    TagInstance,
)


@pytest.fixture
def loaded(tmp_path):
    p = tmp_path / "img.png"
    Image.new("RGB", (8, 8)).save(p)
    ci = CaptionItem(p, "sub")
    ci._tags = [
        TagInstance(tag_text="manual_tag", state=STATE_MANUAL),
        TagInstance(tag_text="whitelist_tag", state=STATE_WHITELIST),
        TagInstance(tag_text="accepted_tag", state=STATE_INDIV_ACCEPTED),
    ]
    ci._caption = "the caption string"
    ci._unmatched_autotags = [("unmatched_raw", 0.5)]
    ci._blocked_passthrough_autotags = [("blocked_raw", 0.7, "blocked_canon")]
    return ci


def test_all_off_returns_empty(loaded):
    assert loaded.search_text_for(
        writeable=False, non_writeable=False, captions=False,
    ) == ""


def test_writeable_only_includes_manual_whitelist_accepted(loaded):
    out = loaded.search_text_for(
        writeable=True, non_writeable=False, captions=False,
    )
    assert "manual_tag" in out
    assert "whitelist_tag" in out
    assert "accepted_tag" in out
    # And excludes the others.
    assert "the caption string" not in out
    assert "unmatched_raw" not in out
    assert "blocked_raw" not in out
    assert "blocked_canon" not in out


def test_non_writeable_only_includes_unmatched_and_blocked(loaded):
    out = loaded.search_text_for(
        writeable=False, non_writeable=True, captions=False,
    )
    assert "unmatched_raw" in out
    assert "blocked_raw" in out
    assert "blocked_canon" in out
    # And excludes the others.
    assert "manual_tag" not in out
    assert "whitelist_tag" not in out
    assert "accepted_tag" not in out
    assert "the caption string" not in out


def test_captions_only_includes_just_the_caption(loaded):
    out = loaded.search_text_for(
        writeable=False, non_writeable=False, captions=True,
    )
    assert "the caption string" in out
    assert "manual_tag" not in out
    assert "unmatched_raw" not in out
    assert "blocked_raw" not in out


def test_all_three_on_matches_search_text_property(loaded):
    """Backwards compat: `search_text` is the all-on form."""
    assert loaded.search_text_for(
        writeable=True, non_writeable=True, captions=True,
    ) == loaded.search_text


def test_writeable_plus_captions_excludes_non_writeable(loaded):
    out = loaded.search_text_for(
        writeable=True, non_writeable=False, captions=True,
    )
    assert "manual_tag" in out
    assert "the caption string" in out
    assert "unmatched_raw" not in out
    assert "blocked_raw" not in out
