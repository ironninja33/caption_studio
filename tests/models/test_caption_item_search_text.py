"""`CaptionItem.search_text` — the source string used by the search
bar. It must include every name a user might reasonably search for:
writeable tags, the caption, unmatched autotag raw candidates, and
both the raw and canonical names of individually-blocked
passthroughs. Distinct from `raw_text` (which describes what gets
written to the .txt file)."""
import pytest
from PIL import Image

from src.models.caption_item import (
    CaptionItem, STATE_INDIV_ACCEPTED, STATE_MANUAL, STATE_WHITELIST,
    TagInstance,
)


@pytest.fixture
def item(tmp_path):
    p = tmp_path / "img.png"
    Image.new("RGB", (8, 8)).save(p)
    return CaptionItem(p, "sub")


def test_search_text_starts_with_writeable_tags_and_caption(item):
    """The existing `raw_text` content (writeable tags + caption) must
    still appear in `search_text` so the existing search behavior is
    preserved."""
    item._tags = [
        TagInstance(tag_text="redhead", state=STATE_MANUAL),
        TagInstance(tag_text="asian", state=STATE_WHITELIST),
    ]
    item._caption = "A descriptive caption."
    txt = item.search_text
    assert "redhead" in txt
    assert "asian" in txt
    assert "A descriptive caption." in txt


def test_search_text_includes_unmatched_raw_candidates(item):
    """The bug this fixes: a raw unmatched autotag wasn't searchable.
    After the fix, the raw_tag of every unmatched candidate appears in
    `search_text` so a query for it returns the image."""
    item._unmatched_autotags = [
        ("score_9", 0.98),
        ("masterpiece", 0.91),
    ]
    txt = item.search_text
    assert "score_9" in txt
    assert "masterpiece" in txt


def test_search_text_includes_blocked_passthrough_raw_and_canonical(item):
    """Blocked rows can be searched by either the raw_tag the model
    emitted or the canonical user_tag name it was harmonized to."""
    item._blocked_passthrough_autotags = [
        ("long_hair", 0.5, "long hair"),
    ]
    txt = item.search_text
    assert "long_hair" in txt
    assert "long hair" in txt


def test_search_text_blocked_passthrough_no_duplicate_when_raw_equals_canonical(item):
    """When the raw matches the canonical, include it once — no
    accidental duplication in the search-text payload."""
    item._blocked_passthrough_autotags = [
        ("foo", 0.5, "foo"),
    ]
    occurrences = item.search_text.count("foo")
    assert occurrences == 1


def test_search_text_empty_for_pristine_item(item):
    assert item.search_text == ""


def test_raw_text_unchanged_by_non_writeable_rows(item):
    """Regression guard: `raw_text` still describes what's written to
    the .txt file — adding unmatched / blocked rows must NOT alter it."""
    item._tags = [TagInstance(tag_text="cat", state=STATE_MANUAL)]
    item._caption = "A cat."
    item._unmatched_autotags = [("score_9", 0.9)]
    item._blocked_passthrough_autotags = [("noise", 0.5, "Noise")]
    assert item.raw_text == "cat, A cat."
