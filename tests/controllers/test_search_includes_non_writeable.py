"""End-to-end regression for the search bar: queries against tags that
live on the *non-writeable* side of a CaptionItem (unmatched autotag
candidates, individually-blocked passthroughs) must surface the
images that carry them. Pre-fix the worker only saw `raw_text`, which
skipped these rows entirely."""
from pathlib import Path

import pytest
from PIL import Image

from src.models.caption_item import CaptionItem
from src.utils.loading_worker import SearchWorker


@pytest.fixture
def items(tmp_path, qapp):
    """Three CaptionItems with distinct non-writeable contents so each
    search query can pin one image without ambiguity."""
    out: list[CaptionItem] = []
    for i in range(3):
        p = tmp_path / f"img{i}.jpg"
        Image.new("RGB", (8, 8), (i * 30, 100, 200)).save(p, format="JPEG")
        ci = CaptionItem(p, "sub")
        out.append(ci)
    # img0: nothing extra.
    # img1: an unmatched autotag candidate.
    out[1]._unmatched_autotags = [("score_9", 0.98)]
    # img2: a blocked passthrough whose canonical name differs from raw.
    out[2]._blocked_passthrough_autotags = [("long_hair", 0.6, "long hair")]
    return out


def _run_search(items, pattern: str):
    """Drive SearchWorker synchronously so the test doesn't need a
    spinning Qt event loop for this assertion."""
    worker = SearchWorker(items, pattern, False, None, None)
    captured: list = []
    worker.search_complete.connect(
        lambda results, _p, _r: captured.append(results)
    )
    worker.run()  # call directly — no QThread start needed
    assert len(captured) == 1
    return captured[0]


def test_search_matches_unmatched_autotag_candidate(items):
    results = _run_search(items, "score_9")
    assert results == [items[1]]


def test_search_matches_blocked_passthrough_by_raw(items):
    results = _run_search(items, "long_hair")
    assert results == [items[2]]


def test_search_matches_blocked_passthrough_by_canonical(items):
    """The canonical name (`"long hair"`) is the user-facing version —
    a search for it must surface the image even though the raw is the
    underscored form."""
    results = _run_search(items, "long hair")
    assert results == [items[2]]


def test_search_is_case_insensitive_against_non_writeable(items):
    """The existing search was case-insensitive against writeable tags
    via `re.IGNORECASE`; the fix must preserve that for non-writeable
    rows too."""
    results = _run_search(items, "SCORE_9")
    assert results == [items[1]]


def test_search_for_pattern_in_no_image_returns_empty(items):
    assert _run_search(items, "nonexistent_tag_xyz") == []


# ---------------------------------------------------------------------------
# Scope dropdown: each search runs against a configurable subset of
# (writeable tags, non-writeable rows, captions).
# ---------------------------------------------------------------------------

def _run_scoped_search(items, pattern: str, *, w: bool, nw: bool, c: bool):
    worker = SearchWorker(
        items, pattern, False, None, None,
        search_writeable=w, search_non_writeable=nw, search_captions=c,
    )
    captured: list = []
    worker.search_complete.connect(
        lambda results, _p, _r: captured.append(results)
    )
    worker.run()
    return captured[0]


def test_unchecking_non_writeable_hides_unmatched_match(items):
    """When the dropdown's "Blocked / unmatched tags" box is off, a
    query that previously matched an unmatched candidate must now
    return nothing."""
    # All-on: finds img1 by its unmatched raw.
    assert _run_scoped_search(items, "score_9", w=True, nw=True, c=True) == [items[1]]
    # Non-writeable off: same query now returns empty.
    assert _run_scoped_search(items, "score_9", w=True, nw=False, c=True) == []


def test_unchecking_captions_hides_caption_match(tmp_path, qapp):
    """A query against caption text only matches when the Captions box
    is checked."""
    p = tmp_path / "img.jpg"
    Image.new("RGB", (8, 8)).save(p, format="JPEG")
    ci = CaptionItem(p, "sub")
    ci._caption = "a photograph of a forest"
    items = [ci]
    assert _run_scoped_search(items, "forest", w=True, nw=True, c=True) == [ci]
    assert _run_scoped_search(items, "forest", w=True, nw=True, c=False) == []


def test_unchecking_writeable_hides_manual_tag_match(tmp_path, qapp):
    from src.models.caption_item import STATE_MANUAL, TagInstance
    p = tmp_path / "img.jpg"
    Image.new("RGB", (8, 8)).save(p, format="JPEG")
    ci = CaptionItem(p, "sub")
    ci._tags = [TagInstance(tag_text="redhead", state=STATE_MANUAL)]
    items = [ci]
    assert _run_scoped_search(items, "redhead", w=True, nw=True, c=True) == [ci]
    assert _run_scoped_search(items, "redhead", w=False, nw=True, c=True) == []


def test_all_scope_flags_off_returns_no_results(items):
    """The defaulting matches the dropdown's "uncheck everything"
    behaviour: an empty haystack matches nothing, regardless of pattern."""
    assert _run_scoped_search(items, "score_9", w=False, nw=False, c=False) == []
