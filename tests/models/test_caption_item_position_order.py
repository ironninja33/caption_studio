"""Custom intermixed ordering for the writeable run.

Covers the Option-A refactor (see docs/plans/claude_tag_custom_ordering.md):
- `_tags` is a single list of `TagInstance`, position-ordered.
- Drag-reorder preserves state per row.
- `set_writeable_order` (used by multi-image common-tag reorder) preserves
  state per row while rewriting positions by name.
- Thumbnail preview reads `raw_text` → matches the caption-pane order.
"""
from pathlib import Path

from PIL import Image

from src.models.caption_item import (
    CaptionItem, TagInstance,
    STATE_MANUAL, STATE_WHITELIST, STATE_INDIV_ACCEPTED,
)


def _make_item(tmp_path: Path, content: str | None = None) -> CaptionItem:
    img = tmp_path / "img.png"
    Image.new("RGB", (4, 4), (1, 2, 3)).save(img)
    if content is not None:
        (tmp_path / "img.txt").write_text(content, encoding="utf-8")
    return CaptionItem(img, "sub")


def test_load_from_disk_preserves_order(qapp, tmp_path):
    item = _make_item(tmp_path, "c, a, b, A caption.")
    # Disk order survives — no alphabetical sort, no re-bucketing.
    assert item.tags == ["c", "a", "b"]


def test_replace_autotag_section_appends_at_end(qapp, tmp_path):
    """New whitelist names from a tagger run land AFTER the existing
    writeable run, not interleaved by state-bucket."""
    item = _make_item(tmp_path, "first, second, A caption.")
    item.replace_autotag_section(
        matched_with_conf=[("auto1", 0.9), ("auto2", 0.7)],
        unmatched_with_conf=[],
    )
    assert item.tags == ["first", "second", "auto1", "auto2"]


def test_drag_intermix_states(qapp, tmp_path):
    """Drag a whitelist row past a manual row → states stay; positions
    update."""
    item = _make_item(tmp_path, "m1, m2, A caption.")
    item.replace_autotag_section(
        matched_with_conf=[("w1", 0.9)], unmatched_with_conf=[],
    )
    assert item.tags == ["m1", "m2", "w1"]
    # Drag w1 (index 2) to index 0.
    item.reorder_tag(2, 0)
    assert item.tags == ["w1", "m1", "m2"]
    # States preserved per row.
    states = item.tag_states()
    assert states == {"w1": STATE_WHITELIST, "m1": STATE_MANUAL, "m2": STATE_MANUAL}


def test_subsequent_tagger_run_preserves_dragged_position(qapp, tmp_path):
    """A whitelist tag survives a re-run when the new emission contains
    its name — its position in the writeable list is unchanged."""
    item = _make_item(tmp_path, "m1, A caption.")
    item.replace_autotag_section(
        matched_with_conf=[("w1", 0.9), ("w2", 0.5)], unmatched_with_conf=[],
    )
    assert item.tags == ["m1", "w1", "w2"]
    # User drags w2 to position 1 (between m1 and w1).
    item.reorder_tag(2, 1)
    assert item.tags == ["m1", "w2", "w1"]
    # Re-run the tagger — same whitelist names re-emitted with new conf.
    item.replace_autotag_section(
        matched_with_conf=[("w1", 0.85), ("w2", 0.6)], unmatched_with_conf=[],
    )
    # w2 still at position 1; w1 still at position 2. Order preserved.
    assert item.tags == ["m1", "w2", "w1"]


def test_subsequent_tagger_run_drops_unemitted_whitelist(qapp, tmp_path):
    """A whitelist tag absent from the new run is removed; surviving
    names keep position; new names append at the end."""
    item = _make_item(tmp_path, "m1, A caption.")
    item.replace_autotag_section(
        matched_with_conf=[("a", 0.9), ("b", 0.7), ("c", 0.5)],
        unmatched_with_conf=[],
    )
    assert item.tags == ["m1", "a", "b", "c"]
    # User drags 'c' to position 1.
    item.reorder_tag(3, 1)
    assert item.tags == ["m1", "c", "a", "b"]
    # Re-run: 'b' is gone, 'a' and 'c' survive, 'd' is new.
    item.replace_autotag_section(
        matched_with_conf=[("a", 0.9), ("c", 0.5), ("d", 0.6)],
        unmatched_with_conf=[],
    )
    # 'b' deleted; 'a' and 'c' keep their positions; 'd' appends at end.
    assert item.tags == ["m1", "c", "a", "d"]


def test_subsequent_tagger_run_preserves_manual(qapp, tmp_path):
    """Manual rows are never touched by the tagger run, even if the
    tagger emits a matching whitelist tag (rank rule suppresses the
    emission)."""
    item = _make_item(tmp_path, "kept, A caption.")
    item.replace_autotag_section(
        matched_with_conf=[("kept", 0.99)], unmatched_with_conf=[],
    )
    # 'kept' stays as manual — the emission was suppressed (rank rule).
    assert item.tag_states() == {"kept": STATE_MANUAL}


def test_set_writeable_order_preserves_state(qapp, tmp_path):
    """The multi-select reorder helper rearranges positions by name
    without flattening per-row state."""
    item = _make_item(tmp_path, "")
    item.replace_autotag_section(
        matched_with_conf=[("w1", 0.9), ("w2", 0.7)], unmatched_with_conf=[],
    )
    item.add_tag("m1")
    assert item.tags == ["w1", "w2", "m1"]
    # Reorder via name list (multi-select code path).
    item.set_writeable_order(["m1", "w1", "w2"])
    assert item.tags == ["m1", "w1", "w2"]
    states = item.tag_states()
    assert states == {"m1": STATE_MANUAL, "w1": STATE_WHITELIST, "w2": STATE_WHITELIST}


def test_set_writeable_order_propagates_new_casing(qapp, tmp_path):
    """If the names passed differ in case from the stored TagInstance,
    the new casing is propagated."""
    item = _make_item(tmp_path, "tag_a, tag_b")
    item.set_writeable_order(["Tag_A", "Tag_B"])
    assert item.tags == ["Tag_A", "Tag_B"]


def test_set_writeable_order_trails_unlisted_names(qapp, tmp_path):
    """A tag in `_tags` whose name isn't in the passed list trails the
    listed names — defensive against an incomplete caller."""
    item = _make_item(tmp_path, "a, b, c")
    item.set_writeable_order(["c", "a"])
    # 'b' is unlisted — preserved at the end.
    assert item.tags == ["c", "a", "b"]


def test_thumbnail_preview_matches_pane_order(qapp, tmp_path):
    """The thumbnail caption preview reads from `raw_text`, which reads
    from `self.tags` — so the preview text and the caption-pane order
    agree (the bug this refactor fixes)."""
    item = _make_item(tmp_path, "m1, m2, A caption.")
    item.replace_autotag_section(
        matched_with_conf=[("w1", 0.9)], unmatched_with_conf=[],
    )
    item.reorder_tag(2, 0)  # drag w1 to front
    # Pane sees `item.tags`.
    assert item.tags == ["w1", "m1", "m2"]
    # Preview starts with the same sequence.
    assert item.thumbnail_preview.startswith("w1, m1, m2")


def test_serialize_to_disk_matches_position_order(qapp, tmp_path):
    item = _make_item(tmp_path, "")
    item.replace_autotag_section(
        matched_with_conf=[("w1", 0.9), ("w2", 0.7)], unmatched_with_conf=[],
    )
    item.add_tag("m1")
    item.reorder_tag(2, 0)  # m1 → front
    item.reorder_tag(2, 1)  # w2 → second (between m1 and w1)
    on_disk = item.caption_path.read_text(encoding="utf-8")
    assert on_disk == "m1, w2, w1"


def test_individually_accepted_appended_at_end(qapp, tmp_path):
    """Promoting an unmatched candidate (the `a`-key path is service-
    level; CaptionItem's role is to receive the new state instance from
    sync_from_db). Here we directly add an individually_accepted tag
    via the public reorder path to confirm position behavior."""
    item = _make_item(tmp_path, "m1, A caption.")
    item.replace_autotag_section(
        matched_with_conf=[("w1", 0.9)], unmatched_with_conf=[],
    )
    # Simulate sync_from_db assigning an individually_accepted row at
    # the end of the writeable run.
    item._tags.append(TagInstance(
        tag_text="acc", state=STATE_INDIV_ACCEPTED, confidence=0.6,
    ))
    item._serialize_and_save()
    assert item.tags == ["m1", "w1", "acc"]
    # State per row is what the caption pane reads.
    assert item.tag_states() == {
        "m1": STATE_MANUAL, "w1": STATE_WHITELIST, "acc": STATE_INDIV_ACCEPTED,
    }
