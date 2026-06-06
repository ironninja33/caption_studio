"""CaptionItem tag ordering: user-tags first, matched autotags sorted by
descending probability, unmatched (in-memory) also sorted DESC.
"""
from pathlib import Path

import pytest

from src.models.caption_item import CaptionItem


def _make_item(tmp_path: Path, content: str | None = None) -> CaptionItem:
    img = tmp_path / "img.png"
    img.write_bytes(b"")
    if content is not None:
        (tmp_path / "img.txt").write_text(content, encoding="utf-8")
    return CaptionItem(img, "sub")


def test_replace_autotag_section_sorts_desc(qapp, tmp_path):
    item = _make_item(tmp_path, "user_a, user_b, A caption.")
    item.replace_autotag_section(
        matched_with_conf=[("low", 0.3), ("hi", 0.95), ("mid", 0.6)],
        unmatched_with_conf=[("u_low", 0.1), ("u_hi", 0.9)],
    )
    # User tags first; matched autotags in DESC conf order; then caption.
    assert item.tags == ["user_a", "user_b", "hi", "mid", "low"]
    on_disk = item.caption_path.read_text(encoding="utf-8")
    assert on_disk == "user_a, user_b, hi, mid, low, A caption."
    # Unmatched also DESC.
    assert [r for r, _ in item.unmatched_autotags] == ["u_hi", "u_low"]


def test_replace_autotag_section_skips_when_name_already_in_user_tags(qapp, tmp_path):
    item = _make_item(tmp_path, "cat, A caption.")
    item.replace_autotag_section(
        matched_with_conf=[("cat", 0.99), ("dog", 0.8)],
        unmatched_with_conf=[],
    )
    # 'cat' already exists as user; only 'dog' is appended.
    assert item.tags == ["cat", "dog"]


def test_subsequent_replace_swaps_autotag_section_only(qapp, tmp_path):
    item = _make_item(tmp_path, "stay_user, A caption.")
    item.replace_autotag_section(
        matched_with_conf=[("a", 0.9), ("b", 0.7)], unmatched_with_conf=[],
    )
    assert item.tags == ["stay_user", "a", "b"]
    # Second run with different matched set replaces the autotag section.
    item.replace_autotag_section(
        matched_with_conf=[("c", 0.95), ("d", 0.5)], unmatched_with_conf=[],
    )
    assert item.tags == ["stay_user", "c", "d"]


def test_dedup_within_matched_keeps_highest(qapp, tmp_path):
    item = _make_item(tmp_path, "A caption.")
    item.replace_autotag_section(
        matched_with_conf=[("foo", 0.3), ("foo", 0.8), ("foo", 0.5)],
        unmatched_with_conf=[],
    )
    assert item.tags == ["foo"]


def test_add_user_tag_after_tagger_appends_at_end(qapp, tmp_path):
    """Adding a manual tag after a tagger run appends at the end of the
    writeable run (the custom-ordering refactor — no bucket grouping)."""
    item = _make_item(tmp_path, "first, A caption.")
    item.replace_autotag_section(
        matched_with_conf=[("auto_x", 0.9)], unmatched_with_conf=[],
    )
    assert item.tags == ["first", "auto_x"]
    item.add_tag("manual_after")
    assert item.tags == ["first", "auto_x", "manual_after"]


def test_remove_tag_in_autotag_section(qapp, tmp_path):
    item = _make_item(tmp_path, "u, A caption.")
    item.replace_autotag_section(
        matched_with_conf=[("a", 0.9), ("b", 0.7)], unmatched_with_conf=[],
    )
    # Remove 'a' (at index 1 in the combined view).
    removed = item.remove_tag(1)
    assert removed == "a"
    assert item.tags == ["u", "b"]


def test_remove_tag_in_user_section(qapp, tmp_path):
    item = _make_item(tmp_path, "u0, u1, A caption.")
    item.replace_autotag_section(
        matched_with_conf=[("auto", 0.9)], unmatched_with_conf=[],
    )
    removed = item.remove_tag(0)
    assert removed == "u0"
    assert item.tags == ["u1", "auto"]


def test_rename_tag_preserves_origin_and_confidence(qapp, tmp_path):
    item = _make_item(tmp_path, "u, A caption.")
    item.replace_autotag_section(
        matched_with_conf=[("autox", 0.9)], unmatched_with_conf=[],
    )
    # Rename 'autox' (index 1) → 'autoy'. Metadata must follow it.
    item.rename_tag(1, "autoy")
    meta = item.tag_metadata()
    assert meta["autoy"] == ("autotag-harmonized", 0.9)
    assert meta["u"] == ("user", None)


def test_reorder_preserves_state(qapp, tmp_path):
    """Drag-reorder updates position only; per-row state is preserved
    (custom-ordering refactor — TagInstance survives the swap)."""
    item = _make_item(tmp_path, "u, A caption.")
    item.replace_autotag_section(
        matched_with_conf=[("a1", 0.9), ("a2", 0.7)], unmatched_with_conf=[],
    )
    assert item.tags == ["u", "a1", "a2"]
    # Move 'a2' (index 2) before 'a1' (index 1).
    item.reorder_tag(2, 1)
    assert item.tags == ["u", "a2", "a1"]
    # State and confidence per row are preserved across the reorder.
    meta = item.tag_metadata()
    assert meta == {
        "u": ("user", None),
        "a1": ("autotag-harmonized", 0.9),
        "a2": ("autotag-harmonized", 0.7),
    }


def test_set_unmatched_autotags_sorts_desc(qapp, tmp_path):
    item = _make_item(tmp_path)
    item.set_unmatched_autotags([("a", 0.3), ("c", 0.7), ("b", 0.5)])
    assert [r for r, _ in item.unmatched_autotags] == ["c", "b", "a"]


def test_load_from_disk_treats_all_as_user(qapp, tmp_path):
    """Reload from .txt loses origin/confidence distinction. (Re-running
    the tagger restores it.)"""
    p = tmp_path / "img.txt"
    p.write_text("a, b, c, A caption.", encoding="utf-8")
    (tmp_path / "img.png").write_bytes(b"")
    item = CaptionItem(tmp_path / "img.png", "sub")
    assert item.user_tags == ["a", "b", "c"]
    assert item.autotag_tags == []
    meta = item.tag_metadata()
    assert all(v == ("user", None) for v in meta.values())


def test_tag_metadata_populated_after_run(qapp, tmp_path):
    item = _make_item(tmp_path, "u, A caption.")
    item.replace_autotag_section(
        matched_with_conf=[("auto", 0.85)], unmatched_with_conf=[],
    )
    meta = item.tag_metadata()
    assert meta["u"] == ("user", None)
    assert meta["auto"] == ("autotag-harmonized", 0.85)


def test_promote_unmatched_appends_to_user_tags(qapp, tmp_path):
    item = _make_item(tmp_path, "x, A caption.")
    item.set_unmatched_autotags([("raw_y", 0.6)])
    item.promote_unmatched_to_user_tag("raw_y", "Y")
    assert "Y" in item.user_tags
    assert item.has_unmatched_autotag("raw_y") is False
