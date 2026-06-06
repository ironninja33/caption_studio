"""Rename and bulk-replace flows must collapse case-insensitive
duplicates within and across the tag lists."""
from pathlib import Path

from PIL import Image

from src.models.caption_item import CaptionItem


def _make(tmp_path: Path, text: str = "") -> CaptionItem:
    img = tmp_path / "x.png"
    Image.new("RGB", (4, 4), (1, 2, 3)).save(img)
    (tmp_path / "x.txt").write_text(text, encoding="utf-8")
    return CaptionItem(img, "sub")


def test_rename_to_existing_user_tag_dedups(qapp, tmp_path):
    ci = _make(tmp_path, "cat, dog")
    # Rename "cat" (index 0) to "dog" — already present at index 1.
    ci.rename_tag(0, "dog")
    assert ci.user_tags == ["dog"]
    # .txt round-trip reflects the single entry.
    assert ci.caption_path.read_text(encoding="utf-8") == "dog"


def test_rename_case_insensitive_dedup(qapp, tmp_path):
    ci = _make(tmp_path, "cat, Dog")
    ci.rename_tag(0, "DOG")
    # First occurrence wins → "DOG" survives, "Dog" dropped.
    assert ci.user_tags == ["DOG"]


def test_rename_user_into_existing_autotag_drops_autotag(qapp, tmp_path):
    """Rank rule: when a manual rename creates a name collision with an
    existing whitelist row, the manual row wins (rank 1 > rank 2) and the
    whitelist row is dropped by `_dedup_tags`."""
    ci = _make(tmp_path, "blue eyes")
    # Seed a whitelist row via the production path.
    ci.replace_autotag_section(
        matched_with_conf=[("cat", 0.9)], unmatched_with_conf=[],
    )
    # "blue eyes" is at index 0 (manual); rename it to "cat" — collides
    # with the existing whitelist row.
    ci.rename_tag(0, "cat")
    assert ci.user_tags == ["cat"]
    assert ci.autotag_tags == []


def test_tags_setter_dedups(qapp, tmp_path):
    """`item.tags = [...]` is used by on_tag_rename_all. Must dedup too."""
    ci = _make(tmp_path, "cat")
    ci.tags = ["dog", "Dog", "cat", "DOG"]
    assert ci.user_tags == ["dog", "cat"]


def test_add_tag_already_present_no_op(qapp, tmp_path):
    """Sanity: add_tag's own dedup still works (unchanged by the new
    invariant)."""
    ci = _make(tmp_path, "cat")
    assert ci.add_tag("CAT") is False
    assert ci.user_tags == ["cat"]


def test_dedup_preserves_order_in_first_occurrence(qapp, tmp_path):
    """The bulk `tags` setter dedupes case-insensitively via `_dedup_tags`,
    preserving the first occurrence's position."""
    ci = _make(tmp_path, "")
    ci.tags = ["one", "two", "three", "one", "two"]
    assert ci.user_tags == ["one", "two", "three"]
