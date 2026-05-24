"""ImageCollectionModel.move_item rebuckets an item between subdir
lists. Used by the drag-to-subdir flow after the move service has done
the disk + DB work.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.models.caption_item import CaptionItem
from src.models.image_collection import ImageCollectionModel


def _make_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), (123, 45, 67)).save(path, format="JPEG", quality=80)


def _make_item(tmp_path: Path, subdir: str, name: str) -> CaptionItem:
    p = tmp_path / subdir / name
    _make_image(p)
    return CaptionItem(p, subdir)


def test_move_item_between_existing_buckets(qapp, tmp_path):
    cm = ImageCollectionModel()
    a = _make_item(tmp_path, "a", "x.jpg")
    b = _make_item(tmp_path, "b", "y.jpg")
    cm.set_all_items({"a": [a], "b": [b]})

    cm.move_item(a, "b")

    assert a not in cm._all_items["a"]
    assert a in cm._all_items["b"]
    # b's existing item is still there.
    assert b in cm._all_items["b"]


def test_move_item_to_new_bucket_creates_it(qapp, tmp_path):
    cm = ImageCollectionModel()
    a = _make_item(tmp_path, "a", "x.jpg")
    cm.set_all_items({"a": [a]})

    cm.move_item(a, "brand_new")

    assert "brand_new" in cm._all_items
    assert a in cm._all_items["brand_new"]
    assert a not in cm._all_items["a"]


def test_move_item_to_same_bucket_is_noop(qapp, tmp_path):
    cm = ImageCollectionModel()
    a = _make_item(tmp_path, "a", "x.jpg")
    cm.set_all_items({"a": [a]})
    cm.move_item(a, "a")
    assert cm._all_items["a"] == [a]


def test_move_emits_items_changed(qapp, tmp_path):
    cm = ImageCollectionModel()
    a = _make_item(tmp_path, "a", "x.jpg")
    cm.set_all_items({"a": [a], "b": []})
    seen = []
    cm.items_changed.connect(lambda: seen.append(True))
    cm.move_item(a, "b")
    assert seen  # at least one emission
