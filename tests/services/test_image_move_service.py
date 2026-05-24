"""Unit tests for src.services.image_move_service.

Covers the four behaviors the drag-and-drop flow depends on:
    1. Happy path — image + .txt sidecar move; CaptionItem fields updated;
       image_record.last_path bumped in the DB.
    2. Multi-item move.
    3. Name collision in target dir — file skipped, original untouched.
    4. Missing .txt sidecar — image moves anyway, no failure.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from src.models.caption_item import CaptionItem
from src.repositories import image_record_repo
from src.services import image_move_service


def _make_image(path: Path, color=(255, 0, 0)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color).save(path, format="JPEG", quality=90)


def _make_caption(path: Path, text: str = "hello, world") -> None:
    path.write_text(text, encoding="utf-8")


def test_move_single_item_happy_path(qapp, tmp_path, db_session):
    src_dir = tmp_path / "a"
    dst_dir = tmp_path / "b"
    src_img = src_dir / "x.jpg"
    _make_image(src_img)
    _make_caption(src_img.with_suffix(".txt"), "foo, bar")

    item = CaptionItem(src_img, "a")
    rec = image_record_repo.upsert(
        db_session, image_hash="hashA", path=src_img,
        width=16, height=16,
    )
    db_session.commit()
    item.set_record_id(rec.id)

    result = image_move_service.move_items([item], dst_dir, "b", db_session)
    db_session.commit()

    assert len(result.moved) == 1
    assert not result.collisions
    assert not result.failed

    # Disk: image + txt are in the new place, gone from the old.
    assert not src_img.exists()
    assert not src_img.with_suffix(".txt").exists()
    assert (dst_dir / "x.jpg").exists()
    assert (dst_dir / "x.txt").exists()
    assert (dst_dir / "x.txt").read_text(encoding="utf-8") == "foo, bar"

    # CaptionItem fields updated in the correct order (image_path drives
    # caption_path, so caption_path now points at the new .txt).
    assert item.image_path == dst_dir / "x.jpg"
    assert item.caption_path == dst_dir / "x.txt"
    assert item.subdirectory == "b"

    # DB last_path bumped, same row (no re-key).
    refreshed = image_record_repo.get_by_hash(db_session, "hashA")
    assert refreshed is not None
    assert refreshed.id == rec.id
    assert refreshed.last_path == str(dst_dir / "x.jpg")


def test_move_multi_item(qapp, tmp_path, db_session):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    items = []
    for i in range(3):
        p = src / f"img{i}.jpg"
        _make_image(p, color=(i * 50, 100, 200))
        _make_caption(p.with_suffix(".txt"), f"tag{i}")
        ci = CaptionItem(p, "src")
        items.append(ci)

    result = image_move_service.move_items(items, dst, "dst", db_session)
    assert len(result.moved) == 3
    assert not result.collisions
    assert not result.failed
    for i in range(3):
        assert (dst / f"img{i}.jpg").exists()
        assert (dst / f"img{i}.txt").exists()


def test_collision_is_skipped_not_overwritten(qapp, tmp_path, db_session):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src_img = src / "x.jpg"
    _make_image(src_img, color=(255, 0, 0))
    _make_caption(src_img.with_suffix(".txt"), "src side")

    # Pre-existing file at target with different contents.
    dst.mkdir(parents=True, exist_ok=True)
    existing = dst / "x.jpg"
    _make_image(existing, color=(0, 0, 255))
    existing_bytes_before = existing.read_bytes()

    item = CaptionItem(src_img, "src")
    result = image_move_service.move_items([item], dst, "dst", db_session)

    assert not result.moved
    assert len(result.collisions) == 1
    assert result.collisions[0][0] is item
    assert result.collisions[0][1] == dst / "x.jpg"
    # Original src file still in place — nothing was destroyed.
    assert src_img.exists()
    assert src_img.with_suffix(".txt").exists()
    # Target untouched.
    assert existing.read_bytes() == existing_bytes_before
    # Item fields unchanged.
    assert item.image_path == src_img
    assert item.subdirectory == "src"


def test_missing_caption_moves_image_only(qapp, tmp_path, db_session):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src_img = src / "x.jpg"
    _make_image(src_img)
    # No .txt sidecar created.
    item = CaptionItem(src_img, "src")

    result = image_move_service.move_items([item], dst, "dst", db_session)

    assert len(result.moved) == 1
    assert not result.collisions
    assert not result.failed
    assert (dst / "x.jpg").exists()
    assert not (dst / "x.txt").exists()
    assert item.image_path == dst / "x.jpg"


def test_move_without_session_still_mutates_disk_and_item(qapp, tmp_path):
    """The service must work when called without a DB session (e.g. when
    the engine is not initialized in test-only flows)."""
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src_img = src / "x.jpg"
    _make_image(src_img)
    _make_caption(src_img.with_suffix(".txt"), "tag")
    item = CaptionItem(src_img, "src")

    result = image_move_service.move_items([item], dst, "dst", session=None)
    assert len(result.moved) == 1
    assert (dst / "x.jpg").exists()
    assert (dst / "x.txt").exists()
    assert item.image_path == dst / "x.jpg"
    assert item.subdirectory == "dst"
