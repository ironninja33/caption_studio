"""Bulk worker end-to-end against a fixture directory."""
from pathlib import Path

import pytest
from PIL import Image

from src.utils.image_format_fix_worker import ImageFormatFixWorker


def _make_fixture(tmp_path: Path) -> dict[str, Path]:
    """Build a directory with a mix of OK / mislabeled / webp / garbage."""
    paths: dict[str, Path] = {}

    p = tmp_path / "good.jpg"
    Image.new("RGB", (16, 16), (255, 0, 0)).save(p, format="JPEG", quality=90)
    paths["good"] = p

    p = tmp_path / "real.webp"
    Image.new("RGB", (16, 16), (0, 255, 0)).save(p, format="WEBP")
    paths["webp"] = p

    p = tmp_path / "lying.jpg"  # extension .jpg, content WebP
    Image.new("RGB", (16, 16), (0, 0, 255)).save(p, format="WEBP")
    paths["lying_jpg_is_webp"] = p

    p = tmp_path / "wrong_png.png"  # extension .png, content JPEG
    Image.new("RGB", (16, 16), (200, 200, 0)).save(p, format="JPEG", quality=90)
    paths["wrong_png_is_jpeg"] = p

    p = tmp_path / "broken.jpg"
    p.write_bytes(b"not really an image at all" * 4)
    paths["broken"] = p

    # Subdirectory (test recursive walk).
    sub = tmp_path / "sub"
    sub.mkdir()
    p = sub / "nested.webp"
    Image.new("RGB", (8, 8), (123, 45, 67)).save(p, format="WEBP")
    paths["nested_webp"] = p

    return paths


def test_worker_end_to_end(qapp, tmp_path):
    paths = _make_fixture(tmp_path)
    worker = ImageFormatFixWorker(tmp_path)

    fixed: list[tuple[str, str, str, str]] = []
    worker.image_fixed.connect(
        lambda orig, fin, st, rsn: fixed.append((orig, fin, st, rsn))
    )

    summary_holder: dict = {}
    worker.finished_summary.connect(summary_holder.update)

    worker.start()
    worker.wait()
    qapp.processEvents()

    # OK file is unchanged.
    assert paths["good"].exists()
    assert paths["good"].read_bytes()[:3] == b"\xff\xd8\xff"

    # The real .webp file is gone, replaced by .jpg.
    assert not paths["webp"].exists()
    converted = tmp_path / "real.jpg"
    assert converted.exists()
    assert converted.read_bytes()[:3] == b"\xff\xd8\xff"

    # The lying-jpg case: stays at the same path, but the content is now
    # a real JPEG (was WebP).
    assert paths["lying_jpg_is_webp"].exists()
    assert paths["lying_jpg_is_webp"].read_bytes()[:3] == b"\xff\xd8\xff"

    # The wrong-png case: file renamed to .jpg.
    assert not paths["wrong_png_is_jpeg"].exists()
    assert (tmp_path / "wrong_png.jpg").exists()

    # Broken file untouched (failed).
    assert paths["broken"].exists()

    # Nested webp converted.
    assert not paths["nested_webp"].exists()
    assert (tmp_path / "sub" / "nested.jpg").exists()

    # Summary counts add up.
    statuses = [t[2] for t in fixed]
    assert statuses.count("failed") == 1
    assert statuses.count("converted_webp") >= 2
    # 'good.jpg' is OK — never sent to fix_image so never emitted.
    assert summary_holder["converted_webp"] >= 2
    assert summary_holder["failed"] == 1


def test_worker_dry_run_is_read_only(qapp, tmp_path):
    paths = _make_fixture(tmp_path)
    # Snapshot every file's bytes before.
    snapshot = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    worker = ImageFormatFixWorker(tmp_path, dry_run=True)
    summary: dict = {}
    worker.finished_summary.connect(summary.update)
    worker.start()
    worker.wait()
    qapp.processEvents()

    # No file added, removed, or modified.
    after = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert set(after.keys()) == set(snapshot.keys())
    for path, bytes_before in snapshot.items():
        assert after[path] == bytes_before

    # Counts reflect what WOULD have been done.
    assert summary["would_fix"] >= 4  # webp + lying.jpg + wrong_png + nested.webp


def test_worker_stop_is_graceful(qapp, tmp_path):
    """Calling stop() before run finishes mid-scan should still emit a
    finished_summary so the dialog can close cleanly."""
    _make_fixture(tmp_path)
    worker = ImageFormatFixWorker(tmp_path)
    received: dict = {}
    worker.finished_summary.connect(received.update)
    worker.stop()  # before start
    worker.start()
    worker.wait()
    qapp.processEvents()
    # Stop-before-start sets the flag → run() returns early with a
    # cancelled summary.
    assert received.get("cancelled") is True
