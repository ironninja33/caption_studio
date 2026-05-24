"""Image-format-fixer pure-logic tests.

Cover the magic-byte table, _detect's three statuses, and the rewrites
fix_image performs (in-place reencode, rename, webp→jpg, webp+alpha→png,
collision handling, atomic save, EXIF baked in, dry-run is read-only,
unreadable is a clean fail).
"""
import io
from pathlib import Path

import pytest
from PIL import Image

from src.utils.image_format_fixer import (
    FixResult, ImageDiagnosis,
    _detect, _sniff_format, _format_from_extension,
    _ensure_unique, _output_mode, _preferred_ext,
    fix_image, iter_images, scan_directory,
)


# ---- helpers ------------------------------------------------------------

def _save_real_jpeg(path: Path, color=(80, 120, 200), size=(16, 16)):
    Image.new("RGB", size, color).save(path, format="JPEG", quality=90)


def _save_real_png(path: Path, color=(10, 20, 30), size=(16, 16), alpha=False):
    if alpha:
        Image.new("RGBA", size, color + (128,)).save(path, format="PNG")
    else:
        Image.new("RGB", size, color).save(path, format="PNG")


def _save_real_webp(path: Path, color=(40, 50, 60), size=(16, 16), alpha=False):
    mode = "RGBA" if alpha else "RGB"
    val = color + (200,) if alpha else color
    Image.new(mode, size, val).save(path, format="WEBP", lossless=False)


def _write_garbage(path: Path):
    path.write_bytes(b"this is not an image at all" * 4)


# ---- _sniff_format ------------------------------------------------------

def test_sniff_jpeg():
    assert _sniff_format(b"\xff\xd8\xff" + b"\x00" * 30) == "jpeg"


def test_sniff_png():
    assert _sniff_format(b"\x89PNG\r\n\x1a\n" + b"\x00" * 24) == "png"


def test_sniff_webp_requires_riff_and_webp_marker():
    head = b"RIFF\x10\x00\x00\x00WEBPVP8 "
    assert _sniff_format(head) == "webp"


def test_sniff_riff_but_not_webp_is_unknown():
    # WAV / AVI etc. share RIFF.
    head = b"RIFF\x10\x00\x00\x00WAVEfmt "
    assert _sniff_format(head) is None


def test_sniff_gif_bmp_tiff():
    assert _sniff_format(b"GIF89a" + b"\x00" * 26) == "gif"
    assert _sniff_format(b"GIF87a" + b"\x00" * 26) == "gif"
    assert _sniff_format(b"BM" + b"\x00" * 30) == "bmp"
    assert _sniff_format(b"II*\x00" + b"\x00" * 28) == "tiff"
    assert _sniff_format(b"MM\x00*" + b"\x00" * 28) == "tiff"


def test_sniff_unknown_returns_none():
    assert _sniff_format(b"\x00" * 32) is None


def test_format_from_extension():
    assert _format_from_extension(Path("a.jpg")) == "jpeg"
    assert _format_from_extension(Path("a.JPEG")) == "jpeg"
    assert _format_from_extension(Path("a.png")) == "png"
    assert _format_from_extension(Path("a.webp")) == "webp"
    assert _format_from_extension(Path("a.tif")) == "tiff"
    assert _format_from_extension(Path("a.txt")) is None


# ---- _detect ------------------------------------------------------------

def test_detect_ok_jpeg(tmp_path):
    p = tmp_path / "img.jpg"
    _save_real_jpeg(p)
    diag = _detect(p)
    assert diag.status == "ok"
    assert diag.actual == "jpeg"


def test_detect_extension_mismatch_jpg_that_is_webp(tmp_path):
    """The actual user-reported bug: .jpg file with WebP content."""
    p = tmp_path / "mislabeled.jpg"
    _save_real_webp(p)
    diag = _detect(p)
    # WebP always reports as needs_convert_from_webp regardless of the
    # extension — they all funnel to the same fix path.
    assert diag.status == "needs_convert_from_webp"
    assert diag.actual == "webp"


def test_detect_extension_mismatch_png_that_is_jpeg(tmp_path):
    p = tmp_path / "lying.png"
    _save_real_jpeg(p)
    diag = _detect(p)
    assert diag.status == "extension_mismatch"
    assert diag.actual == "jpeg"
    assert diag.claimed == "png"


def test_detect_literal_webp_needs_convert(tmp_path):
    p = tmp_path / "real.webp"
    _save_real_webp(p)
    diag = _detect(p)
    assert diag.status == "needs_convert_from_webp"


def test_detect_garbage_unreadable(tmp_path):
    p = tmp_path / "junk.jpg"
    _write_garbage(p)
    diag = _detect(p)
    assert diag.status == "unreadable"


def test_detect_deep_catches_truncated_jpeg(tmp_path):
    """Even with valid JPEG SOI bytes, truncation should be caught by
    deep verify."""
    p = tmp_path / "trunc.jpg"
    _save_real_jpeg(p)
    # Truncate the file to just the SOI marker.
    p.write_bytes(p.read_bytes()[:3])
    # Shallow detect doesn't catch it (header is valid).
    assert _detect(p, deep=False).status == "ok"
    # Deep verify does.
    assert _detect(p, deep=True).status == "unreadable"


# ---- iter_images + scan_directory --------------------------------------

def test_iter_images_recursive(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    _save_real_jpeg(tmp_path / "a.jpg")
    _save_real_png(sub / "b.png")
    _save_real_webp(sub / "c.webp")
    (tmp_path / "ignore.txt").write_text("nope")
    found = sorted(p.name for p in iter_images(tmp_path))
    assert found == ["a.jpg", "b.png", "c.webp"]


def test_scan_directory_returns_diagnoses(tmp_path):
    _save_real_jpeg(tmp_path / "ok.jpg")
    _save_real_webp(tmp_path / "lying.jpg")
    _save_real_webp(tmp_path / "real.webp")
    _write_garbage(tmp_path / "broken.jpg")
    rows = scan_directory(tmp_path, recursive=False)
    by_name = {p.name: d.status for p, d in rows}
    assert by_name == {
        "ok.jpg": "ok",
        "lying.jpg": "needs_convert_from_webp",
        "real.webp": "needs_convert_from_webp",
        "broken.jpg": "unreadable",
    }


# ---- output helpers ----------------------------------------------------

def test_output_mode_rgb_for_rgb_jpeg(tmp_path):
    p = tmp_path / "x.jpg"
    _save_real_jpeg(p)
    with Image.open(p) as img:
        assert _output_mode(img) == "RGB"


def test_output_mode_rgba_when_image_has_alpha(tmp_path):
    p = tmp_path / "x.png"
    _save_real_png(p, alpha=True)
    with Image.open(p) as img:
        assert _output_mode(img) == "RGBA"


def test_preferred_ext_rules():
    assert _preferred_ext("webp", has_alpha=False) == ".jpg"
    assert _preferred_ext("webp", has_alpha=True) == ".png"
    assert _preferred_ext("jpeg", has_alpha=False) == ".jpg"
    assert _preferred_ext("png", has_alpha=False) == ".png"


def test_ensure_unique_no_conflict(tmp_path):
    p = tmp_path / "new.jpg"
    assert _ensure_unique(p, exclude=tmp_path / "other.jpg") == p


def test_ensure_unique_excludes_self(tmp_path):
    p = tmp_path / "self.jpg"
    p.write_bytes(b"x")
    # Excluding the file means we don't "collide" with ourselves.
    assert _ensure_unique(p, exclude=p) == p


def test_ensure_unique_appends_suffix(tmp_path):
    p = tmp_path / "x.jpg"
    p.write_bytes(b"x")
    different = tmp_path / "other.png"
    got = _ensure_unique(p, exclude=different)
    assert got.name == "x_1.jpg"

    # If `_1` is also taken, jump to `_2`.
    (tmp_path / "x_1.jpg").write_bytes(b"y")
    got2 = _ensure_unique(p, exclude=different)
    assert got2.name == "x_2.jpg"


# ---- fix_image ---------------------------------------------------------

def test_fix_image_skips_ok(qapp, tmp_path):
    p = tmp_path / "ok.jpg"
    _save_real_jpeg(p)
    before = p.read_bytes()
    res = fix_image(p)
    assert res.status == "ok_unchanged"
    assert p.read_bytes() == before
    assert res.final_path == p


def test_fix_image_dry_run_does_not_write(tmp_path):
    p = tmp_path / "real.webp"
    _save_real_webp(p)
    before = p.read_bytes()
    res = fix_image(p, dry_run=True)
    assert res.status == "would_fix"
    assert p.exists()
    assert p.read_bytes() == before
    # No new file appeared either.
    assert not (tmp_path / "real.jpg").exists()


def test_fix_image_converts_literal_webp_to_jpg(tmp_path):
    p = tmp_path / "real.webp"
    _save_real_webp(p)
    res = fix_image(p)
    assert res.status == "converted_webp"
    assert res.final_path == tmp_path / "real.jpg"
    assert res.final_path.exists()
    assert not p.exists()
    # Final file is a real JPEG by header.
    head = res.final_path.read_bytes()[:3]
    assert head == b"\xff\xd8\xff"


def test_fix_image_converts_webp_with_alpha_to_png(tmp_path):
    p = tmp_path / "alpha.webp"
    _save_real_webp(p, alpha=True)
    res = fix_image(p)
    assert res.status == "converted_webp"
    assert res.final_path == tmp_path / "alpha.png"
    assert not p.exists()
    head = res.final_path.read_bytes()[:8]
    assert head == b"\x89PNG\r\n\x1a\n"


def test_fix_image_mislabeled_jpg_as_webp(tmp_path):
    """The user-reported case: .jpg extension, WebP content. Should end as
    a real .jpg with JPEG bytes (the project's policy is to standardize on
    .jpg for non-alpha images)."""
    p = tmp_path / "mislabeled.jpg"
    _save_real_webp(p)
    res = fix_image(p)
    # Treated as a webp conversion. Final extension stays .jpg (same as the
    # webp policy when has_alpha=False) — re-encoded in place because the
    # extension already matches the new format.
    assert res.status in ("converted_webp", "reencoded_in_place")
    assert res.final_path == tmp_path / "mislabeled.jpg"
    # File is now actually a JPEG.
    head = res.final_path.read_bytes()[:3]
    assert head == b"\xff\xd8\xff"


def test_fix_image_mislabel_png_that_is_jpeg(tmp_path):
    """A .png file whose content is a JPEG should be renamed to .jpg."""
    p = tmp_path / "lying.png"
    _save_real_jpeg(p)
    res = fix_image(p)
    assert res.status == "renamed"
    assert res.final_path == tmp_path / "lying.jpg"
    assert not p.exists()
    head = res.final_path.read_bytes()[:3]
    assert head == b"\xff\xd8\xff"


def test_fix_image_collision_with_existing_target(tmp_path):
    """Renaming foo.webp to foo.jpg when foo.jpg already exists must NOT
    overwrite the existing foo.jpg."""
    webp = tmp_path / "foo.webp"
    _save_real_webp(webp)
    # An UNRELATED jpg already lives at the same stem.
    existing_jpg = tmp_path / "foo.jpg"
    existing_jpg.write_bytes(b"\xff\xd8\xff" + b"\x00" * 100)  # garbage JPEG
    existing_jpg_before = existing_jpg.read_bytes()

    res = fix_image(webp)
    assert res.status == "converted_webp"
    assert res.final_path.name == "foo_1.jpg"
    # Original foo.jpg untouched.
    assert existing_jpg.exists()
    assert existing_jpg.read_bytes() == existing_jpg_before
    # Original webp deleted.
    assert not webp.exists()


def test_fix_image_garbage_is_clean_failure(tmp_path):
    p = tmp_path / "junk.png"
    _write_garbage(p)
    res = fix_image(p)
    assert res.status == "failed"
    # PIL's "cannot identify image file" or our own "unknown image format"
    # are both acceptable — they all say "we couldn't decode this".
    assert res.reason  # non-empty
    # Original untouched.
    assert p.exists()


def test_fix_image_atomic_save_no_tmp_leftover(tmp_path):
    """After a successful fix, no `.tmp` file remains."""
    p = tmp_path / "x.webp"
    _save_real_webp(p)
    fix_image(p)
    leftovers = [f.name for f in tmp_path.iterdir() if f.name.endswith(".tmp")]
    assert leftovers == []


def test_fix_image_exif_orientation_is_baked_in(tmp_path):
    """An image with EXIF orientation=6 (CW 90°) should end up rotated in
    the saved pixel matrix so downstream readers that ignore EXIF still
    get the right orientation.

    Uses a large enough image with solid color blocks that JPEG
    quantization doesn't push the assertion past a tolerance.
    """
    # 64x32 image — top half RED, bottom half BLACK. EXIF orientation=6
    # rotates the displayed image 90° CW, which means after baking:
    # the LEFT half is RED, the RIGHT half is BLACK, and the dimensions
    # swap to 32x64.
    p2 = tmp_path / "rotated.png"
    src = Image.new("RGB", (64, 32), (0, 0, 0))
    for y in range(16):
        for x in range(64):
            src.putpixel((x, y), (255, 0, 0))
    exif = Image.Exif()
    exif[274] = 6  # Orientation tag
    buf = io.BytesIO()
    src.save(buf, format="JPEG", quality=95, exif=exif.tobytes())
    p2.write_bytes(buf.getvalue())

    res = fix_image(p2)
    assert res.status == "renamed"  # png → jpg

    with Image.open(res.final_path) as fixed:
        fixed = fixed.convert("RGB")
        # Dimensions swapped: was 64x32, now 32x64. That alone proves the
        # EXIF rotation was baked into pixels (without exif_transpose we'd
        # still have 64x32).
        assert fixed.size == (32, 64)
        # And the EXIF tag is gone from the rewritten file (otherwise we'd
        # double-rotate on the next load).
        assert fixed.getexif().get(274) in (None, 1), (
            "EXIF orientation tag must be cleared or 1 after baking"
        )
