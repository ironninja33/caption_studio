"""Detect and repair images whose extension disagrees with their actual
container, plus convert real WebP files into JPG/PNG so downstream training
pipelines that dispatch by extension can decode them.

Designed for tiered cheapest-first detection:

- Tier 1 (`_sniff_format`): 32-byte magic-byte lookup. Microseconds per
  file. Handles ≥99 % of cases.
- Tier 2 (`PIL.Image.open` + `verify()`): only invoked when the magic
  bytes don't match the small known-format table. Milliseconds per file.
- Tier 3 (full decode + re-encode): only inside `fix_image` after we
  know a rewrite is required. Animated formats decode just the first
  frame.

Public surface:
    _detect(path) -> ImageDiagnosis
    fix_image(path, *, dry_run=False) -> FixResult
    scan_directory(root, recursive=True, deep_verify=False)
        -> list[tuple[Path, ImageDiagnosis]]
    iter_images(root, recursive=True) -> Iterator[Path]
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Literal, Optional

from PIL import Image, ImageOps

from src.utils.config import IMAGE_EXTENSIONS


log = logging.getLogger(__name__)


# ----- Magic byte table --------------------------------------------------

_MAGIC: list[tuple[bytes, str]] = [
    (b"\xff\xd8\xff", "jpeg"),
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"GIF87a", "gif"),
    (b"GIF89a", "gif"),
    (b"BM", "bmp"),
    (b"II*\x00", "tiff"),
    (b"MM\x00*", "tiff"),
]

# Canonical preferred extension per actual format (when we need to rename).
_PREFERRED_EXT_NO_ALPHA: dict[str, str] = {
    "jpeg": ".jpg",
    "png": ".png",
    "gif": ".gif",
    "bmp": ".bmp",
    "tiff": ".tiff",
    "webp": ".jpg",  # policy: convert WebP to JPG when no alpha
}
_PREFERRED_EXT_ALPHA: dict[str, str] = {
    "jpeg": ".jpg",  # JPEG doesn't carry alpha — already lost upstream
    "png": ".png",
    "gif": ".gif",
    "bmp": ".bmp",
    "tiff": ".tiff",
    "webp": ".png",  # policy: convert WebP with alpha to PNG
}

# Map a file extension back to its expected format (lowercase, no dot).
_EXT_TO_FORMAT: dict[str, str] = {
    ".jpg": "jpeg",
    ".jpeg": "jpeg",
    ".jpe": "jpeg",
    ".png": "png",
    ".gif": "gif",
    ".bmp": "bmp",
    ".tif": "tiff",
    ".tiff": "tiff",
    ".webp": "webp",
}


# ----- Data classes ------------------------------------------------------

DiagStatus = Literal[
    "ok",
    "extension_mismatch",
    "needs_convert_from_webp",
    "unreadable",
]


@dataclass(frozen=True)
class ImageDiagnosis:
    status: DiagStatus
    actual: Optional[str] = None  # 'jpeg' | 'png' | ...
    claimed: Optional[str] = None
    reason: str = ""


FixStatus = Literal[
    "ok_unchanged",
    "reencoded_in_place",
    "renamed",
    "converted_webp",
    "would_fix",      # dry-run only
    "failed",
]


@dataclass
class FixResult:
    original_path: Path
    final_path: Path
    status: FixStatus
    reason: str = ""
    # Populated when the file was actually rewritten and we know the new
    # hash so DB-sync can re-key existing rows.
    old_image_hash: Optional[str] = None
    new_image_hash: Optional[str] = None


# ----- Tier 1: magic-byte sniff -----------------------------------------

def _sniff_format(head: bytes) -> Optional[str]:
    """Return a lowercase format name for the given header bytes, or None
    if the signature is outside the small known table.
    """
    # WebP first because it shares "RIFF" with WAV/etc. — check both
    # boundaries.
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    for prefix, name in _MAGIC:
        if head.startswith(prefix):
            return name
    return None


def _format_from_extension(path: Path) -> Optional[str]:
    return _EXT_TO_FORMAT.get(path.suffix.lower())


# ----- Tier 2 + diagnosis -----------------------------------------------

def _detect(path: Path, *, deep: bool = False) -> ImageDiagnosis:
    """Header-only diagnosis. No pixel decode unless `deep=True`.

    `deep=True` runs PIL `verify()` on every file (catches truncated /
    CRC-bad images whose header looks valid). Off by default — only the
    optional "Deep verify" checkbox in the dialog turns it on.
    """
    try:
        with open(path, "rb") as f:
            head = f.read(32)
    except OSError as e:
        return ImageDiagnosis(status="unreadable", reason=str(e))

    actual = _sniff_format(head)
    claimed = _format_from_extension(path)

    if actual is None:
        try:
            with Image.open(path) as img:
                img.verify()
                actual = (img.format or "").lower() or None
        except Exception as e:
            return ImageDiagnosis(status="unreadable", reason=str(e))
        if actual is None:
            return ImageDiagnosis(
                status="unreadable", reason="unknown image format",
            )
    elif deep:
        # Confirm the file is actually decodable, not just well-headered.
        try:
            with Image.open(path) as img:
                img.verify()
        except Exception as e:
            return ImageDiagnosis(
                status="unreadable", actual=actual, claimed=claimed,
                reason=f"verify failed: {e}",
            )

    if actual == "webp":
        return ImageDiagnosis(
            status="needs_convert_from_webp", actual=actual, claimed=claimed,
        )
    if actual != claimed:
        return ImageDiagnosis(
            status="extension_mismatch", actual=actual, claimed=claimed,
        )
    return ImageDiagnosis(status="ok", actual=actual, claimed=claimed)


# ----- Iteration helpers -------------------------------------------------

# Extensions we scan. Always include `.webp` so literal webp files get
# picked up even if they're not in the captioner's normal IMAGE_EXTENSIONS.
def _scannable_extensions() -> set[str]:
    return {e.lower() for e in IMAGE_EXTENSIONS} | {".webp"}


def iter_images(root: Path, *, recursive: bool = True) -> Iterator[Path]:
    """Yield every image-like file under `root`."""
    if not root.is_dir():
        return
    exts = _scannable_extensions()
    if recursive:
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in exts:
                yield p
    else:
        for p in root.iterdir():
            if p.is_file() and p.suffix.lower() in exts:
                yield p


def scan_directory(
    root: Path, *, recursive: bool = True, deep_verify: bool = False,
) -> list[tuple[Path, ImageDiagnosis]]:
    """Diagnose every image under `root`. Returns full list (including OK
    entries) so callers can compute totals; filter to non-OK as needed."""
    out: list[tuple[Path, ImageDiagnosis]] = []
    for path in iter_images(root, recursive=recursive):
        out.append((path, _detect(path, deep=deep_verify)))
    return out


# ----- Output mode + path helpers ---------------------------------------

def _output_mode(img: Image.Image) -> str:
    """Return 'RGBA' if the image carries alpha or palette transparency,
    'RGB' otherwise."""
    if img.mode in ("RGBA", "LA"):
        return "RGBA"
    if img.mode == "P" and "transparency" in img.info:
        return "RGBA"
    return "RGB"


def _preferred_ext(format_name: str, has_alpha: bool) -> str:
    table = _PREFERRED_EXT_ALPHA if has_alpha else _PREFERRED_EXT_NO_ALPHA
    return table.get(format_name, ".jpg")


_COLLISION_SUFFIX = re.compile(r"_(\d+)$")


def _ensure_unique(target: Path, exclude: Path) -> Path:
    """If `target` already exists and isn't `exclude`, append `_1`/`_2`/…
    to the stem until we find a free slot."""
    if not target.exists() or target.resolve() == exclude.resolve():
        return target
    stem = target.stem
    suffix = target.suffix
    parent = target.parent
    n = 1
    while True:
        candidate = parent / f"{stem}_{n}{suffix}"
        if not candidate.exists():
            return candidate
        n += 1


def _save_atomic(img: Image.Image, path: Path, has_alpha: bool) -> None:
    """Write to `path.tmp` then `os.replace` so a crash mid-save can't
    leave a half-written file at the destination."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        if has_alpha:
            img.save(tmp, format="PNG", optimize=True)
        else:
            img.save(
                tmp, format="JPEG",
                quality=95, optimize=True, progressive=True, subsampling=0,
            )
        os.replace(tmp, path)
    except Exception:
        # Best-effort cleanup of the partial file.
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


# ----- The fix --------------------------------------------------------

def fix_image(path: Path, *, dry_run: bool = False) -> FixResult:
    """Diagnose `path` and, when needed, rewrite it (in place or with a
    new extension) so the bytes match a strict-extension reader's
    expectations.

    Never touches files that are already OK. Returns a FixResult so the
    caller can log per-file outcomes.
    """
    diag = _detect(path)
    if diag.status == "ok":
        return FixResult(path, path, "ok_unchanged")
    if diag.status == "unreadable":
        return FixResult(path, path, "failed", diag.reason)

    if dry_run:
        return FixResult(path, path, "would_fix", reason=diag.status)

    # Tier-3: full decode + re-encode.
    try:
        with Image.open(path) as opened:
            normalized = ImageOps.exif_transpose(opened)
            out_mode = _output_mode(normalized)
            img = normalized.convert(out_mode)
    except Exception as e:
        return FixResult(path, path, "failed", f"decode failed: {e}")

    has_alpha = (img.mode == "RGBA")

    # Decide target path.
    if diag.status == "needs_convert_from_webp":
        # Literal `.webp` OR a misnamed `.jpg` whose content is WebP — same
        # target policy (project standard: convert WebP to JPG / PNG with
        # alpha).
        target_ext = _preferred_ext("webp", has_alpha)
        final_path = path.with_suffix(target_ext)
        delete_original = True
        result_status: FixStatus = "converted_webp"
    elif diag.status == "extension_mismatch":
        actual = diag.actual or ""
        target_ext = _preferred_ext(actual, has_alpha)
        if target_ext.lower() == path.suffix.lower():
            # Extension already lines up with the actual format — just
            # re-encode in place to fix any partial-corruption /
            # weirdness.
            final_path = path
            delete_original = False
            result_status = "reencoded_in_place"
        else:
            final_path = path.with_suffix(target_ext)
            delete_original = True
            result_status = "renamed"
    else:
        # Defensive: shouldn't reach.
        return FixResult(path, path, "ok_unchanged")

    final_path = _ensure_unique(final_path, exclude=path)

    try:
        _save_atomic(img, final_path, has_alpha)
    except Exception as e:
        return FixResult(path, path, "failed", f"save failed: {e}")

    # Hashes for DB-sync. Computed AFTER write so the new hash reflects
    # the on-disk bytes.
    old_hash = _safe_hash(path) if delete_original else None
    new_hash = _safe_hash(final_path)

    if delete_original and final_path.resolve() != path.resolve():
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    return FixResult(
        original_path=path,
        final_path=final_path,
        status=result_status,
        old_image_hash=old_hash,
        new_image_hash=new_hash,
    )


def _safe_hash(path: Path) -> Optional[str]:
    """Best-effort image_hash; returns None if the file is gone."""
    if not path.exists():
        return None
    try:
        from src.utils.image_hash import image_hash
        return image_hash(path)
    except Exception as e:
        log.debug("image_hash failed for %s: %s", path, e)
        return None


# ----- DB sync (used by the worker after a fix) -------------------------

def move_db_record(old_hash: Optional[str], new_hash: Optional[str],
                   new_path: Path) -> None:
    """Re-key the DB rows from the pre-fix image_hash to the post-fix
    image_hash so user-curated tags / captions / unmatched / processing
    state survive the rewrite.

    Safe to call when the DB isn't initialized (best-effort).
    """
    if not old_hash or not new_hash or old_hash == new_hash:
        return
    try:
        from src.db.engine import get_session_factory
        from src.db.schema import (
            ImageRecord, ImageTag, ImageCaptionCurrent, ImageCaptionRevision,
            ImageTagRevision, ImageUnmatchedAutotag, ImageProcessingState,
        )
        from src.repositories import image_record_repo
    except Exception:
        return

    session = get_session_factory()()
    try:
        old_rec = image_record_repo.get_by_hash(session, old_hash)
        if old_rec is None:
            # No prior record → nothing to move. The new file gets a fresh
            # image_record from the normal directory-load reconcile.
            return
        new_rec = image_record_repo.get_by_hash(session, new_hash)
        if new_rec is None:
            new_rec = image_record_repo.upsert(
                session, image_hash=new_hash, path=new_path,
            )
        if new_rec.id == old_rec.id:
            return

        # Re-key every child table to the new image_id.
        for table in (
            ImageTag, ImageCaptionCurrent, ImageCaptionRevision,
            ImageTagRevision, ImageUnmatchedAutotag, ImageProcessingState,
        ):
            session.query(table).filter_by(image_id=old_rec.id).update(
                {"image_id": new_rec.id}, synchronize_session=False,
            )
        session.delete(old_rec)
        session.commit()
    except Exception as e:
        log.debug("move_db_record failed (%s -> %s): %s", old_hash, new_hash, e)
        session.rollback()
    finally:
        session.close()
