"""xxh64-based image identification hash.

Goal: identify "is this the same image I saw before" across moves and renames.
This is NOT a cryptographic check and NOT a perceptual hash — a mutation
beyond the first 64 KiB that preserves file size will collide.
"""
from __future__ import annotations

from pathlib import Path

import xxhash

CHUNK = 64 * 1024  # 64 KiB


def image_hash(path: Path | str) -> str:
    """Return a stable 16-hex-char identifier for the file at `path`.

    Hashes the first 64 KiB of file contents joined with the file size.
    """
    p = Path(path)
    size = p.stat().st_size
    h = xxhash.xxh64()
    with p.open("rb") as f:
        chunk = f.read(CHUNK)
        h.update(chunk)
    h.update(b":")
    h.update(str(size).encode("ascii"))
    return h.hexdigest()
