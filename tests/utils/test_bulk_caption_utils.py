"""Phase 5 caption_utils in-place behavior."""
from pathlib import Path

from src.utils import caption_utils


def test_copy_image_noop_when_same_path(tmp_path):
    """When output == input root, copy_image must not raise SameFileError."""
    sub = tmp_path / "concept"
    sub.mkdir()
    img = sub / "x.png"
    img.write_bytes(b"original")
    metadata = {"original_path": str(img), "concept_name": "concept"}
    # output_root = parent of `sub`, so the destination resolves to img itself.
    caption_utils.copy_image(metadata, str(tmp_path))
    assert img.read_bytes() == b"original"


def test_save_caption_atomic_in_place(tmp_path):
    """save_caption writes through `.tmp` + os.replace for atomicity."""
    sub = tmp_path / "concept"
    sub.mkdir()
    img = sub / "x.png"
    img.write_bytes(b"")
    existing_txt = sub / "x.txt"
    existing_txt.write_text("tag1, tag2", encoding="utf-8")

    metadata = {"original_path": str(img), "concept_name": "concept"}
    caption_utils.save_caption(metadata, "A generated caption.", str(tmp_path),
                               merge_captions=True)

    # No leftover `.tmp` file.
    assert not (sub / "x.txt.tmp").exists()
    # Tags preserved; caption appended.
    text = existing_txt.read_text(encoding="utf-8")
    assert text.startswith("tag1, tag2,")
    assert text.endswith("A generated caption.")
