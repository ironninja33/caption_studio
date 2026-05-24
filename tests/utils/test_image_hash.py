"""Phase 1 image_hash utility tests."""
from src.utils.image_hash import image_hash, CHUNK


def test_stable_across_reads(tmp_path):
    p = tmp_path / "img.png"
    p.write_bytes(b"hello" * 1000)
    h1 = image_hash(p)
    h2 = image_hash(p)
    assert h1 == h2


def test_changes_on_prefix_mutation(tmp_path):
    p = tmp_path / "img.png"
    p.write_bytes(b"hello" * 1000)
    h1 = image_hash(p)
    # Mutate first byte (inside the hashed prefix).
    contents = p.read_bytes()
    p.write_bytes(b"X" + contents[1:])
    assert image_hash(p) != h1


def test_changes_on_size_change(tmp_path):
    p = tmp_path / "img.png"
    p.write_bytes(b"a")
    h1 = image_hash(p)
    p.write_bytes(b"aa")
    assert image_hash(p) != h1


def test_rename_does_not_change_hash(tmp_path):
    p = tmp_path / "img.png"
    p.write_bytes(b"content" * 100)
    h1 = image_hash(p)
    p2 = tmp_path / "renamed.png"
    p.rename(p2)
    assert image_hash(p2) == h1


def test_mutation_beyond_prefix_with_same_size_not_detected(tmp_path):
    """This is the documented limitation: it's not a perceptual or
    cryptographic hash — only an identity-with-low-collision marker."""
    p = tmp_path / "img.png"
    p.write_bytes(b"a" * (CHUNK + 1024))
    h1 = image_hash(p)
    data = bytearray(p.read_bytes())
    # Change a byte beyond the hashed prefix, preserve size.
    data[CHUNK + 500] = ord("Z")
    p.write_bytes(bytes(data))
    assert image_hash(p) == h1
