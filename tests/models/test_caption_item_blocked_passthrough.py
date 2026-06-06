"""CaptionItem blocked-passthrough list + move_autotag_to_blocked +
accept-for-image flow."""
from pathlib import Path

from PIL import Image

from src.models.caption_item import CaptionItem


def _make_item(tmp_path: Path) -> CaptionItem:
    p = tmp_path / "img.png"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(p)
    return CaptionItem(p, "sub")


def test_set_and_read_blocked_passthrough(qapp, tmp_path):
    ci = _make_item(tmp_path)
    ci.set_blocked_passthrough_autotags([
        ("long_hair", 0.4, "long hair"),
        ("long_hair", 0.9, "long hair"),
        ("blue_eyes", 0.7, "blue eyes"),
    ])
    # Sorted DESC by conf.
    out = ci.blocked_passthrough_autotags
    assert [c for _, c, _ in out] == [0.9, 0.7, 0.4]


def test_has_blocked_matches_raw_or_canonical(qapp, tmp_path):
    ci = _make_item(tmp_path)
    ci.set_blocked_passthrough_autotags([("long_hair", 0.9, "long hair")])
    assert ci.has_blocked_passthrough("long_hair")
    assert ci.has_blocked_passthrough("LONG HAIR")
    assert not ci.has_blocked_passthrough("short_hair")


def test_remove_blocked_matches_raw_or_canonical(qapp, tmp_path):
    ci = _make_item(tmp_path)
    ci.set_blocked_passthrough_autotags([("long_hair", 0.9, "long hair")])
    assert ci.remove_blocked_passthrough("long hair") is True
    assert ci.blocked_passthrough_autotags == []
    assert ci.remove_blocked_passthrough("long hair") is False


def test_move_autotag_to_blocked_moves_and_persists(qapp, tmp_path):
    ci = _make_item(tmp_path)
    # Seed _autotag_tags via replace_autotag_section (the production path).
    ci.replace_autotag_section(
        matched_with_conf=[("long hair", 0.92), ("blue eyes", 0.8)],
        unmatched_with_conf=[],
    )
    assert [n for n, _ in ci.autotag_tags] == ["long hair", "blue eyes"]

    moved = ci.move_autotag_to_blocked("long hair")
    assert moved == ("long hair", 0.92)
    # No longer a matched autotag.
    assert [n for n, _ in ci.autotag_tags] == ["blue eyes"]
    # Now in blocked.
    blocked = ci.blocked_passthrough_autotags
    assert len(blocked) == 1
    assert blocked[0][2] == "long hair"

    # .txt no longer contains "long hair".
    on_disk = ci.caption_path.read_text(encoding="utf-8")
    assert "long hair" not in on_disk
    assert "blue eyes" in on_disk


def test_move_autotag_to_blocked_noop_when_not_matched(qapp, tmp_path):
    ci = _make_item(tmp_path)
    ci.replace_autotag_section(
        matched_with_conf=[("blue eyes", 0.8)],
        unmatched_with_conf=[],
    )
    assert ci.move_autotag_to_blocked("long hair") is None


def test_move_autotag_to_blocked_leaves_user_tags(qapp, tmp_path):
    ci = _make_item(tmp_path)
    ci.add_tag("long hair")  # user-typed
    ci.replace_autotag_section(
        matched_with_conf=[("blue eyes", 0.8)],
        unmatched_with_conf=[],
    )
    # User had "long hair" manually; block shouldn't touch it.
    moved = ci.move_autotag_to_blocked("long hair")
    assert moved is None
    assert "long hair" in [t.lower() for t in ci.user_tags]


def test_accept_blocked_moves_to_user_tags_and_clears_blocked(qapp, tmp_path):
    ci = _make_item(tmp_path)
    ci.set_blocked_passthrough_autotags([("long_hair", 0.9, "long hair")])
    ok = ci.accept_blocked_passthrough_to_user_tag("long hair")
    assert ok
    assert ci.blocked_passthrough_autotags == []
    assert "long hair" in [t.lower() for t in ci.user_tags]


def test_replace_autotag_skips_blocked_if_already_user_tag(qapp, tmp_path):
    ci = _make_item(tmp_path)
    ci.add_tag("long hair")
    # New tagger run reports it as blocked-passthrough; should NOT add a
    # redundant blocked row when the user already has it.
    ci.replace_autotag_section(
        matched_with_conf=[],
        unmatched_with_conf=[],
        blocked_passthrough_with_conf=[("long_hair", 0.9, "long hair")],
    )
    assert ci.blocked_passthrough_autotags == []
