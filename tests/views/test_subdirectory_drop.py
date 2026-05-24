"""SubdirectoryPane drop target tests.

We test the drop *decoding* and *signal emission* paths directly rather
than synthesizing QDropEvent objects — synthetic drag/drop events
segfault under PyQt6's offscreen QPA platform. The QDropEvent override
itself is a thin wrapper around `decode_thumbnail_payload` and
`_handle_thumbnail_drop`, which are exercised here.
"""
from __future__ import annotations

import json

from src.views.manual.subdirectory_pane import SubdirectoryPane, _DropList


def test_pane_has_accept_drops_enabled(qapp):
    pane = SubdirectoryPane()
    assert pane.dir_list.acceptDrops() is True


def test_decode_valid_payload(qapp):
    rows = _DropList.decode_thumbnail_payload(
        json.dumps([0, 2, 5]).encode("utf-8")
    )
    assert rows == [0, 2, 5]


def test_decode_rejects_non_list(qapp):
    assert _DropList.decode_thumbnail_payload(b'"hello"') is None
    assert _DropList.decode_thumbnail_payload(b"42") is None


def test_decode_rejects_malformed_json(qapp):
    assert _DropList.decode_thumbnail_payload(b"not json") is None
    assert _DropList.decode_thumbnail_payload(b"\xff\xfe") is None


def test_decode_rejects_non_int_entries(qapp):
    assert _DropList.decode_thumbnail_payload(b'[1, "x", 3]') is None


def test_handle_drop_emits_with_canonical_name(qapp):
    """When a row has the canonical name in UserRole, the signal must
    carry that name, not the display text 'name  (N)'."""
    pane = SubdirectoryPane()
    pane.set_subdirectories(["alpha", "beta", "gamma"])
    pane.set_subdir_counts({"alpha": 4, "beta": 12, "gamma": 0})
    target_item = pane.dir_list.item(1)  # "beta" with display "beta  (12)"

    captured: list = []
    pane.images_dropped.connect(
        lambda name, rows: captured.append((name, list(rows)))
    )

    ok = pane.dir_list._handle_thumbnail_drop(
        target_item, json.dumps([3, 7, 1]).encode("utf-8"),
    )
    assert ok is True
    assert captured == [("beta", [3, 7, 1])]


def test_handle_drop_returns_false_on_bad_payload(qapp):
    pane = SubdirectoryPane()
    pane.set_subdirectories(["alpha"])
    target_item = pane.dir_list.item(0)

    captured: list = []
    pane.images_dropped.connect(
        lambda name, rows: captured.append((name, list(rows)))
    )

    ok = pane.dir_list._handle_thumbnail_drop(target_item, b"garbage")
    assert ok is False
    assert captured == []


def test_pane_re_emits_droplist_signal(qapp):
    """SubdirectoryPane.images_dropped must be wired to forward from the
    inner _DropList's same-named signal."""
    pane = SubdirectoryPane()
    pane.set_subdirectories(["a"])

    captured: list = []
    pane.images_dropped.connect(
        lambda name, rows: captured.append((name, list(rows)))
    )

    pane.dir_list.images_dropped.emit("a", [42])
    assert captured == [("a", [42])]


def test_drop_hover_sets_and_clears_background(qapp):
    """During drag-over, the hovered row gets the DROP_HOVER_BRUSH; when
    the hover moves to another row, the old one is restored; clearing
    (None) restores fully."""
    pane = SubdirectoryPane()
    pane.set_subdirectories(["a", "b", "c"])
    dl = pane.dir_list

    # Hover row 1.
    dl._set_drop_hover(1)
    assert dl.item(1).background() == _DropList.DROP_HOVER_BRUSH
    # Row 0 untouched.
    assert dl.item(0).background() != _DropList.DROP_HOVER_BRUSH

    # Move to row 2: row 1 reverts, row 2 gets the brush.
    dl._set_drop_hover(2)
    assert dl.item(1).background() != _DropList.DROP_HOVER_BRUSH
    assert dl.item(2).background() == _DropList.DROP_HOVER_BRUSH

    # Clear: row 2 reverts.
    dl._set_drop_hover(None)
    assert dl.item(2).background() != _DropList.DROP_HOVER_BRUSH


def test_drop_hover_out_of_range_is_safe(qapp):
    pane = SubdirectoryPane()
    pane.set_subdirectories(["only"])
    dl = pane.dir_list
    dl._set_drop_hover(99)  # silently clamped to None
    assert dl._drop_hover_row is None
    dl._set_drop_hover(-3)
    assert dl._drop_hover_row is None
