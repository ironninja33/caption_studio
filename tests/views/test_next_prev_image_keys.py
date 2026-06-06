"""`X` (next) / `Z` (previous) advance the active thumbnail when focus
is in the thumbnail list or the caption pane's tag list. Suppressed
when more than one (or zero) thumbnails are selected. Ctrl+X / Ctrl+Z
fall through. The caption pane emits `advance_image_requested(±1)`
which the controller forwards to `ThumbnailPane.advance_if_single_selected`.
Z and X are adjacent on the keyboard so the user can drive navigation
one-handed alongside A/D/W."""
from pathlib import Path

from PIL import Image
from PyQt6.QtCore import QCoreApplication, QEvent, Qt
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import QListWidgetItem

from src.models.caption_item import CaptionItem
from src.views.manual.caption_pane import (
    CaptionPane, ROLE_STATE, ROLE_TAG_TEXT,
)
from src.views.manual.thumbnail_pane import ThumbnailPane


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _items(tmp_path: Path, n: int) -> list[CaptionItem]:
    out = []
    for i in range(n):
        p = tmp_path / f"img{i}.jpg"
        Image.new("RGB", (8, 8), (i * 30, 100, 200)).save(p, format="JPEG")
        out.append(CaptionItem(p, "sub"))
    return out


def _key_event(key, *, modifier=Qt.KeyboardModifier.NoModifier, text=""):
    return QKeyEvent(QEvent.Type.KeyPress, key, modifier, text)


def _select_rows(pane: ThumbnailPane, rows: list[int]) -> None:
    sm = pane.list_view.selectionModel()
    sm.clear()
    for row in rows:
        sm.select(
            pane._model.index(row, 0),
            sm.SelectionFlag.Select,
        )
    if rows:
        sm.setCurrentIndex(
            pane._model.index(rows[0], 0),
            sm.SelectionFlag.NoUpdate,
        )


# ---------------------------------------------------------------------------
# ThumbnailPane — X/Z native handling
# ---------------------------------------------------------------------------

def test_x_advances_when_single_selected(qapp, tmp_path):
    pane = ThumbnailPane()
    pane.set_items(_items(tmp_path, 5))
    _select_rows(pane, [2])

    handled = pane.eventFilter(pane.list_view, _key_event(Qt.Key.Key_X, text="x"))
    qapp.processEvents()

    assert handled is True
    assert pane.list_view.currentIndex().row() == 3


def test_z_advances_when_single_selected(qapp, tmp_path):
    pane = ThumbnailPane()
    pane.set_items(_items(tmp_path, 5))
    _select_rows(pane, [2])

    handled = pane.eventFilter(pane.list_view, _key_event(Qt.Key.Key_Z, text="z"))
    qapp.processEvents()

    assert handled is True
    assert pane.list_view.currentIndex().row() == 1


def test_x_clamps_at_bottom(qapp, tmp_path):
    pane = ThumbnailPane()
    pane.set_items(_items(tmp_path, 3))
    _select_rows(pane, [2])

    pane.eventFilter(pane.list_view, _key_event(Qt.Key.Key_X, text="x"))
    qapp.processEvents()

    assert pane.list_view.currentIndex().row() == 2


def test_z_clamps_at_top(qapp, tmp_path):
    pane = ThumbnailPane()
    pane.set_items(_items(tmp_path, 3))
    _select_rows(pane, [0])

    pane.eventFilter(pane.list_view, _key_event(Qt.Key.Key_Z, text="z"))
    qapp.processEvents()

    assert pane.list_view.currentIndex().row() == 0


def test_x_suppressed_on_multi_select(qapp, tmp_path):
    pane = ThumbnailPane()
    pane.set_items(_items(tmp_path, 5))
    _select_rows(pane, [1, 2])
    starting_current = pane.list_view.currentIndex().row()

    handled = pane.eventFilter(pane.list_view, _key_event(Qt.Key.Key_X, text="x"))
    qapp.processEvents()

    # Still consumed (so QListView's keyboard-search doesn't fire), but
    # the active row didn't move.
    assert handled is True
    assert pane.list_view.currentIndex().row() == starting_current
    # Multi-select preserved.
    assert len(pane.get_selected_indices()) == 2


def test_x_suppressed_on_zero_select(qapp, tmp_path):
    pane = ThumbnailPane()
    pane.set_items(_items(tmp_path, 5))
    _select_rows(pane, [])

    pane.eventFilter(pane.list_view, _key_event(Qt.Key.Key_X, text="x"))
    qapp.processEvents()

    assert pane.list_view.currentIndex().row() == -1
    assert pane.get_selected_indices() == []


def test_ctrl_x_falls_through(qapp, tmp_path):
    pane = ThumbnailPane()
    pane.set_items(_items(tmp_path, 5))
    _select_rows(pane, [2])

    handled = pane.eventFilter(pane.list_view, _key_event(
        Qt.Key.Key_X, modifier=Qt.KeyboardModifier.ControlModifier, text="x",
    ))

    assert handled is False
    assert pane.list_view.currentIndex().row() == 2


def test_letter_keys_bypass_qlistview_keyboard_search(qapp, tmp_path):
    """Regression: QListView's keyboard-search would otherwise consume
    X/Z. Drives the full filter pipeline via QCoreApplication.sendEvent
    and checks the active row moves to (+1)."""
    pane = ThumbnailPane()
    pane.set_items(_items(tmp_path, 4))
    _select_rows(pane, [1])
    QCoreApplication.sendEvent(pane.list_view, _key_event(Qt.Key.Key_X, text="x"))
    qapp.processEvents()
    assert pane.list_view.currentIndex().row() == 2


# ---------------------------------------------------------------------------
# CaptionPane — X/Z from the tag list
# ---------------------------------------------------------------------------

def _seed_tag_row(pane: CaptionPane, *, state="manual", tag_text="cat"):
    item = QListWidgetItem(tag_text)
    item.setData(ROLE_STATE, state)
    item.setData(ROLE_TAG_TEXT, tag_text)
    pane.tag_list.addItem(item)


def test_tag_list_x_emits_advance_plus_one(qapp):
    pane = CaptionPane()
    _seed_tag_row(pane)
    captured: list[int] = []
    pane.advance_image_requested.connect(lambda d: captured.append(d))

    handled = pane.eventFilter(pane.tag_list, _key_event(Qt.Key.Key_X, text="x"))

    assert handled is True
    assert captured == [+1]


def test_tag_list_z_emits_advance_minus_one(qapp):
    pane = CaptionPane()
    _seed_tag_row(pane)
    captured: list[int] = []
    pane.advance_image_requested.connect(lambda d: captured.append(d))

    handled = pane.eventFilter(pane.tag_list, _key_event(Qt.Key.Key_Z, text="z"))

    assert handled is True
    assert captured == [-1]


def test_tag_list_ctrl_x_does_not_emit(qapp):
    pane = CaptionPane()
    _seed_tag_row(pane)
    captured: list[int] = []
    pane.advance_image_requested.connect(lambda d: captured.append(d))

    handled = pane.eventFilter(pane.tag_list, _key_event(
        Qt.Key.Key_X, modifier=Qt.KeyboardModifier.ControlModifier, text="x",
    ))

    assert handled is False
    assert captured == []


# ---------------------------------------------------------------------------
# Cross-pane: X/Z from tag list advances the thumbnail (controller wiring).
# ---------------------------------------------------------------------------

def test_tag_list_x_advances_thumbnail_via_controller_wiring(qapp, tmp_path):
    """Mimic the controller wiring: caption_pane.advance_image_requested
    → thumbnail_pane.advance_if_single_selected. Pressing X on the tag
    list should move the thumbnail active row by +1 when the thumbnail
    selection is exactly one."""
    cap = CaptionPane()
    _seed_tag_row(cap)
    thumb = ThumbnailPane()
    thumb.set_items(_items(tmp_path, 5))
    _select_rows(thumb, [2])
    cap.advance_image_requested.connect(thumb.advance_if_single_selected)

    cap.eventFilter(cap.tag_list, _key_event(Qt.Key.Key_X, text="x"))
    qapp.processEvents()

    assert thumb.list_view.currentIndex().row() == 3


def test_tag_list_x_no_advance_when_thumbnail_multi_selected(qapp, tmp_path):
    cap = CaptionPane()
    _seed_tag_row(cap)
    thumb = ThumbnailPane()
    thumb.set_items(_items(tmp_path, 5))
    _select_rows(thumb, [1, 2])
    cap.advance_image_requested.connect(thumb.advance_if_single_selected)
    starting_current = thumb.list_view.currentIndex().row()

    cap.eventFilter(cap.tag_list, _key_event(Qt.Key.Key_X, text="x"))
    qapp.processEvents()

    assert thumb.list_view.currentIndex().row() == starting_current
    assert len(thumb.get_selected_indices()) == 2
