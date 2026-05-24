"""ThumbnailListModel packages selected row indices as a JSON MIME payload
under THUMBNAIL_MIME so the subdirectory pane drop target can decode them.
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from PyQt6.QtCore import QModelIndex, Qt

from src.models.caption_item import CaptionItem
from src.views.manual.thumbnail_pane import (
    ThumbnailListModel, ThumbnailPane, THUMBNAIL_MIME,
)


def _make_items(tmp_path: Path, n: int) -> list[CaptionItem]:
    out = []
    for i in range(n):
        p = tmp_path / f"img{i}.jpg"
        Image.new("RGB", (8, 8), (i * 30, 100, 200)).save(p, format="JPEG")
        out.append(CaptionItem(p, "sub"))
    return out


def test_model_advertises_thumbnail_mime(qapp):
    m = ThumbnailListModel()
    assert THUMBNAIL_MIME in m.mimeTypes()


def test_model_advertises_drag_enabled_flag(qapp, tmp_path):
    m = ThumbnailListModel()
    m.set_items(_make_items(tmp_path, 3))
    flags = m.flags(m.index(0, 0))
    assert flags & Qt.ItemFlag.ItemIsDragEnabled


def test_mime_payload_contains_sorted_row_indices(qapp, tmp_path):
    m = ThumbnailListModel()
    m.set_items(_make_items(tmp_path, 5))
    indexes = [m.index(r, 0) for r in (3, 0, 2)]
    md = m.mimeData(indexes)
    assert md.hasFormat(THUMBNAIL_MIME)
    payload = bytes(md.data(THUMBNAIL_MIME)).decode("utf-8")
    rows = json.loads(payload)
    assert rows == [0, 2, 3]


def test_supported_drag_action_is_move_only(qapp):
    m = ThumbnailListModel()
    assert m.supportedDragActions() == Qt.DropAction.MoveAction


def test_pane_has_drag_enabled_dragonly_movemode(qapp):
    pane = ThumbnailPane()
    assert pane.list_view.dragEnabled() is True
    # DragOnly == 1 in Qt6; comparing to the enum is safer than the int.
    from PyQt6.QtWidgets import QAbstractItemView
    assert pane.list_view.dragDropMode() == QAbstractItemView.DragDropMode.DragOnly
    assert pane.list_view.defaultDropAction() == Qt.DropAction.MoveAction
