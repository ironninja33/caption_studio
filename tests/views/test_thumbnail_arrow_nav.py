"""ThumbnailPane Up/Down arrow keyboard navigation."""
from pathlib import Path

from PIL import Image
from PyQt6.QtCore import Qt

from src.models.caption_item import CaptionItem
from src.views.manual.thumbnail_pane import ThumbnailPane


def _items(tmp_path: Path, n: int) -> list[CaptionItem]:
    out = []
    for i in range(n):
        p = tmp_path / f"img{i}.jpg"
        Image.new("RGB", (8, 8), (i * 30, 100, 200)).save(p, format="JPEG")
        out.append(CaptionItem(p, "sub"))
    return out


def test_down_moves_to_next_index(qapp, tmp_path):
    pane = ThumbnailPane()
    pane.set_items(_items(tmp_path, 5))
    pane._move_selection(+1)
    qapp.processEvents()
    assert pane.list_view.currentIndex().row() == 0
    pane._move_selection(+1)
    qapp.processEvents()
    assert pane.list_view.currentIndex().row() == 1


def test_up_moves_to_previous(qapp, tmp_path):
    pane = ThumbnailPane()
    pane.set_items(_items(tmp_path, 5))
    pane._move_selection(+1)
    pane._move_selection(+1)
    qapp.processEvents()
    assert pane.list_view.currentIndex().row() == 1
    pane._move_selection(-1)
    qapp.processEvents()
    assert pane.list_view.currentIndex().row() == 0


def test_clamps_at_top(qapp, tmp_path):
    pane = ThumbnailPane()
    pane.set_items(_items(tmp_path, 3))
    pane._move_selection(-1)
    qapp.processEvents()
    assert pane.list_view.currentIndex().row() == 0


def test_clamps_at_bottom(qapp, tmp_path):
    pane = ThumbnailPane()
    pane.set_items(_items(tmp_path, 3))
    # Send a lot of Downs.
    for _ in range(10):
        pane._move_selection(+1)
    qapp.processEvents()
    assert pane.list_view.currentIndex().row() == 2


def test_no_op_on_empty_list(qapp):
    pane = ThumbnailPane()
    pane.set_items([])
    pane._move_selection(+1)
    qapp.processEvents()
    assert pane.list_view.currentIndex().row() == -1


def test_arrow_keys_emit_selection_changed(qapp, tmp_path):
    pane = ThumbnailPane()
    pane.set_items(_items(tmp_path, 3))
    captured: list = []
    pane.selection_changed.connect(lambda idxs: captured.append(list(idxs)))
    pane._move_selection(+1)
    qapp.processEvents()
    pane._move_selection(+1)
    qapp.processEvents()
    # Selection should have changed at least twice.
    assert len(captured) >= 2
    assert captured[-1] == [1]
