"""Post-delete cursor follow-through + scroll-to-top on selection change."""
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QKeyEvent

from src.views.manual.caption_pane import CaptionPane


def _press(widget, key):
    widget.keyPressEvent(
        QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier, "")
    )


def test_select_after_delete_picks_next_row(qapp):
    pane = CaptionPane()
    pane.set_tags(["a", "b", "c", "d"])
    # Simulate: deleted row 1. Caller (controller flow) then calls
    # set_tags again with the new list. After that, _select_after_delete
    # should put the cursor on the row at position 1 (which is now 'c').
    pane.set_tags(["a", "c", "d"])
    pane._select_after_delete(1)
    assert pane.tag_list.currentRow() == 1
    assert pane.tag_list.currentItem().text() == "c"


def test_select_after_delete_clamps_to_last(qapp):
    pane = CaptionPane()
    pane.set_tags(["a", "b"])
    pane._select_after_delete(2)  # deleted past end
    assert pane.tag_list.currentRow() == 1


def test_select_after_delete_no_op_on_empty(qapp):
    pane = CaptionPane()
    pane.set_tags([])
    pane._select_after_delete(0)
    assert pane.tag_list.currentRow() == -1


def test_select_after_delete_skips_unmatched_rows(qapp):
    """If the only remaining rows after a delete are unmatched (red), we
    don't want to land the cursor on one — they have their own
    interaction model."""
    pane = CaptionPane()
    pane.set_tags(["keeper"], unmatched=[("raw1", 0.9)])
    # Two rows total: row 0 = 'keeper' (canonical), row 1 = unmatched.
    # Simulate deleted row 0 → list re-rendered with just the unmatched.
    pane.set_tags([], unmatched=[("raw1", 0.9)])
    pane._select_after_delete(0)
    # No canonical row left → no selection (we don't land on unmatched).
    assert pane.tag_list.currentRow() == -1


def test_scroll_tag_list_to_top(qapp):
    pane = CaptionPane()
    pane.set_tags([f"tag_{i}" for i in range(50)])
    pane.tag_list.setCurrentRow(40)
    assert pane.tag_list.currentRow() == 40
    pane.scroll_tag_list_to_top()
    assert pane.tag_list.currentRow() == -1
