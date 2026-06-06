"""Cross-pane arrow navigation:

  Right in the thumbnail list → focus_tag_list_requested signal.
  Left in the caption pane's tag list → focus_thumbnail_pane_requested.

The signal-only contract lets the manual controller wire the actual
`setFocus()` call so the two view widgets don't need direct references
to each other.
"""
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QKeyEvent

from src.views.manual.thumbnail_pane import ThumbnailPane
from src.views.manual.caption_pane import CaptionPane


def _press(widget, key):
    ev = QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier, "")
    widget.keyPressEvent(ev)


def test_right_in_thumbnails_emits_focus_tag_list(qapp):
    pane = ThumbnailPane()
    captured: list = []
    pane.focus_tag_list_requested.connect(lambda: captured.append(True))
    _press(pane, Qt.Key.Key_Right)
    assert captured == [True]


def test_left_in_tag_list_emits_focus_thumbnails(qapp, monkeypatch):
    pane = CaptionPane()
    # Offscreen Qt won't honor real focus; mock the guard.
    monkeypatch.setattr(pane.tag_list, "hasFocus", lambda: True)
    captured: list = []
    pane.focus_thumbnail_pane_requested.connect(lambda: captured.append(True))
    _press(pane, Qt.Key.Key_Left)
    assert captured == [True]


def test_left_in_caption_edit_does_not_emit(qapp, monkeypatch):
    """If focus is in the caption text box (not the tag list), Left must
    move the cursor — the cross-pane jump should NOT fire."""
    pane = CaptionPane()
    monkeypatch.setattr(pane.tag_list, "hasFocus", lambda: False)
    captured: list = []
    pane.focus_thumbnail_pane_requested.connect(lambda: captured.append(True))
    _press(pane, Qt.Key.Key_Left)
    assert captured == []


def test_arrow_keys_dont_emit_focus_signal_inappropriately(qapp):
    """Up/Down in thumbnail pane should still move selection, not emit
    the cross-pane focus signal."""
    pane = ThumbnailPane()
    captured: list = []
    pane.focus_tag_list_requested.connect(lambda: captured.append(True))
    _press(pane, Qt.Key.Key_Down)
    _press(pane, Qt.Key.Key_Up)
    assert captured == []
