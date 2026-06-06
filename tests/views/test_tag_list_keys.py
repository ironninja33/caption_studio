"""`D` mirrors Delete; `W` whitelists `unmatched` and
`individually_accepted` rows by emitting `ACTION_ADD_TO_WHITELIST`
(same signal the right-click menu fires). Both keys honour the same
modifier filter as the existing `A` accelerator — `Ctrl+D` / `Ctrl+W`
fall through."""
import pytest
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import QListWidgetItem

from src.views.manual.caption_pane import (
    ACTION_ADD_TO_WHITELIST, ACTION_DELETE_KEY,
    CaptionPane, ROLE_RAW_TAG, ROLE_STATE, ROLE_TAG_TEXT,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _seed_row(pane, *, state, tag_text, raw_tag=None):
    item = QListWidgetItem(tag_text)
    item.setData(ROLE_STATE, state)
    item.setData(ROLE_TAG_TEXT, tag_text)
    if raw_tag is not None:
        item.setData(ROLE_RAW_TAG, raw_tag)
    pane.tag_list.addItem(item)
    return item


def _key_event(key, *, modifier=Qt.KeyboardModifier.NoModifier, text=""):
    return QKeyEvent(QEvent.Type.KeyPress, key, modifier, text)


def _capture(pane):
    single: list[tuple[str, str]] = []
    multi: list[tuple[list, str]] = []
    pane.tag_action.connect(lambda t, a: single.append((t, a)))
    pane.tag_multi_action.connect(lambda ts, a: multi.append((list(ts), a)))
    return single, multi


# ---------------------------------------------------------------------------
# D key — mirrors Delete
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("state,tag_text", [
    ("manual", "redhead"),
    ("whitelist", "asian"),
    ("individually_accepted", "freckles"),
    ("individually_blocked", "bad_tag"),
    ("unmatched", "weird"),
])
def test_d_key_emits_delete_key_action_for_each_state(qapp, monkeypatch,
                                                     state, tag_text):
    pane = CaptionPane()
    _seed_row(pane, state=state, tag_text=tag_text)
    pane.tag_list.item(0).setSelected(True)
    monkeypatch.setattr(pane.tag_list, "hasFocus", lambda: True)
    single, multi = _capture(pane)

    handled = pane.eventFilter(pane.tag_list, _key_event(Qt.Key.Key_D, text="d"))
    assert handled is True

    assert single == [(tag_text, ACTION_DELETE_KEY)]
    assert multi == []


def test_d_key_multi_select_emits_multi_delete_key(qapp, monkeypatch):
    pane = CaptionPane()
    _seed_row(pane, state="whitelist", tag_text="asian")
    _seed_row(pane, state="individually_accepted", tag_text="freckles")
    pane.tag_list.item(0).setSelected(True)
    pane.tag_list.item(1).setSelected(True)
    monkeypatch.setattr(pane.tag_list, "hasFocus", lambda: True)
    single, multi = _capture(pane)

    handled = pane.eventFilter(pane.tag_list, _key_event(Qt.Key.Key_D, text="d"))
    assert handled is True

    assert single == []
    assert multi == [(["asian", "freckles"], ACTION_DELETE_KEY)]


def test_ctrl_d_does_not_emit(qapp, monkeypatch):
    pane = CaptionPane()
    _seed_row(pane, state="whitelist", tag_text="asian")
    pane.tag_list.item(0).setSelected(True)
    monkeypatch.setattr(pane.tag_list, "hasFocus", lambda: True)
    single, multi = _capture(pane)

    handled = pane.eventFilter(pane.tag_list, _key_event(
        Qt.Key.Key_D, modifier=Qt.KeyboardModifier.ControlModifier, text="d",
    ))

    assert handled is False
    assert single == []
    assert multi == []


# ---------------------------------------------------------------------------
# W key — Add to whitelist
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("state,tag_text", [
    ("unmatched", "weird"),
    ("individually_accepted", "freckles"),
])
def test_w_key_emits_add_to_whitelist_for_promotable_states(
    qapp, monkeypatch, state, tag_text,
):
    pane = CaptionPane()
    _seed_row(pane, state=state, tag_text=tag_text)
    pane.tag_list.item(0).setSelected(True)
    monkeypatch.setattr(pane.tag_list, "hasFocus", lambda: True)
    single, multi = _capture(pane)

    handled = pane.eventFilter(pane.tag_list, _key_event(Qt.Key.Key_W, text="w"))
    assert handled is True

    assert single == [(tag_text, ACTION_ADD_TO_WHITELIST)]
    assert multi == []


@pytest.mark.parametrize("state,tag_text", [
    ("manual", "redhead"),
    ("whitelist", "asian"),
    ("individually_blocked", "bad_tag"),
])
def test_w_key_no_emit_for_non_promotable_states(qapp, monkeypatch, state,
                                                 tag_text):
    pane = CaptionPane()
    _seed_row(pane, state=state, tag_text=tag_text)
    pane.tag_list.item(0).setSelected(True)
    monkeypatch.setattr(pane.tag_list, "hasFocus", lambda: True)
    single, multi = _capture(pane)

    handled = pane.eventFilter(pane.tag_list, _key_event(Qt.Key.Key_W, text="w"))
    assert handled is True

    assert single == []
    assert multi == []


def test_w_key_multi_select_no_emit(qapp, monkeypatch):
    pane = CaptionPane()
    _seed_row(pane, state="unmatched", tag_text="weird1")
    _seed_row(pane, state="unmatched", tag_text="weird2")
    pane.tag_list.item(0).setSelected(True)
    pane.tag_list.item(1).setSelected(True)
    monkeypatch.setattr(pane.tag_list, "hasFocus", lambda: True)
    single, multi = _capture(pane)

    handled = pane.eventFilter(pane.tag_list, _key_event(Qt.Key.Key_W, text="w"))
    assert handled is True

    assert single == []
    assert multi == []


def test_letter_keys_bypass_qlistwidget_keyboard_search(qapp):
    """Regression: QListWidget's built-in keyboard-search would otherwise
    consume printable letter keys before they reach CaptionPane. The
    event filter installed on tag_list must run first and absorb A/D/W
    so the row selection never jumps. Drives `QApplication.sendEvent`
    so the full filter → widget pipeline is exercised."""
    from PyQt6.QtCore import QCoreApplication
    pane = CaptionPane()
    # Two rows whose names start with different letters so a stray
    # keyboard-search would visibly move the current row.
    _seed_row(pane, state="whitelist", tag_text="alpha")
    _seed_row(pane, state="whitelist", tag_text="delta")
    pane.tag_list.setCurrentRow(0)
    assert pane.tag_list.currentRow() == 0
    single, _ = _capture(pane)

    for key in (Qt.Key.Key_A, Qt.Key.Key_D, Qt.Key.Key_W):
        text = chr(key - Qt.Key.Key_A + ord("a"))
        ev = _key_event(key, text=text)
        QCoreApplication.sendEvent(pane.tag_list, ev)
        # The filter must have absorbed the event; selection must not
        # have moved to a name starting with that letter.
        assert pane.tag_list.currentRow() == 0, (
            f"keyboard-search not suppressed for {text!r}"
        )

    # 'D' should have triggered a delete-key emit on the current row.
    assert (("alpha", ACTION_DELETE_KEY) in single)


def test_ctrl_w_does_not_emit(qapp, monkeypatch):
    pane = CaptionPane()
    _seed_row(pane, state="unmatched", tag_text="weird")
    pane.tag_list.item(0).setSelected(True)
    monkeypatch.setattr(pane.tag_list, "hasFocus", lambda: True)
    single, multi = _capture(pane)

    handled = pane.eventFilter(pane.tag_list, _key_event(
        Qt.Key.Key_W, modifier=Qt.KeyboardModifier.ControlModifier, text="w",
    ))

    assert handled is False
    assert single == []
    assert multi == []
