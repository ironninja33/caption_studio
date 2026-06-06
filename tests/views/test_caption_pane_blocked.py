"""Caption pane rendering + signal wiring for individually_blocked rows."""
from PyQt6.QtCore import Qt

from src.views.manual.caption_pane import (
    CaptionPane,
    ROLE_STATE, ROLE_TAG_TEXT, ROLE_RAW_TAG,
    DEFAULT_PASSTHROUGH_BLOCK_FG,
    ACTION_UNBLOCK,
)


def test_blocked_rows_render_between_writeable_and_unmatched(qapp):
    pane = CaptionPane()
    pane.set_tags(
        ["cat", "blue eyes"],
        blocked_passthrough=[("long_hair", 0.92, "long hair")],
        unmatched=[("score_9", 0.99)],
        tag_states={"cat": "manual", "blue eyes": "manual"},
    )
    rows = [pane.tag_list.item(i).text() for i in range(pane.tag_list.count())]
    # Writeable rows render in the order the caller passed them
    # (position-true; no alphabetical sort — drag-reorder sticks).
    assert rows == [
        "cat", "blue eyes",
        "long hair  (blocked)",
        "score_9  (unmatched)",
    ]


def test_blocked_row_color_and_data(qapp):
    pane = CaptionPane()
    pane.set_tags(
        [],
        blocked_passthrough=[("long_hair", 0.5, "long hair")],
    )
    it = pane.tag_list.item(0)
    assert it.data(ROLE_STATE) == "individually_blocked"
    assert it.data(ROLE_TAG_TEXT) == "long hair"
    assert it.data(ROLE_RAW_TAG) == "long_hair"
    assert it.foreground().color().name().lower() == DEFAULT_PASSTHROUGH_BLOCK_FG.name().lower()


def test_blocked_row_tooltip_includes_conf(qapp):
    pane = CaptionPane()
    pane.set_tags(
        [],
        blocked_passthrough=[("long_hair", 0.71, "long hair")],
    )
    assert pane.tag_list.item(0).toolTip() == "individually blocked  conf 0.71"


def test_blocked_row_no_conf_tooltip(qapp):
    pane = CaptionPane()
    pane.set_tags(
        [],
        blocked_passthrough=[("long_hair", None, "long hair")],
    )
    assert pane.tag_list.item(0).toolTip() == "individually blocked"


def test_a_key_on_blocked_emits_unblock_action(qapp, monkeypatch):
    pane = CaptionPane()
    pane.set_tags(
        [],
        blocked_passthrough=[("long_hair", 0.9, "long hair")],
    )
    monkeypatch.setattr(pane.tag_list, "hasFocus", lambda: True)
    pane.tag_list.item(0).setSelected(True)
    captured: list[tuple[str, str]] = []
    pane.tag_action.connect(lambda t, a: captured.append((t, a)))

    from PyQt6.QtGui import QKeyEvent
    from PyQt6.QtCore import QEvent
    ev = QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_A,
        Qt.KeyboardModifier.NoModifier, "a",
    )
    pane.eventFilter(pane.tag_list, ev)
    assert captured == [("long hair", ACTION_UNBLOCK)]


def test_passthrough_block_color_setter(qapp):
    pane = CaptionPane()
    pane.set_passthrough_block_color("#00FF00")
    pane.set_tags([], blocked_passthrough=[("x", 0.5, "x")])
    color = pane.tag_list.item(0).foreground().color().name().lower()
    assert color == "#00ff00"
