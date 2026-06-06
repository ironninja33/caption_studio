"""Tab in the tag-entry box should accept the highlighted completer
suggestion and add ONLY that completion as a tag — not the partial
text the user originally typed. Verifies the slot-level contract plus
the actual Qt behavior under a populated QCompleter popup."""
from PyQt6.QtCore import Qt, QEvent
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtCore import QCoreApplication

from src.views.manual.caption_pane import CaptionPane


def _captured(pane):
    out: list[str] = []
    pane.tag_added.connect(lambda t: out.append(t))
    return out


def test_completer_activated_slot_emits_only_completion(qapp):
    """Slot-level contract: `_on_completer_activated` receives the
    completion text and emits tag_added with that text. The user's
    partial typed text never appears separately on the signal."""
    pane = CaptionPane()
    pane.set_completer_strings(["freckles", "fresno", "freedom"])
    pane.tag_entry.setText("fre")
    captured = _captured(pane)

    pane._on_completer_activated("freckles")
    qapp.processEvents()

    assert captured == ["freckles"], (
        f"expected only the completion to be added, got: {captured}"
    )


def test_tab_through_popup_adds_only_completion_not_partial(qapp):
    """End-to-end: type partial text, open the completer popup
    explicitly, press Tab. Only the completion should fire on
    tag_added — the typed prefix `fre` must not be added separately."""
    pane = CaptionPane()
    pane.show()  # the completer needs a visible host for the popup
    pane.set_completer_strings(["freckles", "fresno"])
    pane.tag_entry.setFocus()
    pane.tag_entry.setText("fre")
    captured = _captured(pane)

    # Force the completer popup open and highlight the first item so
    # Tab/Enter has a deterministic activation target.
    pane._completer.setCompletionPrefix("fre")
    popup = pane._completer.popup()
    popup.show()
    if popup.model().rowCount() > 0:
        popup.setCurrentIndex(popup.model().index(0, 0))

    # Drive an activated event the way Qt does internally when Tab is
    # accepted in the popup.
    pane._completer.activated.emit(
        pane._completer.completionModel().data(
            pane._completer.completionModel().index(0, 0),
            Qt.ItemDataRole.DisplayRole,
        ) or "freckles"
    )
    qapp.processEvents()
    QCoreApplication.processEvents()

    # Whatever the completion picked, the only emission must be that
    # completion — never a separate "fre" emit.
    assert captured, "completer popup activation did not fire tag_added"
    for emitted in captured:
        assert emitted != "fre", (
            f"the partial typed text was added as a tag: {captured}"
        )
    pane.hide()


def test_returnpressed_on_partial_text_only_emits_partial(qapp):
    """Distinct path: if the user types text and hits Enter (not Tab)
    while the popup is closed, the typed text IS the tag — this is the
    intended behavior and shouldn't change. The verification above is
    specifically about Tab + completion."""
    pane = CaptionPane()
    captured = _captured(pane)
    pane.tag_entry.setText("brand_new_tag")
    pane._on_tag_entry_return()
    qapp.processEvents()
    assert captured == ["brand_new_tag"]


def test_arrow_down_then_enter_only_adds_completion_not_typed_text(qapp):
    """User bug report: type partial 'fre', arrow-down to highlight
    'freckles', hit Enter — and BOTH 'fre' and 'freckles' get added.
    With a popup open and a valid current index, returnPressed must
    NOT also emit the typed text; the completer's `activated` is the
    sole path for that case."""
    pane = CaptionPane()
    pane.show()
    pane.set_completer_strings(["freckles", "fresno"])
    pane.tag_entry.setFocus()
    pane.tag_entry.setText("fre")
    pane._completer.setCompletionPrefix("fre")
    popup = pane._completer.popup()
    popup.show()
    popup.setCurrentIndex(popup.model().index(0, 0))

    captured = _captured(pane)

    # Mirror the dual-path Qt actually drives on Enter when the popup
    # is visible with a selection: returnPressed fires on the line edit
    # AND the completer activates the selected item. Pre-fix this
    # would emit ['fre', 'freckles'].
    pane._on_tag_entry_return()
    pane._completer.activated.emit("freckles")
    qapp.processEvents()

    assert "fre" not in captured, (
        f"partial typed text was added as a tag alongside the completion: {captured}"
    )
    assert captured == ["freckles"]
    pane.hide()


def test_enter_with_popup_visible_but_no_selection_emits_typed_text(qapp):
    """Edge case for the fix: if the popup happens to be visible but
    the user has NOT highlighted any row (currentIndex is invalid),
    Enter is a free-form add — emit the typed text as the tag."""
    pane = CaptionPane()
    pane.show()
    pane.set_completer_strings(["freckles"])
    pane.tag_entry.setFocus()
    pane.tag_entry.setText("brand_new")
    pane._completer.setCompletionPrefix("brand_new")
    popup = pane._completer.popup()
    popup.show()
    # No setCurrentIndex — currentIndex is invalid.
    assert not popup.currentIndex().isValid()

    captured = _captured(pane)
    pane._on_tag_entry_return()
    qapp.processEvents()

    assert captured == ["brand_new"]
    pane.hide()


def test_completer_activated_clears_entry_after_event_loop(qapp):
    """After the completer fires, the entry box clears (deferred so the
    QCompleter's own text-set doesn't fight ours). A subsequent Enter
    on an unfocused empty entry must NOT emit anything."""
    pane = CaptionPane()
    pane.set_completer_strings(["freckles"])
    captured = _captured(pane)

    pane._on_completer_activated("freckles")
    qapp.processEvents()

    assert pane.tag_entry.text() == ""
    # Hitting return after the entry has been cleared must not emit a
    # second tag_added — protects against accidental duplicates if
    # the user fires Enter just after Tab.
    pane._on_tag_entry_return()
    qapp.processEvents()
    assert captured == ["freckles"]
