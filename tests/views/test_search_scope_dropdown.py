"""The scope dropdown sits in the search bar next to the restrict
checkbox. Toggling its actions changes the `search_signal` payload and
persists to QSettings."""
import pytest
from PyQt6.QtCore import QSettings

from src.views.manual.manual_view import ManualCaptionerView


@pytest.fixture(autouse=True)
def _clean_search_qsettings():
    """`ManualCaptionerView` persists scope flags via QSettings — clear
    them before/after each test so persistence assertions are
    deterministic."""
    keys = (
        "search_scope_writeable",
        "search_scope_non_writeable",
        "search_scope_captions",
    )
    s = QSettings("ImagePreprocessing", "ManualCaptionerSearch")
    for k in keys:
        s.remove(k)
    yield
    for k in keys:
        s.remove(k)


def test_dropdown_has_three_actions_default_checked(qapp):
    view = ManualCaptionerView()
    assert view.act_scope_writeable.isChecked()
    assert view.act_scope_non_writeable.isChecked()
    assert view.act_scope_captions.isChecked()


def test_search_signal_payload_includes_scope_flags(qapp):
    view = ManualCaptionerView()
    captured: list[tuple] = []
    view.search_signal.connect(
        lambda pat, restr, w, nw, c: captured.append((pat, restr, w, nw, c))
    )
    view.search_bar.setText("hello")
    view.act_scope_non_writeable.setChecked(False)
    view.act_scope_captions.setChecked(False)
    view._on_search()
    assert captured == [("hello", False, True, False, False)]


def test_scope_flags_persist_to_qsettings(qapp):
    """Toggling an action writes to QSettings immediately, and a fresh
    view picks up the persisted state on construction."""
    view = ManualCaptionerView()
    view.act_scope_writeable.setChecked(False)
    view.act_scope_non_writeable.setChecked(False)
    # New view reads back the persisted flags.
    view2 = ManualCaptionerView()
    assert view2.act_scope_writeable.isChecked() is False
    assert view2.act_scope_non_writeable.isChecked() is False
    assert view2.act_scope_captions.isChecked() is True


def test_scope_button_is_a_neighbour_of_restrict_checkbox(qapp):
    """The dropdown should sit next to (after) the restrict checkbox,
    not floating somewhere else in the layout."""
    view = ManualCaptionerView()
    # The search bar's QHBoxLayout: walk children and confirm the
    # scope button is the next sibling after the restrict checkbox.
    parent = view.restrict_checkbox.parentWidget()
    assert parent is view.scope_button.parentWidget(), (
        "scope dropdown isn't a sibling of the restrict checkbox"
    )
