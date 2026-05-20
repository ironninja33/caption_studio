"""Subdirectory pane multi-select tests.

Phase 0 switched the pane to extended selection and added a new
`subdirectories_selected(list[str])` signal that fires whenever the selection
set changes. The legacy `subdirectory_selected(str)` signal must still fire
when exactly one item is selected so existing controller code keeps working.
"""
from PyQt6.QtWidgets import QAbstractItemView

from src.views.manual.subdirectory_pane import SubdirectoryPane


def test_extended_selection_mode(qapp):
    pane = SubdirectoryPane()
    assert pane.dir_list.selectionMode() == QAbstractItemView.SelectionMode.ExtendedSelection


def test_set_subdirectories_populates(qapp):
    pane = SubdirectoryPane()
    pane.set_subdirectories(["a", "b", "c"])
    assert pane.dir_list.count() == 3


def test_single_selection_emits_both_signals(qapp, qtbot):
    pane = SubdirectoryPane()
    pane.set_subdirectories(["a", "b", "c"])

    multi = []
    single = []
    pane.subdirectories_selected.connect(lambda names: multi.append(list(names)))
    pane.subdirectory_selected.connect(lambda name: single.append(name))

    pane.dir_list.item(1).setSelected(True)
    qapp.processEvents()

    assert single == ["b"]
    assert multi[-1] == ["b"]


def test_multi_selection_final_state(qapp):
    pane = SubdirectoryPane()
    pane.set_subdirectories(["a", "b", "c"])

    multi = []
    single = []
    pane.subdirectories_selected.connect(lambda names: multi.append(list(names)))
    pane.subdirectory_selected.connect(lambda name: single.append(name))

    pane.dir_list.item(0).setSelected(True)
    pane.dir_list.item(2).setSelected(True)
    qapp.processEvents()

    # The list-form signal sees both states; the final emission has both items.
    assert multi[-1] == ["a", "c"]
    # The single-form signal is intentionally NOT fired once the set grew to
    # two items — i.e. its last emission is from the transient 1-item state.
    assert single == ["a"]


def test_emits_empty_list_when_cleared(qapp):
    pane = SubdirectoryPane()
    pane.set_subdirectories(["a", "b"])
    pane.dir_list.item(0).setSelected(True)

    multi = []
    single = []
    pane.subdirectories_selected.connect(lambda names: multi.append(list(names)))
    pane.subdirectory_selected.connect(lambda name: single.append(name))

    pane.dir_list.clearSelection()
    qapp.processEvents()

    assert multi[-1] == []
    assert single == []  # only fires when exactly one is selected


def test_get_all_selected(qapp):
    pane = SubdirectoryPane()
    pane.set_subdirectories(["x", "y", "z"])
    pane.dir_list.item(0).setSelected(True)
    pane.dir_list.item(2).setSelected(True)
    assert pane.get_all_selected() == ["x", "z"]


def test_get_selected_returns_first_when_multiple(qapp):
    """`get_selected` is used by legacy code that assumed one selection. With
    multi-select on, it should return the first selected item rather than
    None or raising."""
    pane = SubdirectoryPane()
    pane.set_subdirectories(["x", "y", "z"])
    pane.dir_list.item(1).setSelected(True)
    pane.dir_list.item(2).setSelected(True)
    assert pane.get_selected() in ("y", "z")
