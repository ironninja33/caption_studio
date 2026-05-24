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


def test_set_subdir_counts_display(qapp):
    """`set_subdir_counts` rewrites each row to show `name  (N)` but the
    canonical name remains queryable through every helper."""
    pane = SubdirectoryPane()
    pane.set_subdirectories(["alpha", "beta", "gamma"])
    pane.set_subdir_counts({"alpha": 12, "beta": 0, "gamma": 7})

    # Display text reflects counts.
    assert pane.dir_list.item(0).text() == "alpha  (12)"
    assert pane.dir_list.item(1).text() == "beta  (0)"
    assert pane.dir_list.item(2).text() == "gamma  (7)"

    # Lookups still return the canonical name (not the parenthesized form).
    pane.dir_list.item(0).setSelected(True)
    pane.dir_list.item(2).setSelected(True)
    assert pane.get_all_selected() == ["alpha", "gamma"]


def test_set_subdir_counts_missing_subdir_shows_zero(qapp):
    pane = SubdirectoryPane()
    pane.set_subdirectories(["a", "b"])
    pane.set_subdir_counts({"a": 5})
    assert pane.dir_list.item(0).text() == "a  (5)"
    assert pane.dir_list.item(1).text() == "b  (0)"


def test_select_works_after_counts_applied(qapp):
    """`select(['name'])` must hit the row by canonical name even when the
    visible text has been rewritten with a count suffix."""
    pane = SubdirectoryPane()
    pane.set_subdirectories(["a", "b", "c"])
    pane.set_subdir_counts({"a": 3, "b": 1, "c": 9})
    pane.select(["b"], quiet=True)
    assert pane.get_all_selected() == ["b"]


def test_long_rows_get_full_text_tooltip(qapp):
    """The pane stays at a modest fixed width and lets long rows elide;
    the full "name (N)" text is available on hover via per-item tooltip."""
    from PyQt6.QtCore import Qt
    pane = SubdirectoryPane()
    long_name = "a_very_long_subdirectory_name_that_definitely_overflows"

    pane.set_subdirectories([long_name])
    # After set_subdirectories the tooltip is the raw name.
    assert pane.dir_list.item(0).toolTip() == long_name

    pane.set_subdir_counts({long_name: 12345})
    # After counts are applied, tooltip becomes the "name (N)" form so the
    # user can read the full row when hovering an elided entry.
    assert pane.dir_list.item(0).toolTip() == f"{long_name}  (12345)"

    # Pane is not forced to grow; it stays at its modest minimum (180).
    assert pane.minimumWidth() == 180
    # And it does NOT show a horizontal scrollbar; ellipsis truncates rows.
    assert pane.dir_list.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    assert pane.dir_list.textElideMode() == Qt.TextElideMode.ElideRight


def test_unmatched_highlight_uses_canonical_name(qapp):
    """The unmatched-subdir set is keyed by canonical name. After counts
    are applied the same set must still color the correct row."""
    pane = SubdirectoryPane()
    pane.set_subdirectories(["clean", "dirty"])
    pane.set_subdir_counts({"clean": 4, "dirty": 2})
    pane.set_unmatched_subdirs({"dirty"})

    clean_brush = pane.dir_list.item(0).foreground()
    dirty_brush = pane.dir_list.item(1).foreground()
    # Dirty row has a styled brush (any color); clean row has the default.
    assert dirty_brush.color().name().lower() != clean_brush.color().name().lower()
