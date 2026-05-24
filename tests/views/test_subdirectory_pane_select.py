"""Phase 4 SubdirectoryPane.select() tests."""
from src.views.manual.subdirectory_pane import SubdirectoryPane


def test_select_two_emits_list_once(qapp):
    pane = SubdirectoryPane()
    pane.set_subdirectories(["a", "b", "c"])
    multi = []
    single = []
    pane.subdirectories_selected.connect(lambda n: multi.append(list(n)))
    pane.subdirectory_selected.connect(single.append)

    pane.select(["a", "c"])
    qapp.processEvents()

    assert multi == [["a", "c"]]  # exactly one emission
    assert single == []  # not exactly 1 selected


def test_select_one_emits_both(qapp):
    pane = SubdirectoryPane()
    pane.set_subdirectories(["x", "y"])
    multi = []
    single = []
    pane.subdirectories_selected.connect(lambda n: multi.append(list(n)))
    pane.subdirectory_selected.connect(single.append)

    pane.select(["y"])
    qapp.processEvents()

    assert multi == [["y"]]
    assert single == ["y"]


def test_select_empty_clears(qapp):
    pane = SubdirectoryPane()
    pane.set_subdirectories(["a", "b"])
    pane.dir_list.item(0).setSelected(True)
    multi = []
    pane.subdirectories_selected.connect(lambda n: multi.append(list(n)))
    pane.select([])
    qapp.processEvents()
    assert multi == [[]]
