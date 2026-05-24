"""On startup, the first subdir (whose thumbnails get loaded) must be
visually highlighted in the subdirectory pane — as if the user had clicked
it. Reproduces the bug where thumbnails appeared but the pane showed no
selection.
"""
from pathlib import Path

import pytest
from PIL import Image

from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.settings import AppSettings
from src.models.tag_vocabulary import TagVocabulary
from src.views.manual.manual_view import ManualCaptionerView
from src.controllers.manual_controller import ManualCaptionerController


@pytest.fixture
def controller_root(qapp, tmp_path, monkeypatch):
    """Build a root with two subdirs of images, drive a directory load."""
    from src.db import engine as db_engine
    config = tmp_path / "config"
    monkeypatch.setattr(AppSettings, "CONFIG_DIR", config)
    monkeypatch.setattr(AppSettings, "SETTINGS_FILE", config / "settings.json")
    monkeypatch.setattr(AppSettings, "GEMINI_PROMPTS_DIR", config / "g")
    monkeypatch.setattr(AppSettings, "HF_PROMPTS_DIR", config / "h")
    AppSettings._instance = None
    db_engine.reset_for_tests()
    settings = AppSettings.instance()
    settings.user_tag_onboarding_dismissed = True
    settings.save()

    data = tmp_path / "data"
    data.mkdir()
    for sub_i, sub_name in enumerate(("sub_a", "sub_b")):
        sub = data / sub_name
        sub.mkdir()
        Image.new("RGB", (8, 8), (sub_i * 80, 100, 50)).save(sub / "img.png")
        (sub / "img.txt").write_text("seed, A caption.", encoding="utf-8")

    dm = DirectoryModel()
    cm = ImageCollectionModel()
    tv = TagVocabulary()
    view = ManualCaptionerView()
    ctrl = ManualCaptionerController(view, cm, tv, dm, settings)
    dm.load_root(str(data))
    ctrl.on_directory_loaded()
    if ctrl._dir_load_worker is not None:
        ctrl._dir_load_worker.wait()
    qapp.processEvents()

    yield ctrl, view, cm

    AppSettings._instance = None
    db_engine.reset_for_tests()


def test_first_subdir_is_visually_selected_after_initial_load(controller_root):
    ctrl, view, cm = controller_root
    pane = view.subdirectory_pane

    # Pane must contain both subdirs.
    names = [pane._name_of(pane.dir_list.item(i)) for i in range(pane.dir_list.count())]
    assert names == ["sub_a", "sub_b"]

    # Exactly one item is highlighted: the first subdir (which is the one
    # whose thumbnails were loaded).
    selected = [pane._name_of(item) for item in pane.dir_list.selectedItems()]
    assert selected == ["sub_a"]

    # And the active subdir in the collection matches.
    assert cm.active_subdirectory == "sub_a"


def test_quiet_select_does_not_emit_signals(qapp, tmp_path, monkeypatch):
    """Sanity check the new `quiet=True` path of SubdirectoryPane.select."""
    from src.views.manual.subdirectory_pane import SubdirectoryPane
    pane = SubdirectoryPane()
    pane.set_subdirectories(["a", "b", "c"])

    single = []
    multi = []
    pane.subdirectory_selected.connect(single.append)
    pane.subdirectories_selected.connect(lambda n: multi.append(list(n)))

    pane.select(["b"], quiet=True)
    qapp.processEvents()

    # Visual selection applied...
    assert [item.text() for item in pane.dir_list.selectedItems()] == ["b"]
    # ...but no signals fired.
    assert single == []
    assert multi == []


def test_quiet_select_is_backward_compatible(qapp):
    """Default behavior (no `quiet` arg) still emits the consolidated signal."""
    from src.views.manual.subdirectory_pane import SubdirectoryPane
    pane = SubdirectoryPane()
    pane.set_subdirectories(["x", "y"])
    received = []
    pane.subdirectory_selected.connect(received.append)
    pane.select(["x"])
    qapp.processEvents()
    assert received == ["x"]
