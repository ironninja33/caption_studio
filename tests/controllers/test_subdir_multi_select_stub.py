"""Phase 0.5 follow-up (§2.8): controller listens to subdirectories_selected
and loads the union into the thumbnail pane.
"""
from pathlib import Path

import pytest

from src.models.settings import AppSettings
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.tag_vocabulary import TagVocabulary
from src.views.manual.manual_view import ManualCaptionerView
from src.controllers.manual_controller import ManualCaptionerController


@pytest.fixture
def fixture_root(tmp_path: Path) -> Path:
    """Two subdirs, two images each."""
    for sub in ("sub_a", "sub_b"):
        d = tmp_path / sub
        d.mkdir()
        for name in ("0.png", "1.png"):
            (d / name).write_bytes(b"")
            (d / name).with_suffix(".txt").write_text("placeholder", encoding="utf-8")
    return tmp_path


@pytest.fixture
def controller_for(qapp, fixture_root, tmp_path, monkeypatch):
    from src.db import engine as db_engine
    config = tmp_path / "config"
    monkeypatch.setattr(AppSettings, "CONFIG_DIR", config)
    monkeypatch.setattr(AppSettings, "SETTINGS_FILE", config / "settings.json")
    monkeypatch.setattr(AppSettings, "GEMINI_PROMPTS_DIR", config / "prompts" / "gemini")
    monkeypatch.setattr(AppSettings, "HF_PROMPTS_DIR", config / "prompts" / "huggingface")
    AppSettings._instance = None
    db_engine.reset_for_tests()

    settings = AppSettings.instance()
    dm = DirectoryModel()
    cm = ImageCollectionModel()
    tv = TagVocabulary()
    view = ManualCaptionerView()
    ctrl = ManualCaptionerController(view, cm, tv, dm, settings)
    dm.load_root(str(fixture_root))
    paths = [(name, dm.get_subdirectory_path(name)) for name in dm.subdirectories]
    for name, path in paths:
        cm.load_subdirectory(path, name)
    yield ctrl, view, cm
    AppSettings._instance = None
    db_engine.reset_for_tests()


def test_multi_select_loads_union(controller_for, qapp):
    ctrl, view, cm = controller_for
    # Programmatically fire the multi-select signal.
    ctrl.on_subdirectories_selected(["sub_a", "sub_b"])
    qapp.processEvents()
    # Thumbnail pane should now hold 4 items (2 from each subdir).
    model = view.thumbnail_pane._model
    assert model.rowCount() == 4


def test_single_in_list_form_does_not_trigger_union(controller_for, qapp):
    """When the list signal fires with exactly 1 name, the single-select
    handler will already have fired. The multi-handler should be a no-op."""
    ctrl, view, cm = controller_for
    # Pre-populate with a single subdir's items via the existing path.
    ctrl.on_subdirectory_selected("sub_a")
    qapp.processEvents()
    rows_before = view.thumbnail_pane._model.rowCount()
    ctrl.on_subdirectories_selected(["sub_a"])
    qapp.processEvents()
    assert view.thumbnail_pane._model.rowCount() == rows_before


def test_empty_selection_clears(controller_for, qapp):
    ctrl, view, cm = controller_for
    ctrl.on_subdirectory_selected("sub_a")
    qapp.processEvents()
    assert view.thumbnail_pane._model.rowCount() == 2
    ctrl.on_subdirectories_selected([])
    qapp.processEvents()
    assert view.thumbnail_pane._model.rowCount() == 0
