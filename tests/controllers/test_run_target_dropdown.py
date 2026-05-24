"""Tagger Run-dropdown target dispatcher: each target resolves to the
correct set of CaptionItems from the loaded collection.
"""
import pytest
from PIL import Image

from src.models.settings import AppSettings
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.tag_vocabulary import TagVocabulary
from src.views.manual.manual_view import ManualCaptionerView
from src.controllers.manual_controller import ManualCaptionerController
from src.views.manual.model_section import (
    RUN_TARGET_SELECTION, RUN_TARGET_CURRENT_SUBDIR,
    RUN_TARGET_UNTAGGED_SUBDIR, RUN_TARGET_ALL_LOADED,
    RUN_TARGET_UNTAGGED_DATASET,
)


@pytest.fixture
def controller(qapp, tmp_path, monkeypatch):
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
    for sub_name, n in (("sub_a", 3), ("sub_b", 2)):
        sub = data / sub_name
        sub.mkdir(parents=True)
        for i in range(n):
            Image.new("RGB", (8, 8), (i * 30, 100, 200)).save(sub / f"{sub_name}_{i}.png")
            # No .txt sidecar — keeps post-load reconcile from marking
            # images as tagged via seed content, which would defeat the
            # untagged-filter assertions below.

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

    # Make sub_a active by selecting it.
    ctrl.on_subdirectory_selected("sub_a")
    qapp.processEvents()
    yield ctrl, cm
    AppSettings._instance = None
    db_engine.reset_for_tests()


def test_selection_target_returns_thumbnail_selection(controller, qapp):
    ctrl, cm = controller
    ctrl.on_selection_changed([0, 2])
    qapp.processEvents()
    items = ctrl._resolve_run_items(RUN_TARGET_SELECTION)
    assert len(items) == 2
    assert items[0].subdirectory == "sub_a"


def test_current_subdir_target_returns_full_active_bucket(controller):
    ctrl, cm = controller
    items = ctrl._resolve_run_items(RUN_TARGET_CURRENT_SUBDIR)
    names = sorted(it.image_path.name for it in items)
    assert names == ["sub_a_0.png", "sub_a_1.png", "sub_a_2.png"]


def test_all_loaded_target_returns_every_subdir(controller):
    ctrl, cm = controller
    items = ctrl._resolve_run_items(RUN_TARGET_ALL_LOADED)
    assert len(items) == 5  # 3 + 2


def test_untagged_subdir_target_excludes_tagged(controller, qapp):
    """Marking sub_a_0 as tagged must remove it from the untagged set."""
    ctrl, cm = controller
    from src.db.engine import get_session_factory
    from src.repositories import image_state_repo
    items = ctrl._resolve_run_items(RUN_TARGET_CURRENT_SUBDIR)
    s = get_session_factory()()
    image_state_repo.mark_tagged(s, items[0].record_id, origin="autotag")
    s.commit()
    s.close()

    untagged_names = {it.image_path.name for it in
                      ctrl._resolve_run_items(RUN_TARGET_UNTAGGED_SUBDIR)}
    # items[0] is now tagged; should not appear in the untagged set.
    assert items[0].image_path.name not in untagged_names


def test_untagged_dataset_target_excludes_tagged(controller, qapp):
    ctrl, cm = controller
    from src.db.engine import get_session_factory
    from src.repositories import image_state_repo
    all_items = ctrl._resolve_run_items(RUN_TARGET_ALL_LOADED)
    s = get_session_factory()()
    for it in all_items[:2]:
        image_state_repo.mark_tagged(s, it.record_id, origin="autotag")
    s.commit()
    s.close()

    untagged_names = {it.image_path.name for it in
                      ctrl._resolve_run_items(RUN_TARGET_UNTAGGED_DATASET)}
    for it in all_items[:2]:
        assert it.image_path.name not in untagged_names
