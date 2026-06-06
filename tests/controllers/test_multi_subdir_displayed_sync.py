"""Regression test: multi-subdir selection updates collection._displayed_items.

Symptom of the bug this guards against: after Ctrl+clicking two subdirs the
thumbnail pane showed the union, but `collection.get_displayed_items()`
still pointed at the previously-active single subdir's items. So clicking a
thumbnail at index N in the union and then running a tagger applied tags to
whatever item happened to live at index N in the OLD list — usually nothing
on the intended images.
"""
from pathlib import Path

import pytest
from PIL import Image

from src.models.settings import AppSettings
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.tag_vocabulary import TagVocabulary
from src.views.manual.manual_view import ManualCaptionerView
from src.controllers.manual_controller import ManualCaptionerController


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

    # Two subdirs, two distinct images each.
    data = tmp_path / "data"
    data.mkdir()
    for sub_i, sub_name in enumerate(("sub_a", "sub_b")):
        sub = data / sub_name
        sub.mkdir()
        for img_i in range(2):
            color = (50 + sub_i * 80, 100, 150 + img_i * 30)
            Image.new("RGB", (8, 8), color).save(sub / f"{sub_name}_{img_i}.png")
            (sub / f"{sub_name}_{img_i}.txt").write_text(
                f"seed_{sub_name}_{img_i}, A caption.", encoding="utf-8",
            )

    dm = DirectoryModel()
    cm = ImageCollectionModel()
    tv = TagVocabulary()
    view = ManualCaptionerView()
    ctrl = ManualCaptionerController(view, cm, tv, dm, settings)

    dm.load_root(str(data))
    ctrl.on_directory_loaded()
    # `on_directory_loaded` starts DirectoryLoadWorker asynchronously when
    # there are subdirs. Wait for it before the test runs.
    if ctrl._dir_load_worker is not None:
        ctrl._dir_load_worker.wait()
    qapp.processEvents()

    yield ctrl, view, cm

    AppSettings._instance = None
    db_engine.reset_for_tests()


def test_multi_subdir_sync_displayed_items(controller, qapp):
    ctrl, view, cm = controller
    # Start: single-select sub_a → displayed = sub_a's items (2 of them).
    ctrl.on_subdirectory_selected("sub_a")
    qapp.processEvents()
    assert [it.image_path.name for it in cm.get_displayed_items()] == [
        "sub_a_0.png", "sub_a_1.png",
    ]

    # Now multi-select both subdirs. Displayed must become the 4-item union.
    ctrl.on_subdirectories_selected(["sub_a", "sub_b"])
    qapp.processEvents()
    names = [it.image_path.name for it in cm.get_displayed_items()]
    assert names == sorted(names)  # sorted by filename
    assert names == ["sub_a_0.png", "sub_a_1.png", "sub_b_0.png", "sub_b_1.png"]
    # Thumbnail pane reflects the same list.
    assert view.thumbnail_pane._model.rowCount() == 4
    # active_subdirectory cleared because no single one is active.
    assert cm.active_subdirectory is None


def test_tag_lands_on_correct_image_after_multi_select(controller, qapp):
    """Reproduces the user-reported "tagger ran but no tags visible" symptom.

    With the bug, _get_selected_items() returned items from the wrong list,
    so add_tag() applied to the wrong CaptionItem (or to none of the visible
    ones). With the fix, position N in `_selected_indices` lines up with
    position N in the thumbnail pane.
    """
    ctrl, view, cm = controller

    # First view a single subdir, then switch to the union.
    ctrl.on_subdirectory_selected("sub_a")
    qapp.processEvents()
    ctrl.on_subdirectories_selected(["sub_a", "sub_b"])
    qapp.processEvents()

    # Select indices 1 and 2 in the union — should be sub_a_1.png and sub_b_0.png.
    ctrl._selected_indices = [1, 2]
    ctrl._primary_index = 1
    selected = ctrl._get_selected_items()
    selected_names = [it.image_path.name for it in selected]
    assert selected_names == ["sub_a_1.png", "sub_b_0.png"]

    # Seed the whitelist with the tagger output names so they resolve to
    # state='whitelist' (and land in .txt). Without this, post-Phase-5
    # they'd go to state='unmatched' (not in .txt).
    from src.db.engine import get_session_factory
    from src.repositories import user_tag_repo
    s = get_session_factory()()
    user_tag_repo.upsert(s, "from_tagger_a")
    user_tag_repo.upsert(s, "from_tagger_b")
    s.commit()
    s.close()

    # Wire the tagger state minimally and feed two per-image autotag results.
    ctrl._tagger_pending_items = selected
    ctrl._on_tag_result(0, [("from_tagger_a", 0.9)])
    qapp.processEvents()
    ctrl._on_tag_result(1, [("from_tagger_b", 0.9)])
    qapp.processEvents()

    # The first selected item (sub_a_1) got "from_tagger_a";
    # the second (sub_b_0) got "from_tagger_b". Other items unchanged.
    by_name = {it.image_path.name: it.tags for it in cm.get_all_items_flat()}
    assert "from_tagger_a" in by_name["sub_a_1.png"]
    assert "from_tagger_b" in by_name["sub_b_0.png"]
    assert "from_tagger_a" not in by_name["sub_a_0.png"]
    assert "from_tagger_b" not in by_name["sub_b_1.png"]
