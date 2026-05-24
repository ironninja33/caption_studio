"""Right-click "Ignore raw tag forever" controller flow + per-image
dismissal written during the existing delete-unmatched flow."""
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

    data = tmp_path / "data"
    sub = data / "sub"
    sub.mkdir(parents=True)
    for i in range(3):
        Image.new("RGB", (8, 8), (50 + i * 40, 100, 150)).save(sub / f"img{i}.png")
        (sub / f"img{i}.txt").write_text("seed, A caption.", encoding="utf-8")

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
    yield ctrl, cm
    AppSettings._instance = None
    db_engine.reset_for_tests()


def _plant_unmatched(item, raw, conf=0.9):
    item.set_unmatched_autotags(list(item.unmatched_autotags) + [(raw, conf)])
    if item.record_id is not None:
        from src.db.engine import get_session_factory
        from src.repositories import image_tag_repo
        s = get_session_factory()()
        image_tag_repo.add_unmatched(s, item.record_id, raw, confidence=conf)
        s.commit()
        s.close()


def test_ignore_request_clears_every_image_and_adds_db_row(controller, qapp):
    ctrl, cm = controller
    items = cm.get_all_items_flat()
    # Plant 'aesthetic' on all three; keep 'good' on one to confirm
    # ignore is targeted.
    for it in items:
        _plant_unmatched(it, "aesthetic", 0.95)
    _plant_unmatched(items[0], "good", 0.5)

    ctrl.on_unmatched_ignore_requested("aesthetic")
    qapp.processEvents()

    # 'aesthetic' gone from every loaded item.
    for it in items:
        assert not it.has_unmatched_autotag("aesthetic")
    # 'good' still present on items[0].
    assert items[0].has_unmatched_autotag("good")

    # DB: autotag_ignore row exists; future harmonization drops 'aesthetic'.
    from src.db.engine import get_session_factory
    from src.repositories import autotag_ignore_repo
    from src.services import tag_harmonization_service
    s = get_session_factory()()
    try:
        assert autotag_ignore_repo.is_ignored(s, "aesthetic")
        result = tag_harmonization_service.apply(
            s, [("aesthetic", 0.9)], model_id=None, harmonize=True,
        )
        assert result.matched == [] and result.unmatched == []
    finally:
        s.close()


def test_delete_unmatched_inserts_per_image_dismissal(controller, qapp):
    ctrl, cm = controller
    items = cm.get_all_items_flat()
    item = items[0]
    _plant_unmatched(item, "noisy", 0.7)

    # Make this item active.
    ctrl.on_selection_changed([0])
    qapp.processEvents()
    ctrl.on_unmatched_deleted("noisy")
    qapp.processEvents()

    from src.db.engine import get_session_factory
    from src.repositories import image_unmatched_dismissed_repo
    s = get_session_factory()()
    try:
        assert item.record_id is not None
        assert "noisy" in image_unmatched_dismissed_repo.list_lower_for_image(
            s, item.record_id,
        )
    finally:
        s.close()
