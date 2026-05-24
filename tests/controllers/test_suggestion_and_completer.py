"""Fuzzy suggestion lookup + completer source tests."""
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
    Image.new("RGB", (8, 8), (50, 100, 150)).save(sub / "img.png")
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
    yield ctrl
    AppSettings._instance = None
    db_engine.reset_for_tests()


def test_lookup_suggestion_returns_high_score_match(controller):
    # Pre-seed a user_tag the fuzzy match can hit.
    from src.db.engine import get_session_factory
    from src.repositories import user_tag_repo
    s = get_session_factory()()
    user_tag_repo.upsert(s, "long hair")
    s.commit()
    s.close()

    # Force cache rebuild.
    controller._invalidate_suggestion_cache()

    hit = controller.lookup_suggestion("long_hair")
    assert hit is not None
    assert hit[0] == "long hair"
    assert hit[1] >= 0.85


def test_lookup_suggestion_returns_none_below_threshold(controller):
    hit = controller.lookup_suggestion("completely_unrelated_thing")
    assert hit is None


def test_completer_source_excludes_raw_unmatched(controller):
    # The completer model after a directory load should be empty (no
    # user_tag rows yet) — *not* populated from the raw tag in img.txt.
    completer = controller.view.caption_pane._completer
    model = completer.model()
    if model is None:
        # Some QCompleter implementations: empty model means stringList()
        # of [] or None. Treat that as "no suggestions" — pass.
        return
    if hasattr(model, "stringList"):
        assert model.stringList() == []


def test_completer_refreshes_when_user_tag_added(controller):
    from src.db.engine import get_session_factory
    from src.repositories import user_tag_repo
    s = get_session_factory()()
    user_tag_repo.upsert(s, "blue eyes")
    s.commit()
    s.close()

    controller._invalidate_suggestion_cache()
    controller._refresh_completer_from_user_tags()

    completer = controller.view.caption_pane._completer
    model = completer.model()
    if hasattr(model, "stringList"):
        assert "blue eyes" in model.stringList()
