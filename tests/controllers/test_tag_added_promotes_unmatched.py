"""Typing a tag in the entry field auto-promotes any existing unmatched
rows of the same name across every loaded image — both in memory and in
the `image_unmatched_autotag` DB rows. Case-insensitive.
"""
from pathlib import Path

import pytest
from PIL import Image

from src.db.schema import ImageUnmatchedAutotag
from src.models.settings import AppSettings
from src.views.main_window import MainWindow
from src.views.manual.thumbnail_delegate import HasUnmatchedRole
from src.controllers.app_controller import AppController


@pytest.fixture
def setup(qapp, tmp_path, monkeypatch):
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
    settings.harmonize_autotags = True
    settings.save()

    data = tmp_path / "data"
    data.mkdir()
    for i in range(3):
        Image.new("RGB", (8, 8), (40 + i * 60, 100, 50)).save(data / f"img{i}.png")
        (data / f"img{i}.txt").write_text("seed, A caption.", encoding="utf-8")

    mw = MainWindow()
    ctrl = AppController(mw)
    ctrl._load_directory(str(data))
    if ctrl.manual_controller._dir_load_worker is not None:
        ctrl.manual_controller._dir_load_worker.wait()
    qapp.processEvents()

    # Pre-load every image with a single unmatched raw "cat" (in memory + DB).
    items = ctrl.collection_model.get_all_items_flat()
    from src.db.engine import get_session_factory
    from src.repositories import image_tag_repo
    session = get_session_factory()()
    try:
        for item in items:
            item.set_unmatched_autotags([("cat", 0.9)])
            image_tag_repo.add_unmatched(
                session, item.record_id, "cat",
                source_model_id=None, confidence=0.9,
            )
        session.commit()
    finally:
        session.close()
    for item in items:
        ctrl.manual_controller._refresh_indicators_for(item)

    yield ctrl

    AppSettings._instance = None
    db_engine.reset_for_tests()


def _flags(view) -> list[bool]:
    m = view.thumbnail_pane._model
    return [bool(m.data(m.index(i, 0), HasUnmatchedRole))
            for i in range(m.rowCount())]


def test_typing_tag_with_existing_unmatched_promotes_all(setup, qapp):
    ctrl = setup
    items = ctrl.collection_model.get_all_items_flat()
    # Sanity: every item starts with "cat" as unmatched.
    assert all(it.has_unmatched_autotag("cat") for it in items)

    # User types "cat" with image 0 selected.
    ctrl.manual_controller.on_selection_changed([0])
    qapp.processEvents()
    ctrl.manual_controller.on_tag_added("cat")
    qapp.processEvents()

    # Every loaded image lost its unmatched row.
    for it in items:
        assert not it.has_unmatched_autotag("cat")
        assert "cat" in it.user_tags
        # .txt has "cat" too.
        assert "cat" in it.caption_path.read_text(encoding="utf-8")

    # DB image_unmatched_autotag rows wiped for every image.
    from src.db.engine import get_session_factory
    sess = get_session_factory()()
    try:
        assert sess.query(ImageUnmatchedAutotag).count() == 0
    finally:
        sess.close()

    # Asterisks all cleared.
    assert _flags(ctrl.manual_view) == [False, False, False]


def test_typing_tag_case_difference_promotes(setup, qapp):
    """Stored unmatched 'cat' (lowercase) gets promoted when the user types
    'Cat' (capitalized) — case-insensitive match."""
    ctrl = setup
    items = ctrl.collection_model.get_all_items_flat()

    ctrl.manual_controller.on_selection_changed([0])
    qapp.processEvents()
    ctrl.manual_controller.on_tag_added("Cat")
    qapp.processEvents()

    # Items 1 and 2 had stored unmatched "cat" (lowercase). Now promoted.
    for it in items:
        assert not it.has_unmatched_autotag("cat")
        # The new user tag carries the typed casing.
        assert "Cat" in it.user_tags


def test_typing_unrelated_tag_does_not_touch_unmatched(setup, qapp):
    ctrl = setup
    items = ctrl.collection_model.get_all_items_flat()
    ctrl.manual_controller.on_selection_changed([0])
    qapp.processEvents()
    ctrl.manual_controller.on_tag_added("dog")
    qapp.processEvents()

    # Unmatched rows untouched.
    for it in items:
        assert it.has_unmatched_autotag("cat")
    # Only the current item got "dog" as a user tag.
    assert "dog" in items[0].user_tags
    for it in items[1:]:
        assert "dog" not in it.user_tags
