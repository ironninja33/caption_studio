"""`a` keyboard shortcut: accept selected unmatched raw on active image
only, normalized, with per-image dismissal so it doesn't come back on
the next tagger run. Sibling images carrying the same raw are unaffected.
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

    data = tmp_path / "data"
    sub = data / "sub"
    sub.mkdir(parents=True)
    for i in range(2):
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

    yield ctrl, view, cm, settings

    AppSettings._instance = None
    db_engine.reset_for_tests()


def test_a_key_accept_normalizes_and_creates_user_tag(controller, qapp):
    ctrl, view, cm, _ = controller
    items = cm.get_all_items_flat()
    assert len(items) >= 1
    item0 = items[0]
    # Plant an unmatched raw on item0.
    item0.set_unmatched_autotags([("Long_Hair", 0.92)])
    if item0.record_id is not None:
        from src.db.engine import get_session_factory
        from src.repositories import image_tag_repo
        s = get_session_factory()()
        image_tag_repo.add_unmatched(s, item0.record_id, "Long_Hair", confidence=0.92)
        s.commit()
        s.close()

    # Make item0 the active image.
    ctrl.on_selection_changed([0])
    qapp.processEvents()
    assert ctrl._primary_index == 0

    # Trigger accept.
    ctrl.on_unmatched_accept_for_image("Long_Hair")
    qapp.processEvents()

    # In-memory: raw moved out, normalized name in user_tags.
    assert not item0.has_unmatched_autotag("Long_Hair")
    assert "long hair" in [t.lower() for t in item0.user_tags]

    # DB: user_tag row created, dismissal row inserted, NO autotag_mapping
    # (single-image scope).
    from src.db.engine import get_session_factory
    from src.repositories import (
        autotag_mapping_repo,
        image_unmatched_dismissed_repo,
        user_tag_repo,
    )
    s = get_session_factory()()
    try:
        assert user_tag_repo.get_by_name(s, "long hair") is not None
        # No mapping created.
        rows = autotag_mapping_repo.list_all(s)
        names_in_mappings = {(r.raw_tag.lower(), ut.name.lower()) for r, ut in rows}
        assert ("long_hair", "long hair") not in names_in_mappings
        # Dismissal row for THIS image.
        if item0.record_id is not None:
            assert "long_hair" in image_unmatched_dismissed_repo.list_lower_for_image(
                s, item0.record_id,
            )
    finally:
        s.close()


def test_a_key_does_not_propagate_to_sibling_image(controller, qapp):
    ctrl, view, cm, _ = controller
    items = cm.get_all_items_flat()
    assert len(items) >= 2
    item0, item1 = items[0], items[1]

    # Plant the same raw on both.
    for it in (item0, item1):
        it.set_unmatched_autotags([("Long_Hair", 0.92)])
        if it.record_id is not None:
            from src.db.engine import get_session_factory
            from src.repositories import image_tag_repo
            s = get_session_factory()()
            image_tag_repo.add_unmatched(s, it.record_id, "Long_Hair", confidence=0.92)
            s.commit()
            s.close()

    # Accept on item0 only.
    ctrl.on_selection_changed([0])
    qapp.processEvents()
    ctrl.on_unmatched_accept_for_image("Long_Hair")
    qapp.processEvents()

    # item1 still carries the raw as unmatched (no cross-dataset spread).
    assert item1.has_unmatched_autotag("Long_Hair")
    # And item1's user_tags do NOT include 'long hair'.
    assert "long hair" not in [t.lower() for t in item1.user_tags]
