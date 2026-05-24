"""Phase 6.x: edits after directory load must hit the DB.

Regression test for the case where the autotagger (or a manual tag add)
wrote to the .txt but the DB never saw the new tags because
`CaptionItem.changed` had no listener.
"""
from pathlib import Path

import pytest
from PIL import Image

from src.db.schema import ImageRecord, ImageTag, ImageCaptionCurrent
from src.models.caption_item import CaptionItem
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.settings import AppSettings
from src.models.tag_vocabulary import TagVocabulary
from src.views.manual.manual_view import ManualCaptionerView
from src.controllers.manual_controller import ManualCaptionerController


@pytest.fixture
def wired_controller(qapp, tmp_path, monkeypatch):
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

    # Fixture data directory — separate from the config dir so the
    # directory-model picks 'single' mode.
    data_root = tmp_path / "data"
    data_root.mkdir()
    Image.new("RGB", (8, 8)).save(data_root / "img.png")
    (data_root / "img.txt").write_text("initial_tag, A caption.", encoding="utf-8")

    dm = DirectoryModel()
    cm = ImageCollectionModel()
    tv = TagVocabulary()
    view = ManualCaptionerView()
    ctrl = ManualCaptionerController(view, cm, tv, dm, settings)

    dm.load_root(str(data_root))
    ctrl.on_directory_loaded()  # single-mode path

    yield ctrl, view, cm

    AppSettings._instance = None
    db_engine.reset_for_tests()


def _open_session():
    from src.db.engine import get_session_factory
    return get_session_factory()()


def test_initial_reconcile_creates_record(wired_controller):
    """Single-directory mode must reconcile on load (not just the worker path)."""
    sess = _open_session()
    try:
        assert sess.query(ImageRecord).count() == 1
        # The initial .txt content lands as an image_tag row + caption row.
        assert sess.query(ImageTag).count() == 1
        assert sess.query(ImageCaptionCurrent).count() == 1
    finally:
        sess.close()


def test_post_load_tag_add_lands_in_db(wired_controller, qapp):
    """Adding a tag via the manual flow (which writes .txt + emits `changed`)
    must update image_tag in the DB."""
    ctrl, view, cm = wired_controller
    items = cm.get_all_items_flat()
    assert len(items) == 1
    item = items[0]

    # Sanity: record_id was populated by initial reconcile.
    assert item.record_id is not None

    # Add a brand-new tag the way the tagger / manual UI would.
    assert item.add_tag("new_autotag") is True
    qapp.processEvents()

    sess = _open_session()
    try:
        tag_texts = [
            r.tag_text for r in
            sess.query(ImageTag).filter_by(image_id=item.record_id).all()
        ]
        assert "new_autotag" in tag_texts
        assert "initial_tag" in tag_texts
    finally:
        sess.close()


def test_post_load_caption_change_lands_in_db(wired_controller, qapp):
    ctrl, view, cm = wired_controller
    item = cm.get_all_items_flat()[0]
    item.replace_caption("A brand new caption.")
    qapp.processEvents()

    sess = _open_session()
    try:
        row = sess.query(ImageCaptionCurrent).filter_by(
            image_id=item.record_id
        ).one()
        assert row.text == "A brand new caption."
    finally:
        sess.close()


def test_wire_is_idempotent(wired_controller, qapp):
    """Re-running the wiring (e.g. after a refresh) doesn't pile up duplicate
    handlers — a single .changed emission still produces a single DB write."""
    ctrl, view, cm = wired_controller
    item = cm.get_all_items_flat()[0]

    # Force-rewire — should be a no-op for the already-wired item.
    ctrl._wire_db_sync([item])
    ctrl._wire_db_sync([item])

    # Add a tag and confirm the DB has the new state (one row, not two).
    item.add_tag("zzz")
    qapp.processEvents()

    sess = _open_session()
    try:
        rows = sess.query(ImageTag).filter_by(
            image_id=item.record_id, tag_text="zzz"
        ).all()
        assert len(rows) == 1
    finally:
        sess.close()
