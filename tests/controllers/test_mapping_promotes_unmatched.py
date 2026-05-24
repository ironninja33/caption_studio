"""Adding a (raw_tag → user_tag) mapping must immediately promote any
pre-existing unmatched rows on loaded images to the new user tag — across
all three creation paths:

- Harmonization tab "Add auto-tag…"
- Manual UI right-click "Add as-is" (creates a self-mapping)
- Manual UI right-click "Match to existing user tag" (with the user
  accepting the "Apply to N others?" prompt)
"""
from pathlib import Path

import pytest
from PIL import Image

from src.db.schema import ImageUnmatchedAutotag, AutotagMapping, UserTag
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.settings import AppSettings
from src.models.tag_vocabulary import TagVocabulary
from src.views.manual.manual_view import ManualCaptionerView
from src.views.manual.thumbnail_delegate import HasUnmatchedRole
from src.views.main_window import MainWindow
from src.controllers.manual_controller import ManualCaptionerController
from src.controllers.app_controller import AppController


@pytest.fixture
def setup(qapp, tmp_path, monkeypatch):
    """Build an AppController against a fresh DB + a 3-image fixture, then
    drop unmatched rows onto every image so the promote helper has work."""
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
        Image.new("RGB", (8, 8), (30 + i * 60, 100, 50)).save(data / f"img{i}.png")
        (data / f"img{i}.txt").write_text("seed, A caption.", encoding="utf-8")

    mw = MainWindow()
    ctrl = AppController(mw)
    # Load the fixture directory. (AppController._load_directory wires
    # everything.)
    ctrl._load_directory(str(data))
    if ctrl.manual_controller._dir_load_worker is not None:
        ctrl.manual_controller._dir_load_worker.wait()
    qapp.processEvents()

    # Drop "cute_cat" as an unmatched autotag onto every image (in memory
    # AND image_unmatched_autotag DB rows). This mirrors what a tagger run
    # would do given an empty autotag_mapping table.
    items = ctrl.collection_model.get_all_items_flat()
    assert len(items) == 3
    from src.db.engine import get_session_factory
    from src.repositories import image_tag_repo
    session = get_session_factory()()
    try:
        for item in items:
            item.set_unmatched_autotags([("cute_cat", 0.9)])
            image_tag_repo.add_unmatched(
                session, item.record_id, "cute_cat",
                source_model_id=None, confidence=0.9,
            )
        session.commit()
    finally:
        session.close()
    # Refresh thumbnail indicators for the 3 items.
    for item in items:
        ctrl.manual_controller._refresh_indicators_for(item)
    ctrl.manual_controller._render_active_item()

    yield ctrl

    AppSettings._instance = None
    db_engine.reset_for_tests()


def _open_session():
    from src.db.engine import get_session_factory
    return get_session_factory()()


def _has_unmatched(item, raw: str) -> bool:
    return item.has_unmatched_autotag(raw)


def _thumbnail_unmatched_flags(view):
    model = view.thumbnail_pane._model
    return [
        bool(model.data(model.index(i, 0), HasUnmatchedRole))
        for i in range(model.rowCount())
    ]


# ---------- Harmonization tab ------------------------------------------

def test_harmonization_tab_promotes_loaded_unmatched(setup, qapp):
    ctrl = setup
    items = ctrl.collection_model.get_all_items_flat()
    assert all(_has_unmatched(it, "cute_cat") for it in items)

    # Simulate the user opening Settings → Harmonization and adding the
    # mapping. We invoke the controller signal directly (the SettingsDialog
    # itself is modal and not easy to drive in a unit test).
    ctrl.settings_controller.mapping_added.emit("cute_cat", "cat")
    qapp.processEvents()

    # Every image lost its unmatched row.
    assert not any(_has_unmatched(it, "cute_cat") for it in items)
    # ...and now carries "cat" as a user-origin tag (written to .txt too).
    for it in items:
        assert "cat" in it.user_tags
        assert "cat" in it.caption_path.read_text(encoding="utf-8")

    # image_unmatched_autotag rows gone.
    sess = _open_session()
    try:
        assert sess.query(ImageUnmatchedAutotag).count() == 0
    finally:
        sess.close()

    # Thumbnail asterisks cleared on every row.
    assert all(f is False
               for f in _thumbnail_unmatched_flags(ctrl.manual_view))


# ---------- Flow A: Add as-is -----------------------------------------

def test_flow_a_add_as_is_promotes_across_dataset(setup, qapp):
    ctrl = setup
    items = ctrl.collection_model.get_all_items_flat()
    # Make item 0 the primary; trigger Flow A on it.
    ctrl.manual_controller.on_selection_changed([0])
    qapp.processEvents()
    ctrl.manual_controller.on_unmatched_add_as_is("cute_cat")
    qapp.processEvents()

    # All three images should have been promoted (Flow A creates a self-
    # mapping; the helper walks every loaded item).
    for it in items:
        assert not _has_unmatched(it, "cute_cat")
        assert "cute_cat" in it.user_tags

    # Mapping persisted as "cute_cat" → "cute_cat" (self-mapping).
    sess = _open_session()
    try:
        ut = sess.query(UserTag).filter_by(name="cute_cat").one_or_none()
        assert ut is not None
        m = sess.query(AutotagMapping).filter_by(
            raw_tag="cute_cat", user_tag_id=ut.id,
        ).one_or_none()
        assert m is not None
        # No unmatched rows left.
        assert sess.query(ImageUnmatchedAutotag).count() == 0
    finally:
        sess.close()


# ---------- Flow B: Match to existing ---------------------------------

def test_flow_b_yes_promotes_all(monkeypatch, setup, qapp):
    """Flow B with the user clicking Yes on the 'apply to N others' prompt
    must promote every loaded image, not just the current one."""
    ctrl = setup
    items = ctrl.collection_model.get_all_items_flat()

    # Stub the two dialogs Flow B opens.
    from PyQt6.QtWidgets import QInputDialog, QMessageBox
    monkeypatch.setattr(QInputDialog, "getItem",
                        lambda *a, **kw: ("cat", True))
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **kw: QMessageBox.StandardButton.Yes)

    # First, manually create the user_tag "cat" so the autocomplete dialog
    # has a candidate.
    sess = _open_session()
    try:
        from src.repositories import user_tag_repo
        user_tag_repo.upsert(sess, "cat")
        sess.commit()
    finally:
        sess.close()

    ctrl.manual_controller.on_selection_changed([1])
    qapp.processEvents()
    ctrl.manual_controller.on_unmatched_match_requested("cute_cat")
    qapp.processEvents()

    for it in items:
        assert not _has_unmatched(it, "cute_cat")
        assert "cat" in it.user_tags


def test_flow_b_no_promotes_only_current(monkeypatch, setup, qapp):
    ctrl = setup
    items = ctrl.collection_model.get_all_items_flat()

    from PyQt6.QtWidgets import QInputDialog, QMessageBox
    monkeypatch.setattr(QInputDialog, "getItem",
                        lambda *a, **kw: ("cat", True))
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **kw: QMessageBox.StandardButton.No)
    sess = _open_session()
    try:
        from src.repositories import user_tag_repo
        user_tag_repo.upsert(sess, "cat")
        sess.commit()
    finally:
        sess.close()

    ctrl.manual_controller.on_selection_changed([0])
    qapp.processEvents()
    ctrl.manual_controller.on_unmatched_match_requested("cute_cat")
    qapp.processEvents()

    # Item 0 promoted; items 1 + 2 keep their unmatched.
    assert "cat" in items[0].user_tags
    assert not _has_unmatched(items[0], "cute_cat")
    for it in items[1:]:
        assert "cat" not in it.user_tags
        assert _has_unmatched(it, "cute_cat")


# ---------- Helper directly ------------------------------------------

def test_promote_helper_is_noop_when_nothing_matches(setup, qapp):
    ctrl = setup
    n = ctrl.manual_controller.promote_raw_across_dataset(
        "never_seen_this", "anything",
    )
    assert n == 0


def test_promote_helper_returns_count(setup, qapp):
    ctrl = setup
    n = ctrl.manual_controller.promote_raw_across_dataset("cute_cat", "kitty")
    assert n == 3
