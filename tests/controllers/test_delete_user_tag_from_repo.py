"""Right-click → "Delete from user tags" on a tag in the caption pane:
- Removes the user_tag row from the DB (cascading autotag_mappings).
- Removes the tag from every loaded CaptionItem's .txt + memory.
- Removes the corresponding image_tag rows (via the post-edit reconcile).
- Refreshes the in-memory tag vocab + UI.
"""
from pathlib import Path

import pytest
from PIL import Image

from src.db.schema import (
    UserTag, AutotagMapping, ImageTag, ImageUnmatchedAutotag,
)
from src.models.settings import AppSettings
from src.views.main_window import MainWindow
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
    settings.save()

    data = tmp_path / "data"
    data.mkdir()
    # Three distinct-content images, each with "cat, dog, A caption."
    for i in range(3):
        Image.new("RGB", (8, 8), (30 + i * 60, 100, 50)).save(data / f"img{i}.png")
        (data / f"img{i}.txt").write_text(
            "cat, dog, A caption.", encoding="utf-8",
        )

    mw = MainWindow()
    ctrl = AppController(mw)
    ctrl._load_directory(str(data))
    if ctrl.manual_controller._dir_load_worker is not None:
        ctrl.manual_controller._dir_load_worker.wait()
    qapp.processEvents()

    yield ctrl

    AppSettings._instance = None
    db_engine.reset_for_tests()


def _open_session():
    from src.db.engine import get_session_factory
    return get_session_factory()()


def _auto_confirm_yes(monkeypatch):
    """Stub the confirmation prompt to always return Yes."""
    from PyQt6.QtWidgets import QMessageBox
    monkeypatch.setattr(
        QMessageBox, "question",
        lambda *a, **kw: QMessageBox.StandardButton.Yes,
    )


def _auto_confirm_no(monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    monkeypatch.setattr(
        QMessageBox, "question",
        lambda *a, **kw: QMessageBox.StandardButton.No,
    )


def test_deletes_user_tag_row_from_db(setup, qapp, monkeypatch):
    _auto_confirm_yes(monkeypatch)
    ctrl = setup
    # Seed: ensure the user_tag exists (it should from the .txt reconcile path
    # because we populated user_tag from "cat"/"dog" on app start; but
    # depending on flow we may need to ensure it. Make it explicit.)
    sess = _open_session()
    try:
        from src.repositories import user_tag_repo
        user_tag_repo.upsert(sess, "cat")
        sess.commit()
    finally:
        sess.close()

    ctrl.manual_controller.on_delete_user_tag_from_repo("cat")
    qapp.processEvents()

    sess = _open_session()
    try:
        assert sess.query(UserTag).filter_by(name="cat").one_or_none() is None
    finally:
        sess.close()


def test_cascades_autotag_mappings(setup, qapp, monkeypatch):
    _auto_confirm_yes(monkeypatch)
    ctrl = setup
    sess = _open_session()
    try:
        from src.repositories import user_tag_repo, autotag_mapping_repo
        cat = user_tag_repo.upsert(sess, "cat")
        autotag_mapping_repo.upsert(sess, raw_tag="cute_cat", user_tag=cat)
        autotag_mapping_repo.upsert(sess, raw_tag="kitten", user_tag=cat)
        sess.commit()
    finally:
        sess.close()

    ctrl.manual_controller.on_delete_user_tag_from_repo("cat")
    qapp.processEvents()

    sess = _open_session()
    try:
        # FK cascade removed every mapping pointing at the deleted user_tag.
        assert sess.query(AutotagMapping).count() == 0
    finally:
        sess.close()


def test_strips_tag_from_every_loaded_image(setup, qapp, monkeypatch):
    _auto_confirm_yes(monkeypatch)
    ctrl = setup
    items = ctrl.collection_model.get_all_items_flat()
    # Sanity: every item has "cat" in tags from the fixture.
    assert all("cat" in it.tags for it in items)

    sess = _open_session()
    try:
        from src.repositories import user_tag_repo
        user_tag_repo.upsert(sess, "cat")
        sess.commit()
    finally:
        sess.close()

    ctrl.manual_controller.on_delete_user_tag_from_repo("cat")
    qapp.processEvents()

    # Every loaded item lost "cat".
    for it in items:
        assert "cat" not in it.tags
        assert "cat" not in it.caption_path.read_text(encoding="utf-8")
        # "dog" still there.
        assert "dog" in it.tags


def test_removes_image_tag_rows(setup, qapp, monkeypatch):
    _auto_confirm_yes(monkeypatch)
    ctrl = setup
    sess = _open_session()
    try:
        from src.repositories import user_tag_repo
        user_tag_repo.upsert(sess, "cat")
        sess.commit()
        # Sanity: image_tag rows for "cat" exist on every image.
        cat_rows = sess.query(ImageTag).filter_by(tag_text="cat").all()
        assert len(cat_rows) == 3
    finally:
        sess.close()

    ctrl.manual_controller.on_delete_user_tag_from_repo("cat")
    qapp.processEvents()

    sess = _open_session()
    try:
        assert sess.query(ImageTag).filter_by(tag_text="cat").count() == 0
        # "dog" rows still around.
        assert sess.query(ImageTag).filter_by(tag_text="dog").count() == 3
    finally:
        sess.close()


def test_case_insensitive(setup, qapp, monkeypatch):
    """Deleting 'CAT' wipes 'cat' instances too (and vice versa)."""
    _auto_confirm_yes(monkeypatch)
    ctrl = setup
    sess = _open_session()
    try:
        from src.repositories import user_tag_repo
        user_tag_repo.upsert(sess, "Cat")  # stored with capital C
        sess.commit()
    finally:
        sess.close()

    # Caller passes lowercase "cat" — should still find and delete.
    ctrl.manual_controller.on_delete_user_tag_from_repo("cat")
    qapp.processEvents()

    # Items' "cat" tags removed.
    for it in ctrl.collection_model.get_all_items_flat():
        assert "cat" not in [t.lower() for t in it.tags]

    sess = _open_session()
    try:
        # user_tag row gone (COLLATE NOCASE means "Cat"/"cat" reference the
        # same row).
        assert sess.query(UserTag).count() == 0
    finally:
        sess.close()


def test_confirmation_no_is_noop(setup, qapp, monkeypatch):
    _auto_confirm_no(monkeypatch)
    ctrl = setup
    sess = _open_session()
    try:
        from src.repositories import user_tag_repo
        user_tag_repo.upsert(sess, "cat")
        sess.commit()
    finally:
        sess.close()

    ctrl.manual_controller.on_delete_user_tag_from_repo("cat")
    qapp.processEvents()

    # Nothing changed.
    for it in ctrl.collection_model.get_all_items_flat():
        assert "cat" in it.tags
    sess = _open_session()
    try:
        assert sess.query(UserTag).filter_by(name="cat").one_or_none() is not None
    finally:
        sess.close()


def test_does_not_touch_unmatched_rows(setup, qapp, monkeypatch):
    """Deleting the user tag 'cat' must NOT delete unmatched-autotag rows
    whose raw is 'cat' (those are raw tagger output, not user-curated)."""
    _auto_confirm_yes(monkeypatch)
    ctrl = setup
    sess = _open_session()
    try:
        from src.repositories import user_tag_repo, image_tag_repo
        user_tag_repo.upsert(sess, "cat")
        # Attach an unmatched-autotag row to the first image.
        first = ctrl.collection_model.get_all_items_flat()[0]
        image_tag_repo.add_unmatched(
            sess, first.record_id, "cat",
            source_model_id=None, confidence=0.9,
        )
        first.set_unmatched_autotags([("cat", 0.9)])
        sess.commit()
    finally:
        sess.close()

    ctrl.manual_controller.on_delete_user_tag_from_repo("cat")
    qapp.processEvents()

    sess = _open_session()
    try:
        # Unmatched still present (this op is about user_tag, not unmatched).
        assert sess.query(ImageUnmatchedAutotag).count() == 1
    finally:
        sess.close()
    # In-memory unmatched list also untouched.
    assert ctrl.collection_model.get_all_items_flat()[0].has_unmatched_autotag(
        "cat"
    ) is True


def test_unknown_tag_is_noop(setup, qapp, monkeypatch):
    _auto_confirm_yes(monkeypatch)
    ctrl = setup
    # No user_tag named "never_seen". Should be a clean no-op.
    ctrl.manual_controller.on_delete_user_tag_from_repo("never_seen")
    qapp.processEvents()
    # Existing tags untouched.
    for it in ctrl.collection_model.get_all_items_flat():
        assert "cat" in it.tags
        assert "dog" in it.tags
