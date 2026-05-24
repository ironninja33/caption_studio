"""When the user picks "Rename All in Dataset" on a tag, the system keeps
both the dataset and the DB in sync — in particular, any autotag_mapping
row whose raw_tag equals the renamed tag is re-pointed to the new user_tag
(so the next tagger run that emits the old raw still auto-matches).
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
    for i in range(2):
        Image.new("RGB", (8, 8), (30 + i * 80, 100, 50)).save(data / f"img{i}.png")
        (data / f"img{i}.txt").write_text(
            "cat, fluffy, A caption.", encoding="utf-8",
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


def _mapping_user_tag(sess, raw_tag: str) -> str | None:
    """Return the user_tag.name that raw_tag maps to (NULL-scoped), or None."""
    from src.repositories import autotag_mapping_repo
    found = autotag_mapping_repo.lookup_all(sess, [raw_tag], model_id=None)
    return found.get(raw_tag) if found else None


# ---- .txt + tag_vocab basics ---------------------------------------------

def test_rename_all_rewrites_txt_files(setup, qapp):
    ctrl = setup
    items = ctrl.collection_model.get_all_items_flat()
    ctrl.manual_controller.on_tag_rename_all("cat", "feline")
    qapp.processEvents()
    for it in items:
        assert "cat" not in it.tags
        assert "feline" in it.tags
        text = it.caption_path.read_text(encoding="utf-8")
        assert "feline" in text
        assert "cat" not in text.split(",")  # no bare "cat" left


# ---- user_tag rename / merge ---------------------------------------------

def test_user_tag_renamed_when_target_didnt_exist(setup, qapp):
    ctrl = setup
    sess = _open_session()
    try:
        from src.repositories import user_tag_repo
        user_tag_repo.upsert(sess, "cat")
        sess.commit()
    finally:
        sess.close()

    ctrl.manual_controller.on_tag_rename_all("cat", "feline")
    qapp.processEvents()

    sess = _open_session()
    try:
        assert sess.query(UserTag).filter_by(name="cat").one_or_none() is None
        assert sess.query(UserTag).filter_by(name="feline").one_or_none() is not None
    finally:
        sess.close()


def test_user_tag_merged_when_target_existed(setup, qapp):
    """Target already exists → merge_into re-points mappings + image_tag,
    deletes the source row. Only one user_tag with the target name remains."""
    ctrl = setup
    sess = _open_session()
    try:
        from src.repositories import user_tag_repo, autotag_mapping_repo
        src_ut = user_tag_repo.upsert(sess, "cat")
        user_tag_repo.upsert(sess, "feline")
        # A mapping pointing at the source.
        autotag_mapping_repo.upsert(
            sess, raw_tag="kitten", user_tag=src_ut,
        )
        sess.commit()
    finally:
        sess.close()

    ctrl.manual_controller.on_tag_rename_all("cat", "feline")
    qapp.processEvents()

    sess = _open_session()
    try:
        # Source row gone, target row remains.
        assert sess.query(UserTag).filter_by(name="cat").one_or_none() is None
        feline = sess.query(UserTag).filter_by(name="feline").one()
        # kitten mapping re-pointed to feline.
        assert _mapping_user_tag(sess, "kitten") == "feline"
    finally:
        sess.close()


# ---- raw_tag mapping creation ---------------------------------------------

def test_rename_creates_explicit_mapping_for_old_raw(setup, qapp):
    """Even when no prior autotag_mapping for raw='cat' existed, after the
    rename a (raw_tag='cat' → user_tag='feline') mapping is created so
    future tagger output of 'cat' auto-matches 'feline'."""
    ctrl = setup
    sess = _open_session()
    try:
        from src.repositories import user_tag_repo
        user_tag_repo.upsert(sess, "cat")
        sess.commit()
        # Sanity: no mapping exists yet.
        assert _mapping_user_tag(sess, "cat") is None
    finally:
        sess.close()

    ctrl.manual_controller.on_tag_rename_all("cat", "feline")
    qapp.processEvents()

    sess = _open_session()
    try:
        # raw='cat' now points at user_tag='feline'.
        assert _mapping_user_tag(sess, "cat") == "feline"
    finally:
        sess.close()


def test_rename_repoints_existing_mapping_for_old_raw(setup, qapp):
    """If a mapping (raw='cat' → user_tag='cat') already existed (e.g. from
    a prior "Add as-is" flow), the rename must end with raw='cat' pointing
    at the new user_tag 'feline', not the deleted 'cat'."""
    ctrl = setup
    sess = _open_session()
    try:
        from src.repositories import user_tag_repo, autotag_mapping_repo
        cat = user_tag_repo.upsert(sess, "cat")
        autotag_mapping_repo.upsert(sess, raw_tag="cat", user_tag=cat)
        sess.commit()
        assert _mapping_user_tag(sess, "cat") == "cat"
    finally:
        sess.close()

    ctrl.manual_controller.on_tag_rename_all("cat", "feline")
    qapp.processEvents()

    sess = _open_session()
    try:
        assert _mapping_user_tag(sess, "cat") == "feline"
    finally:
        sess.close()


def test_rename_preserves_other_mappings(setup, qapp):
    """Mappings whose user_tag was the renamed one follow the rename;
    unrelated mappings stay put."""
    ctrl = setup
    sess = _open_session()
    try:
        from src.repositories import user_tag_repo, autotag_mapping_repo
        cat = user_tag_repo.upsert(sess, "cat")
        dog = user_tag_repo.upsert(sess, "dog")
        autotag_mapping_repo.upsert(sess, raw_tag="kitten", user_tag=cat)
        autotag_mapping_repo.upsert(sess, raw_tag="puppy", user_tag=dog)
        sess.commit()
    finally:
        sess.close()

    ctrl.manual_controller.on_tag_rename_all("cat", "feline")
    qapp.processEvents()

    sess = _open_session()
    try:
        assert _mapping_user_tag(sess, "kitten") == "feline"  # followed rename
        assert _mapping_user_tag(sess, "puppy") == "dog"      # untouched
        assert _mapping_user_tag(sess, "cat") == "feline"     # new explicit
    finally:
        sess.close()


# ---- unmatched promotion via rename --------------------------------------

def test_rename_auto_promotes_existing_unmatched_with_same_raw(setup, qapp):
    """Pre-existing image_unmatched_autotag rows whose raw matches the old
    name are auto-promoted to the new name (using the cross-dataset helper)."""
    ctrl = setup
    items = ctrl.collection_model.get_all_items_flat()
    sess = _open_session()
    try:
        from src.repositories import user_tag_repo, image_tag_repo
        user_tag_repo.upsert(sess, "cat")
        # Attach unmatched raw="cat" to both images.
        for it in items:
            it.set_unmatched_autotags([("cat", 0.9)])
            image_tag_repo.add_unmatched(
                sess, it.record_id, "cat",
                source_model_id=None, confidence=0.9,
            )
        sess.commit()
    finally:
        sess.close()

    ctrl.manual_controller.on_tag_rename_all("cat", "feline")
    qapp.processEvents()

    # Unmatched gone (memory + DB), tag promoted to "feline" on every item.
    for it in items:
        assert not it.has_unmatched_autotag("cat")
        assert "feline" in it.user_tags
    sess = _open_session()
    try:
        assert sess.query(ImageUnmatchedAutotag).count() == 0
    finally:
        sess.close()


# ---- case-only rename ----------------------------------------------------

def test_case_only_rename(setup, qapp):
    ctrl = setup
    sess = _open_session()
    try:
        from src.repositories import user_tag_repo
        user_tag_repo.upsert(sess, "cat")  # lowercase
        sess.commit()
    finally:
        sess.close()
    ctrl.manual_controller.on_tag_rename_all("cat", "Cat")
    qapp.processEvents()
    sess = _open_session()
    try:
        rows = sess.query(UserTag).all()
        # Exactly one user_tag row (COLLATE NOCASE → same row, renamed).
        assert len(rows) == 1
        assert rows[0].name == "Cat"
        # Mapping for raw "cat" upserted with the new casing target.
        assert _mapping_user_tag(sess, "cat") == "Cat"
    finally:
        sess.close()
