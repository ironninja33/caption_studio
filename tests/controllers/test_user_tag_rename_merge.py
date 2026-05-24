"""Phase 6.x: rename / merge a user tag via the harmonization tab.

Covers the repository merge_into helper and the AppController routing that
applies the rename to the in-memory open dataset.
"""
from pathlib import Path

import pytest
from PIL import Image

from src.db.schema import (
    UserTag, AutotagMapping, ImageRecord, ImageTag, Model,
)
from src.models.caption_item import CaptionItem
from src.repositories import (
    user_tag_repo, autotag_mapping_repo, image_tag_repo,
)


# ----- merge_into repository behavior -----------------------------------

def test_merge_into_repoints_mappings(db_session):
    src = user_tag_repo.upsert(db_session, "Cat")
    dst = user_tag_repo.upsert(db_session, "kitten")
    autotag_mapping_repo.upsert(db_session, raw_tag="cute_cat", user_tag=src)
    autotag_mapping_repo.upsert(db_session, raw_tag="domesticated_cat", user_tag=src)
    db_session.commit()

    ok = user_tag_repo.merge_into(db_session, "Cat", "kitten")
    db_session.commit()

    assert ok is True
    assert user_tag_repo.get_by_name(db_session, "Cat") is None
    # Both mappings now point at kitten.
    mappings = autotag_mapping_repo.list_all(db_session)
    assert sorted(m.raw_tag for m, _ut in mappings) == ["cute_cat", "domesticated_cat"]
    assert all(ut.name == "kitten" for _m, ut in mappings)


def test_merge_into_drops_colliding_null_scoped_mapping(db_session):
    src = user_tag_repo.upsert(db_session, "Cat")
    dst = user_tag_repo.upsert(db_session, "kitten")
    # Same raw_tag exists for BOTH source and destination — collision.
    autotag_mapping_repo.upsert(db_session, raw_tag="cute", user_tag=src)
    autotag_mapping_repo.upsert(db_session, raw_tag="cute", user_tag=dst)
    db_session.commit()

    user_tag_repo.merge_into(db_session, "Cat", "kitten")
    db_session.commit()

    # Exactly one mapping for "cute", pointing at kitten (target wins).
    mappings = autotag_mapping_repo.list_all(db_session)
    cute_rows = [(m, ut) for m, ut in mappings if m.raw_tag == "cute"]
    assert len(cute_rows) == 1
    assert cute_rows[0][1].name == "kitten"


def test_merge_into_repoints_image_tag_rows(db_session):
    src = user_tag_repo.upsert(db_session, "Cat")
    dst = user_tag_repo.upsert(db_session, "kitten")
    rec = ImageRecord(image_hash="x"); db_session.add(rec); db_session.commit()
    db_session.add(ImageTag(
        image_id=rec.id, tag_text="Cat", position=0,
        origin="autotag-harmonized", user_tag_id=src.id,
    ))
    db_session.commit()

    user_tag_repo.merge_into(db_session, "Cat", "kitten")
    db_session.commit()

    row = db_session.query(ImageTag).one()
    assert row.user_tag_id == dst.id


def test_pure_case_rename_does_not_lose_row(db_session):
    """`Cat` → `cat` is a case-only change against the same row."""
    src = user_tag_repo.upsert(db_session, "Cat")
    # No collision (COLLATE NOCASE means "Cat" and "cat" already refer to
    # the same row).
    user_tag_repo.merge_into(db_session, "Cat", "cat")
    db_session.commit()

    rows = list(db_session.query(UserTag).all())
    assert len(rows) == 1
    assert rows[0].name == "cat"


def test_merge_into_unknown_source_returns_false(db_session):
    user_tag_repo.upsert(db_session, "kitten")
    db_session.commit()
    assert user_tag_repo.merge_into(db_session, "nope", "kitten") is False


# ----- AppController.on_user_tag_renamed dataset propagation -----------

def _make_item(tmp_path: Path, name: str, content: str) -> CaptionItem:
    img = tmp_path / f"{name}.png"
    Image.new("RGB", (8, 8)).save(img)
    (tmp_path / f"{name}.txt").write_text(content, encoding="utf-8")
    return CaptionItem(img, "sub")


def test_app_controller_rename_propagates_to_open_dataset(qapp, tmp_path, monkeypatch):
    from src.models.settings import AppSettings
    from src.db import engine as db_engine

    config = tmp_path / "config"
    monkeypatch.setattr(AppSettings, "CONFIG_DIR", config)
    monkeypatch.setattr(AppSettings, "SETTINGS_FILE", config / "settings.json")
    monkeypatch.setattr(AppSettings, "GEMINI_PROMPTS_DIR", config / "g")
    monkeypatch.setattr(AppSettings, "HF_PROMPTS_DIR", config / "h")
    AppSettings._instance = None
    db_engine.reset_for_tests()

    # Suppress the first-run onboarding QTimer — otherwise its singleShot
    # fires after the test ends and crashes the next test.
    settings = AppSettings.instance()
    settings.user_tag_onboarding_dismissed = True
    settings.save()

    from src.views.main_window import MainWindow
    from src.controllers.app_controller import AppController
    mw = MainWindow()
    ctrl = AppController(mw)

    item1 = _make_item(tmp_path, "a", "cat, fluffy, A photo.")
    item2 = _make_item(tmp_path, "b", "cat_ears, kitten, A photo.")
    ctrl.collection_model.set_all_items({"sub": [item1, item2]})

    # Pure rename "cat" → "feline" (no merge — target doesn't exist).
    ctrl._on_user_tag_renamed("cat", "feline")

    # Item 1 had "cat" → now "feline". Item 2 had "cat_ears" (different tag,
    # unaffected) and "kitten" (untouched).
    assert "feline" in item1.tags
    assert "cat" not in item1.tags
    assert "cat_ears" in item2.tags  # not renamed
    assert "kitten" in item2.tags

    # Merge case: now rename "kitten" → "feline" on item 2. "feline" doesn't
    # exist on item 2 yet, so it just renames. But add "feline" to item 2
    # first to exercise the dedupe path.
    item2.tags = ["cat_ears", "feline", "kitten"]
    ctrl._on_user_tag_renamed("kitten", "feline")
    # The dedupe keeps a single "feline".
    assert item2.tags.count("feline") == 1
    assert "kitten" not in item2.tags

    AppSettings._instance = None
    db_engine.reset_for_tests()
