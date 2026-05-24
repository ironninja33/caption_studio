"""Phase 1 repository tests."""
import pytest

from src.db.schema import UserTag, AutotagMapping, Model
from src.repositories import (
    user_tag_repo,
    autotag_mapping_repo,
    image_record_repo,
    image_state_repo,
    model_repo,
    image_tag_repo,
    image_caption_repo,
)


# ----- user_tag -----------------------------------------------------------

def test_user_tag_upsert_case_insensitive(db_session):
    a = user_tag_repo.upsert(db_session, "Cat")
    b = user_tag_repo.upsert(db_session, "cat")
    assert a.id == b.id
    assert a.name == "Cat"  # stored case is first-seen


def test_user_tag_upsert_strips(db_session):
    r = user_tag_repo.upsert(db_session, "  dog  ")
    assert r.name == "dog"


def test_user_tag_upsert_empty_raises(db_session):
    with pytest.raises(ValueError):
        user_tag_repo.upsert(db_session, "")


def test_user_tag_count_and_listing(db_session):
    user_tag_repo.upsert(db_session, "a")
    user_tag_repo.upsert(db_session, "b")
    assert user_tag_repo.count(db_session) == 2
    assert user_tag_repo.all_names(db_session) == ["a", "b"]


def test_user_tag_rename(db_session):
    user_tag_repo.upsert(db_session, "old")
    assert user_tag_repo.rename(db_session, "old", "new") is True
    assert user_tag_repo.get_by_name(db_session, "new") is not None
    assert user_tag_repo.get_by_name(db_session, "old") is None


def test_user_tag_rename_collision_returns_false(db_session):
    user_tag_repo.upsert(db_session, "a")
    user_tag_repo.upsert(db_session, "b")
    assert user_tag_repo.rename(db_session, "a", "b") is False
    # Both still exist.
    assert user_tag_repo.count(db_session) == 2


def test_user_tag_delete_cascades_mappings(db_session):
    ut = user_tag_repo.upsert(db_session, "x")
    autotag_mapping_repo.upsert(db_session, raw_tag="raw_x", user_tag=ut)
    user_tag_repo.delete(db_session, "x")
    assert db_session.query(AutotagMapping).count() == 0


# ----- autotag_mapping ----------------------------------------------------

def test_autotag_mapping_null_scope_is_global(db_session):
    ut = user_tag_repo.upsert(db_session, "cat")
    autotag_mapping_repo.upsert(db_session, raw_tag="cute_cat", user_tag=ut)
    # No model row required.
    out = autotag_mapping_repo.lookup_all(db_session, ["cute_cat"], model_id=42)
    assert out == {"cute_cat": "cat"}
    out2 = autotag_mapping_repo.lookup_all(db_session, ["cute_cat"], model_id=None)
    assert out2 == {"cute_cat": "cat"}


def test_autotag_mapping_upsert_idempotent(db_session):
    ut = user_tag_repo.upsert(db_session, "cat")
    a = autotag_mapping_repo.upsert(db_session, raw_tag="r", user_tag=ut)
    b = autotag_mapping_repo.upsert(db_session, raw_tag="r", user_tag=ut)
    assert a.id == b.id


def test_autotag_mapping_model_scoped_wins(db_session):
    ut1 = user_tag_repo.upsert(db_session, "global")
    ut2 = user_tag_repo.upsert(db_session, "model_specific")
    m = Model(kind="tag", provider="huggingface", name="x")
    db_session.add(m); db_session.commit()
    autotag_mapping_repo.upsert(db_session, raw_tag="cat",
                                user_tag=ut1, source_model_id=None)
    autotag_mapping_repo.upsert(db_session, raw_tag="cat",
                                user_tag=ut2, source_model_id=m.id)
    # When querying with the specific model id, the model-scoped row wins.
    out = autotag_mapping_repo.lookup_all(db_session, ["cat"], model_id=m.id)
    assert out == {"cat": "model_specific"}
    # When querying without a model, only the NULL fallback is reachable.
    out_null = autotag_mapping_repo.lookup_all(db_session, ["cat"], model_id=None)
    assert out_null == {"cat": "global"}


# ----- image_record + state ----------------------------------------------

def test_image_record_upsert(db_session, tmp_path):
    p = tmp_path / "x.png"
    p.write_bytes(b"")
    rec1 = image_record_repo.upsert(db_session, image_hash="h1", path=p,
                                    width=10, height=20)
    rec2 = image_record_repo.upsert(db_session, image_hash="h1", path=p)
    assert rec1.id == rec2.id
    assert rec2.last_path == str(p)
    assert rec2.first_seen_at == rec1.first_seen_at


def test_image_state_mark_tagged(db_session):
    from src.db.schema import ImageRecord
    rec = ImageRecord(image_hash="x"); db_session.add(rec); db_session.commit()
    image_state_repo.mark_tagged(db_session, rec.id, origin="user")
    assert image_state_repo.is_tagged(db_session, rec.id) is True


# ----- model_repo ---------------------------------------------------------

def test_register_tag_model_idempotent_and_card_default_frozen(db_session):
    m1 = model_repo.register_tag_model(
        db_session, "SmilingWolf/wd-eva02", card_default_confidence=0.35
    )
    assert m1.default_confidence == 0.35
    assert m1.card_default_confidence == 0.35

    # User override.
    model_repo.set_default_confidence(db_session, m1.id, 0.50)
    db_session.refresh(m1)
    assert m1.default_confidence == 0.50
    assert m1.card_default_confidence == 0.35

    # Re-register: card default unchanged, user default preserved.
    m2 = model_repo.register_tag_model(
        db_session, "SmilingWolf/wd-eva02", card_default_confidence=0.35
    )
    assert m2.id == m1.id
    assert m2.default_confidence == 0.50
    assert m2.card_default_confidence == 0.35

    # Reset restores from card.
    model_repo.reset_default_confidence(db_session, m1.id)
    db_session.refresh(m1)
    assert m1.default_confidence == 0.35


# ----- image_tag_repo with revision cap ----------------------------------

def test_image_tag_replace_creates_revision_and_caps(db_session):
    from src.db.schema import ImageRecord, ImageTagRevision
    rec = ImageRecord(image_hash="x"); db_session.add(rec); db_session.commit()
    # Initial set (no revision because nothing prior).
    image_tag_repo.replace_all(db_session, rec.id,
                               [{"tag_text": "t1", "origin": "user"}])
    assert db_session.query(ImageTagRevision).count() == 0

    # Push 7 more replacements; revision table should cap at 5.
    for i in range(7):
        image_tag_repo.replace_all(db_session, rec.id,
                                   [{"tag_text": f"t{i+2}", "origin": "user"}])
    assert db_session.query(ImageTagRevision).count() == 5


def test_image_caption_revision_cap(db_session):
    from src.db.schema import ImageRecord, ImageCaptionRevision
    rec = ImageRecord(image_hash="x"); db_session.add(rec); db_session.commit()
    image_caption_repo.upsert(db_session, rec.id, "c0", origin="user")
    for i in range(7):
        image_caption_repo.upsert(db_session, rec.id, f"c{i+1}", origin="user")
    assert db_session.query(ImageCaptionRevision).count() == 5


# ----- unmatched autotag --------------------------------------------------

def test_unmatched_add_and_remove(db_session):
    from src.db.schema import ImageRecord
    rec = ImageRecord(image_hash="x"); db_session.add(rec); db_session.commit()
    image_tag_repo.add_unmatched(db_session, rec.id, "foo_raw")
    assert len(image_tag_repo.list_unmatched(db_session, rec.id)) == 1
    # Idempotent.
    image_tag_repo.add_unmatched(db_session, rec.id, "foo_raw")
    assert len(image_tag_repo.list_unmatched(db_session, rec.id)) == 1
    # Remove.
    image_tag_repo.remove_unmatched(db_session, rec.id, "foo_raw")
    assert image_tag_repo.list_unmatched(db_session, rec.id) == []
