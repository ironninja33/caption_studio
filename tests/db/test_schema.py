"""Phase 1 schema tests."""
import pytest
from sqlalchemy.exc import IntegrityError

from src.db.schema import (
    UserTag, AutotagMapping, Model, ImageRecord, ImageTag,
    ImageCaptionCurrent,
)


def test_user_tag_case_insensitive_unique(db_session):
    db_session.add(UserTag(name="Cat"))
    db_session.commit()
    db_session.add(UserTag(name="cat"))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_autotag_mapping_partial_unique_for_null_scope(db_session):
    ut1 = UserTag(name="cat"); db_session.add(ut1)
    ut2 = UserTag(name="kitten"); db_session.add(ut2)
    db_session.commit()

    db_session.add(AutotagMapping(raw_tag="cute_cat", user_tag_id=ut1.id,
                                  source_model_id=None))
    db_session.commit()

    db_session.add(AutotagMapping(raw_tag="cute_cat", user_tag_id=ut2.id,
                                  source_model_id=None))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_autotag_mapping_per_model_rows_allowed(db_session):
    """Same raw_tag with different non-NULL model ids should coexist."""
    ut = UserTag(name="cat"); db_session.add(ut)
    m1 = Model(kind="tag", provider="huggingface", name="a")
    m2 = Model(kind="tag", provider="huggingface", name="b")
    db_session.add_all([m1, m2])
    db_session.commit()
    db_session.add(AutotagMapping(raw_tag="cute_cat", user_tag_id=ut.id,
                                  source_model_id=m1.id))
    db_session.add(AutotagMapping(raw_tag="cute_cat", user_tag_id=ut.id,
                                  source_model_id=m2.id))
    db_session.commit()


def test_fk_cascade_image_record_to_tags(db_session):
    rec = ImageRecord(image_hash="abc")
    db_session.add(rec)
    db_session.commit()
    db_session.add(ImageTag(image_id=rec.id, tag_text="x",
                            position=0, origin="user"))
    db_session.add(ImageCaptionCurrent(image_id=rec.id, text="cap",
                                       origin="user"))
    db_session.commit()
    db_session.delete(rec)
    db_session.commit()
    # Cascade should have wiped both rows.
    assert db_session.query(ImageTag).count() == 0
    assert db_session.query(ImageCaptionCurrent).count() == 0


def test_image_tag_origin_check(db_session):
    rec = ImageRecord(image_hash="z"); db_session.add(rec); db_session.commit()
    db_session.add(ImageTag(image_id=rec.id, tag_text="x", position=0,
                            origin="not_a_real_origin"))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_model_kind_check(db_session):
    db_session.add(Model(kind="bogus", provider="huggingface", name="x"))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()
