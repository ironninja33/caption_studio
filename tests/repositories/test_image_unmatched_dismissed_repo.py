"""image_unmatched_dismissed_repo CRUD + cascade tests."""
import pytest

from src.db.schema import ImageRecord
from src.repositories import image_unmatched_dismissed_repo as repo


def _make_image(session, hash_str: str = "h1") -> int:
    rec = ImageRecord(image_hash=hash_str, last_path="/x.jpg")
    session.add(rec)
    session.flush()
    return rec.id


def test_add_idempotent(db_session):
    img_id = _make_image(db_session)
    a = repo.add(db_session, img_id, "long_hair")
    b = repo.add(db_session, img_id, "long_hair")
    db_session.commit()
    assert a.id == b.id
    assert repo.list_lower_for_image(db_session, img_id) == {"long_hair"}


def test_add_empty_raises(db_session):
    img_id = _make_image(db_session)
    with pytest.raises(ValueError):
        repo.add(db_session, img_id, "")
    with pytest.raises(ValueError):
        repo.add(db_session, img_id, "   ")


def test_get_is_case_insensitive(db_session):
    img_id = _make_image(db_session)
    repo.add(db_session, img_id, "Long_Hair")
    db_session.commit()
    assert repo.get(db_session, img_id, "LONG_HAIR") is not None
    assert repo.get(db_session, img_id, "long_hair") is not None


def test_dismissals_are_per_image(db_session):
    a = _make_image(db_session, "ha")
    b = _make_image(db_session, "hb")
    repo.add(db_session, a, "thing")
    db_session.commit()
    assert repo.list_lower_for_image(db_session, a) == {"thing"}
    assert repo.list_lower_for_image(db_session, b) == set()


def test_remove_returns_bool(db_session):
    img_id = _make_image(db_session)
    repo.add(db_session, img_id, "X")
    db_session.commit()
    assert repo.remove(db_session, img_id, "x") is True
    assert repo.remove(db_session, img_id, "x") is False


def test_clear_for_image_returns_count(db_session):
    img_id = _make_image(db_session)
    for n in ("a", "b", "c"):
        repo.add(db_session, img_id, n)
    db_session.commit()
    assert repo.clear_for_image(db_session, img_id) == 3
    assert repo.list_lower_for_image(db_session, img_id) == set()


def test_cascade_on_image_delete(db_session):
    img_id = _make_image(db_session)
    repo.add(db_session, img_id, "tag")
    db_session.commit()

    # Delete the image_record; the FK CASCADE should remove the dismissal.
    db_session.execute(
        ImageRecord.__table__.delete().where(ImageRecord.id == img_id)
    )
    db_session.commit()
    assert repo.list_lower_for_image(db_session, img_id) == set()
