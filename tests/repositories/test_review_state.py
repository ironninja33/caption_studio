"""image_state_repo review-state functions: eligibility, currentness,
staleness on new auto event, bulk query, clear."""
from datetime import datetime, timedelta, timezone

from src.db.schema import ImageRecord
from src.repositories import image_state_repo


def _make_image(session, hash_str: str = "h"):
    rec = ImageRecord(image_hash=hash_str, last_path=f"/{hash_str}.jpg")
    session.add(rec)
    session.flush()
    return rec.id


def test_eligible_false_with_no_auto_event(db_session):
    iid = _make_image(db_session)
    assert not image_state_repo.eligible_for_review(db_session, iid)
    assert not image_state_repo.is_reviewed_current(db_session, iid)


def test_eligible_true_after_autotag(db_session):
    iid = _make_image(db_session)
    image_state_repo.mark_tagged(db_session, iid, origin="autotag")
    db_session.commit()
    assert image_state_repo.eligible_for_review(db_session, iid)
    # But not reviewed-current yet — no review has happened.
    assert not image_state_repo.is_reviewed_current(db_session, iid)


def test_eligible_true_after_autocaption(db_session):
    iid = _make_image(db_session)
    image_state_repo.mark_captioned(db_session, iid, origin="auto")
    db_session.commit()
    assert image_state_repo.eligible_for_review(db_session, iid)


def test_mark_reviewed_makes_it_current(db_session):
    iid = _make_image(db_session)
    image_state_repo.mark_tagged(db_session, iid, origin="autotag")
    image_state_repo.mark_reviewed(db_session, iid)
    db_session.commit()
    assert image_state_repo.is_reviewed_current(db_session, iid)


def test_new_autotag_invalidates_review(db_session):
    iid = _make_image(db_session)
    # First autotag and review.
    image_state_repo.mark_tagged(db_session, iid, origin="autotag")
    image_state_repo.mark_reviewed(db_session, iid)
    db_session.commit()
    assert image_state_repo.is_reviewed_current(db_session, iid)
    # Manually push reviewed_at backward so a fresh "now" autotag clearly
    # post-dates it (avoids relying on millisecond ordering in tests).
    row = image_state_repo.get(db_session, iid)
    row.reviewed_at = datetime.now(timezone.utc) - timedelta(seconds=10)
    db_session.flush()
    # New autotag.
    image_state_repo.mark_tagged(db_session, iid, origin="autotag")
    db_session.commit()
    assert not image_state_repo.is_reviewed_current(db_session, iid)


def test_new_autocaption_invalidates_review(db_session):
    iid = _make_image(db_session)
    image_state_repo.mark_tagged(db_session, iid, origin="autotag")
    image_state_repo.mark_reviewed(db_session, iid)
    db_session.commit()
    row = image_state_repo.get(db_session, iid)
    row.reviewed_at = datetime.now(timezone.utc) - timedelta(seconds=10)
    db_session.flush()
    image_state_repo.mark_captioned(db_session, iid, origin="auto")
    db_session.commit()
    assert not image_state_repo.is_reviewed_current(db_session, iid)


def test_clear_reviewed(db_session):
    iid = _make_image(db_session)
    image_state_repo.mark_tagged(db_session, iid, origin="autotag")
    image_state_repo.mark_reviewed(db_session, iid)
    db_session.commit()
    image_state_repo.clear_reviewed(db_session, iid)
    db_session.commit()
    assert not image_state_repo.is_reviewed_current(db_session, iid)


def test_clear_reviewed_bulk_returns_count(db_session):
    ids = [_make_image(db_session, f"h{i}") for i in range(3)]
    for iid in ids:
        image_state_repo.mark_tagged(db_session, iid, origin="autotag")
        image_state_repo.mark_reviewed(db_session, iid)
    db_session.commit()
    n = image_state_repo.clear_reviewed_bulk(db_session, ids)
    db_session.commit()
    assert n == 3
    for iid in ids:
        assert not image_state_repo.is_reviewed_current(db_session, iid)


def test_bulk_review_status_returns_map(db_session):
    a = _make_image(db_session, "ha")
    b = _make_image(db_session, "hb")
    c = _make_image(db_session, "hc")
    # a: autotagged + reviewed; b: autotagged only; c: nothing.
    image_state_repo.mark_tagged(db_session, a, origin="autotag")
    image_state_repo.mark_reviewed(db_session, a)
    image_state_repo.mark_tagged(db_session, b, origin="autotag")
    db_session.commit()
    status = image_state_repo.bulk_review_status(db_session, [a, b, c])
    assert status == {a: True, b: False, c: False}


def test_user_tag_does_not_make_eligible(db_session):
    """Manual user-tag activity alone never makes an image eligible —
    that's the whole point of the gate."""
    iid = _make_image(db_session)
    image_state_repo.mark_tagged(db_session, iid, origin="user")
    db_session.commit()
    assert not image_state_repo.eligible_for_review(db_session, iid)
