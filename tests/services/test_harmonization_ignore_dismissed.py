"""tag_harmonization_service.apply: ignored + per-image dismissed
filters. These run before threshold + harmonize logic so dropped raws
do not surface as either matched or unmatched."""
from src.db.schema import ImageRecord
from src.repositories import (
    autotag_ignore_repo,
    autotag_mapping_repo,
    image_unmatched_dismissed_repo,
    user_tag_repo,
)
from src.services import tag_harmonization_service


def test_apply_drops_ignored_raws(db_session):
    autotag_ignore_repo.add(db_session, "junk")
    db_session.commit()

    result = tag_harmonization_service.apply(
        db_session,
        [("good", 0.9), ("JUNK", 0.95), ("other", 0.6)],
        model_id=None,
        harmonize=True,
    )
    seen = {t for t, _ in result.matched} | {t for t, _ in result.unmatched}
    assert "junk" not in {s.lower() for s in seen}


def test_apply_drops_dismissed_for_image(db_session):
    rec = ImageRecord(image_hash="h1", last_path="/x.jpg")
    db_session.add(rec)
    db_session.flush()
    image_unmatched_dismissed_repo.add(db_session, rec.id, "long_hair")
    db_session.commit()

    result = tag_harmonization_service.apply(
        db_session,
        [("long_hair", 0.9), ("short_hair", 0.85)],
        model_id=None,
        harmonize=True,
        image_id=rec.id,
    )
    seen = {t for t, _ in result.unmatched} | {t for t, _ in result.matched}
    assert "long_hair" not in {s.lower() for s in seen}
    assert any(t.lower() == "short_hair" for t, _ in result.unmatched)


def test_dismissed_does_not_affect_other_image(db_session):
    a = ImageRecord(image_hash="ha", last_path="/a.jpg")
    b = ImageRecord(image_hash="hb", last_path="/b.jpg")
    db_session.add_all([a, b])
    db_session.flush()
    image_unmatched_dismissed_repo.add(db_session, a.id, "thing")
    db_session.commit()

    # Image a: 'thing' dropped.
    ra = tag_harmonization_service.apply(
        db_session, [("thing", 0.9)],
        model_id=None, harmonize=True, image_id=a.id,
    )
    assert ra.matched == [] and ra.unmatched == []

    # Image b: 'thing' still surfaces (as unmatched).
    rb = tag_harmonization_service.apply(
        db_session, [("thing", 0.9)],
        model_id=None, harmonize=True, image_id=b.id,
    )
    assert any(t == "thing" for t, _ in rb.unmatched)


def test_dismissed_does_not_apply_without_image_id(db_session):
    """Sanity: passing image_id=None skips the dismissal check entirely."""
    a = ImageRecord(image_hash="ha", last_path="/a.jpg")
    db_session.add(a)
    db_session.flush()
    image_unmatched_dismissed_repo.add(db_session, a.id, "thing")
    db_session.commit()

    r = tag_harmonization_service.apply(
        db_session, [("thing", 0.9)],
        model_id=None, harmonize=True, image_id=None,
    )
    assert any(t == "thing" for t, _ in r.unmatched)


def test_ignore_runs_before_mapping(db_session):
    """If a raw is ignored AND has a mapping, the ignore wins. Otherwise
    a user could be surprised by an ignored tag showing up as matched."""
    cat = user_tag_repo.upsert(db_session, "cat")
    autotag_mapping_repo.upsert(
        db_session, raw_tag="kitty", user_tag=cat, source_model_id=None,
    )
    autotag_ignore_repo.add(db_session, "kitty")
    db_session.commit()

    r = tag_harmonization_service.apply(
        db_session, [("kitty", 0.9)],
        model_id=None, harmonize=True,
    )
    assert r.matched == [] and r.unmatched == []
