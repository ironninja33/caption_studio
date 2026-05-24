"""image_tag_repo.aggregate_unmatched_for_records +
remove_unmatched_for_raw_across — used by the unmatched-tag dashboard.
"""
from src.db.schema import ImageRecord
from src.repositories import image_tag_repo


def _make_image(session, hash_str: str) -> int:
    rec = ImageRecord(image_hash=hash_str, last_path=f"/{hash_str}.jpg")
    session.add(rec)
    session.flush()
    return rec.id


def test_aggregate_empty_records_returns_empty(db_session):
    assert image_tag_repo.aggregate_unmatched_for_records(db_session, []) == []


def test_aggregate_groups_by_lowercased_raw(db_session):
    a = _make_image(db_session, "a")
    b = _make_image(db_session, "b")
    image_tag_repo.add_unmatched(db_session, a, "Long_Hair", confidence=0.9)
    image_tag_repo.add_unmatched(db_session, b, "long_hair", confidence=0.8)
    image_tag_repo.add_unmatched(db_session, a, "score_9_up", confidence=0.95)
    db_session.commit()

    rows = image_tag_repo.aggregate_unmatched_for_records(db_session, [a, b])
    by_lower = {r.raw_tag.lower(): r for r in rows}
    assert set(by_lower.keys()) == {"long_hair", "score_9_up"}

    lh = by_lower["long_hair"]
    assert lh.count == 2
    # 0.9 + 0.8
    assert abs(lh.sum_confidence - 1.7) < 1e-6
    assert abs(lh.max_confidence - 0.9) < 1e-6


def test_aggregate_sort_desc_by_count_then_max_conf(db_session):
    a = _make_image(db_session, "a")
    b = _make_image(db_session, "b")
    c = _make_image(db_session, "c")
    # rare_high_conf appears once at 0.99
    image_tag_repo.add_unmatched(db_session, a, "rare_high", confidence=0.99)
    # common_low_conf appears 3 times at 0.4 each
    for img in (a, b, c):
        image_tag_repo.add_unmatched(db_session, img, "common_low", confidence=0.4)
    # medium_med appears twice
    image_tag_repo.add_unmatched(db_session, a, "medium", confidence=0.7)
    image_tag_repo.add_unmatched(db_session, b, "medium", confidence=0.8)
    db_session.commit()

    rows = image_tag_repo.aggregate_unmatched_for_records(db_session, [a, b, c])
    names = [r.raw_tag.lower() for r in rows]
    # 3 > 2 > 1, so common_low > medium > rare_high regardless of conf
    assert names == ["common_low", "medium", "rare_high"]


def test_aggregate_records_filter_excludes_other_images(db_session):
    a = _make_image(db_session, "a")
    b = _make_image(db_session, "b")
    image_tag_repo.add_unmatched(db_session, a, "tag", confidence=0.5)
    image_tag_repo.add_unmatched(db_session, b, "tag", confidence=0.5)
    db_session.commit()

    rows = image_tag_repo.aggregate_unmatched_for_records(db_session, [a])
    assert len(rows) == 1
    assert rows[0].count == 1


def test_remove_unmatched_for_raw_across_returns_count(db_session):
    a = _make_image(db_session, "a")
    b = _make_image(db_session, "b")
    c = _make_image(db_session, "c")
    for img in (a, b, c):
        image_tag_repo.add_unmatched(db_session, img, "junk", confidence=0.5)
    image_tag_repo.add_unmatched(db_session, a, "keeper", confidence=0.6)
    db_session.commit()

    n = image_tag_repo.remove_unmatched_for_raw_across(db_session, [a, b, c], "JUNK")
    assert n == 3
    # 'keeper' on image a survives
    rows = image_tag_repo.aggregate_unmatched_for_records(db_session, [a, b, c])
    assert [r.raw_tag.lower() for r in rows] == ["keeper"]


def test_remove_unmatched_empty_inputs_no_op(db_session):
    assert image_tag_repo.remove_unmatched_for_raw_across(db_session, [], "x") == 0
    a = _make_image(db_session, "a")
    image_tag_repo.add_unmatched(db_session, a, "x", confidence=0.5)
    db_session.commit()
    assert image_tag_repo.remove_unmatched_for_raw_across(db_session, [a], "") == 0
