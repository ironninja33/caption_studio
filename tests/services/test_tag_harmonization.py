"""Phase 2 TagHarmonizationService tests.

After the tag-ordering-by-probability change, matched + unmatched both come
back as `list[tuple[name, confidence]]` sorted DESC by confidence.
"""
from src.repositories import user_tag_repo, autotag_mapping_repo
from src.services import tag_harmonization_service as svc


def test_harmonize_off_passes_through(db_session):
    raw = [("cute_cat", 0.9), ("low_conf", 0.1)]
    result = svc.apply(db_session, raw, model_id=None, harmonize=False,
                       confidence_threshold=0.35)
    assert result.matched == [("cute_cat", 0.9)]
    assert result.unmatched == []


def test_harmonize_off_sorts_desc(db_session):
    raw = [("a", 0.3), ("b", 0.9), ("c", 0.5)]
    result = svc.apply(db_session, raw, model_id=None, harmonize=False,
                       confidence_threshold=0.0)
    assert [n for n, _ in result.matched] == ["b", "c", "a"]


def test_harmonize_on_with_mapping(db_session):
    ut = user_tag_repo.upsert(db_session, "cat")
    autotag_mapping_repo.upsert(db_session, raw_tag="cute_cat", user_tag=ut)
    result = svc.apply(db_session, [("cute_cat", 0.9), ("unknown", 0.8)],
                       model_id=None, harmonize=True, confidence_threshold=0.35)
    assert result.matched == [("cat", 0.9)]
    assert result.unmatched == [("unknown", 0.8)]


def test_dedup_of_matched_keeps_max_confidence(db_session):
    """Two raws that map to the same user_tag → one row, holding the max."""
    ut = user_tag_repo.upsert(db_session, "cat")
    autotag_mapping_repo.upsert(db_session, raw_tag="cute_cat", user_tag=ut)
    autotag_mapping_repo.upsert(db_session, raw_tag="kitty", user_tag=ut)
    result = svc.apply(db_session,
                       [("cute_cat", 0.9), ("kitty", 0.55)],
                       model_id=None, harmonize=True, confidence_threshold=0.35)
    assert result.matched == [("cat", 0.9)]


def test_threshold_filters_before_lookup(db_session):
    ut = user_tag_repo.upsert(db_session, "cat")
    autotag_mapping_repo.upsert(db_session, raw_tag="cute_cat", user_tag=ut)
    result = svc.apply(db_session, [("cute_cat", 0.10)],
                       model_id=None, harmonize=True, confidence_threshold=0.35)
    assert result.matched == []
    assert result.unmatched == []


def test_cross_model_global_mapping(db_session):
    """Same NULL-scoped rule resolves for any tagger model id."""
    ut = user_tag_repo.upsert(db_session, "cat")
    autotag_mapping_repo.upsert(db_session, raw_tag="cute_cat", user_tag=ut,
                                source_model_id=None)
    for model_id in (1, 2, 999, None):
        result = svc.apply(db_session, [("cute_cat", 0.9)],
                           model_id=model_id, harmonize=True,
                           confidence_threshold=0.35)
        assert result.matched == [("cat", 0.9)]


def test_matched_sorted_desc_by_confidence(db_session):
    """Multiple distinct user tags returned in DESC confidence order."""
    a = user_tag_repo.upsert(db_session, "alpha")
    b = user_tag_repo.upsert(db_session, "bravo")
    c = user_tag_repo.upsert(db_session, "charlie")
    autotag_mapping_repo.upsert(db_session, raw_tag="raw_a", user_tag=a)
    autotag_mapping_repo.upsert(db_session, raw_tag="raw_b", user_tag=b)
    autotag_mapping_repo.upsert(db_session, raw_tag="raw_c", user_tag=c)
    result = svc.apply(
        db_session,
        [("raw_a", 0.3), ("raw_b", 0.95), ("raw_c", 0.6)],
        model_id=None, harmonize=True, confidence_threshold=0.0,
    )
    assert [n for n, _ in result.matched] == ["bravo", "charlie", "alpha"]


def test_unmatched_sorted_desc_by_confidence(db_session):
    result = svc.apply(
        db_session,
        [("low_x", 0.4), ("hi_y", 0.95), ("mid_z", 0.6)],
        model_id=None, harmonize=True, confidence_threshold=0.0,
    )
    assert [r for r, _ in result.unmatched] == ["hi_y", "mid_z", "low_x"]
