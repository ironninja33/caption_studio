"""Exact-name fallback in TagHarmonizationService.

A raw tag whose name matches a `user_tag` row (case-insensitive) is matched
even without an explicit `autotag_mapping`. Explicit mappings still win
when present.
"""
from src.repositories import user_tag_repo, autotag_mapping_repo
from src.services import tag_harmonization_service as svc


def test_exact_name_match_without_explicit_mapping(db_session):
    user_tag_repo.upsert(db_session, "cat")
    result = svc.apply(
        db_session, [("cat", 0.9)],
        model_id=None, harmonize=True, confidence_threshold=0.0,
    )
    assert result.matched == [("cat", 0.9)]
    assert result.unmatched == []


def test_exact_name_match_is_case_insensitive(db_session):
    """Stored user_tag 'Cat' (capital C) matches a raw 'cat' from the tagger."""
    user_tag_repo.upsert(db_session, "Cat")
    result = svc.apply(
        db_session, [("cat", 0.7)],
        model_id=None, harmonize=True, confidence_threshold=0.0,
    )
    assert result.matched == [("Cat", 0.7)]  # canonical casing preserved


def test_explicit_mapping_overrides_name_match(db_session):
    """If there's both a user_tag named 'cute_cat' AND an explicit mapping
    'cute_cat → cat', the mapping wins."""
    cute = user_tag_repo.upsert(db_session, "cute_cat")
    cat = user_tag_repo.upsert(db_session, "cat")
    autotag_mapping_repo.upsert(db_session, raw_tag="cute_cat", user_tag=cat)
    result = svc.apply(
        db_session, [("cute_cat", 0.95)],
        model_id=None, harmonize=True, confidence_threshold=0.0,
    )
    assert result.matched == [("cat", 0.95)]


def test_no_user_tag_no_mapping_falls_to_unmatched(db_session):
    """Raw with neither explicit mapping nor matching user tag → unmatched."""
    result = svc.apply(
        db_session, [("nope", 0.9)],
        model_id=None, harmonize=True, confidence_threshold=0.0,
    )
    assert result.matched == []
    assert result.unmatched == [("nope", 0.9)]


def test_mixed_explicit_and_name_match(db_session):
    """Several raws: some explicit-mapped, some name-matched, some unmatched."""
    cat = user_tag_repo.upsert(db_session, "cat")
    dog = user_tag_repo.upsert(db_session, "dog")
    user_tag_repo.upsert(db_session, "bird")
    autotag_mapping_repo.upsert(db_session, raw_tag="kitten", user_tag=cat)

    result = svc.apply(
        db_session,
        [("kitten", 0.9),  # explicit → cat
         ("dog", 0.8),      # name match → dog
         ("bird", 0.7),     # name match → bird
         ("alien", 0.5)],   # unmatched
        model_id=None, harmonize=True, confidence_threshold=0.0,
    )
    matched_names = [n for n, _ in result.matched]
    assert set(matched_names) == {"cat", "dog", "bird"}
    assert result.unmatched == [("alien", 0.5)]


def test_dedup_when_two_raws_name_match_same_user_tag(db_session):
    """If 'cat' and 'Cat' (both raws from the tagger) both name-match the
    same user_tag, dedup to one row at the max confidence."""
    user_tag_repo.upsert(db_session, "cat")
    result = svc.apply(
        db_session, [("cat", 0.6), ("Cat", 0.95)],
        model_id=None, harmonize=True, confidence_threshold=0.0,
    )
    assert len(result.matched) == 1
    name, conf = result.matched[0]
    assert name.lower() == "cat"
    assert conf == 0.95
