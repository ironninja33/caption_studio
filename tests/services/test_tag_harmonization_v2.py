"""Phase 2 — new `harmonize` function with state-partitioned return."""
from __future__ import annotations

import pytest

from src.db.schema import AutotagIgnore, Model, UserTag
from src.repositories import (
    autotag_ignore_repo, autotag_mapping_repo, user_tag_repo,
)
from src.services.tag_harmonization_service import (
    HarmonizedRun, harmonize,
)


def test_harmonize_resolves_via_user_tag_name(db_session):
    user_tag_repo.upsert(db_session, "cat")
    user_tag_repo.upsert(db_session, "dog")

    result = harmonize(
        db_session, [("cat", 0.9), ("dog", 0.6), ("noise", 0.5)],
        model_id=None, confidence_threshold=0.4,
    )
    names = {r.display_name for r in result.whitelist}
    assert names == {"cat", "dog"}
    assert {r.raw_tag for r in result.unmatched} == {"noise"}


def test_harmonize_uses_autotag_mapping_first(db_session):
    cat = user_tag_repo.upsert(db_session, "cat")
    user_tag_repo.upsert(db_session, "tabby_cat")    # also on whitelist
    autotag_mapping_repo.upsert(db_session,
                                raw_tag="tabby_cat", user_tag=cat,
                                source_model_id=None)
    result = harmonize(
        db_session, [("tabby_cat", 0.85)],
        model_id=None, confidence_threshold=0.4,
    )
    # Even though 'tabby_cat' matches a user_tag name, the explicit mapping
    # → 'cat' wins.
    assert len(result.whitelist) == 1
    assert result.whitelist[0].display_name == "cat"


def test_harmonize_dedups_whitelist_by_user_tag(db_session):
    cat = user_tag_repo.upsert(db_session, "cat")
    autotag_mapping_repo.upsert(db_session,
                                raw_tag="kitten", user_tag=cat,
                                source_model_id=None)
    autotag_mapping_repo.upsert(db_session,
                                raw_tag="feline", user_tag=cat,
                                source_model_id=None)
    result = harmonize(
        db_session, [("kitten", 0.7), ("feline", 0.85)],
        model_id=None, confidence_threshold=0.4,
    )
    assert len(result.whitelist) == 1
    assert result.whitelist[0].display_name == "cat"
    assert result.whitelist[0].confidence == pytest.approx(0.85)


def test_harmonize_drops_blacklisted_raws(db_session):
    user_tag_repo.upsert(db_session, "cat")
    autotag_ignore_repo.add(db_session, "noise")
    result = harmonize(
        db_session, [("cat", 0.8), ("noise", 0.9)],
        model_id=None, confidence_threshold=0.4,
    )
    assert {r.display_name for r in result.whitelist} == {"cat"}
    assert result.unmatched == []


def test_harmonize_applies_confidence_threshold(db_session):
    user_tag_repo.upsert(db_session, "cat")
    result = harmonize(
        db_session, [("cat", 0.2)],
        model_id=None, confidence_threshold=0.35,
    )
    assert result.whitelist == []
    assert result.unmatched == []
