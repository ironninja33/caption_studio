"""tag_state_service — cross-image + per-image transitions."""
from __future__ import annotations

import pytest

from src.db.schema import ImageRecord, Model, UserTag
from src.repositories import (
    autotag_ignore_repo, autotag_mapping_repo,
    image_tag_lineage_repo, image_tag_repo, user_tag_repo,
)
from src.repositories.image_tag_repo import (
    STATE_INDIV_ACCEPTED, STATE_INDIV_BLOCKED, STATE_MANUAL,
    STATE_UNMATCHED, STATE_WHITELIST,
)
from src.services import tag_state_service


@pytest.fixture
def two_images(db_session):
    a = ImageRecord(image_hash="a"); b = ImageRecord(image_hash="b")
    db_session.add_all([a, b])
    db_session.commit()
    return a.id, b.id


def test_add_manual_creates_or_upgrades(db_session, two_images):
    img_a, _ = two_images
    tag_state_service.add_manual(db_session, img_a, "cat")
    rows = image_tag_repo.list_for_image(db_session, img_a)
    assert len(rows) == 1
    assert rows[0].state == STATE_MANUAL

    # Existing unmatched row gets upgraded.
    img_b = two_images[1]
    image_tag_repo.set_state(
        db_session, img_b, "dog", STATE_UNMATCHED,
        raw_tag="dog", confidence=0.5,
    )
    tag_state_service.add_manual(db_session, img_b, "dog")
    row = image_tag_repo.get_row_by_name(db_session, img_b, "dog")
    assert row.state == STATE_MANUAL


def test_accept_unmatched_promotes_to_individually_accepted(db_session, two_images):
    img_a, _ = two_images
    image_tag_repo.set_state(
        db_session, img_a, "longhair", STATE_UNMATCHED,
        raw_tag="longhair", confidence=0.6,
    )
    result = tag_state_service.accept_unmatched(db_session, img_a, "longhair")
    assert result is not None
    row = image_tag_repo.get_row_by_name(db_session, img_a, "longhair")
    assert row.state == STATE_INDIV_ACCEPTED
    lineage = image_tag_lineage_repo.list_for_image(db_session, img_a)
    assert any(
        l.from_state == STATE_UNMATCHED and l.to_state == STATE_INDIV_ACCEPTED
        for l in lineage
    )


def test_block_and_unblock_per_image(db_session, two_images):
    img_a, _ = two_images
    image_tag_repo.set_state(
        db_session, img_a, "navel", STATE_WHITELIST,
        raw_tag="navel", confidence=0.7,
    )
    tag_state_service.block_per_image(db_session, img_a, "navel")
    assert image_tag_repo.get_row_by_name(
        db_session, img_a, "navel",
    ).state == STATE_INDIV_BLOCKED

    tag_state_service.unblock_per_image(db_session, img_a, "navel")
    assert image_tag_repo.get_row_by_name(
        db_session, img_a, "navel",
    ).state == STATE_WHITELIST


def test_demote_to_unmatched(db_session, two_images):
    img_a, _ = two_images
    image_tag_repo.set_state(
        db_session, img_a, "x", STATE_WHITELIST,
        raw_tag="x", confidence=0.9,
    )
    tag_state_service.demote_to_unmatched(db_session, img_a, "x")
    assert image_tag_repo.get_row_by_name(
        db_session, img_a, "x",
    ).state == STATE_UNMATCHED


def test_promote_to_whitelist_walks_loaded_images(db_session, two_images):
    img_a, img_b = two_images
    image_tag_repo.set_state(
        db_session, img_a, "longhair", STATE_UNMATCHED,
        raw_tag="longhair", confidence=0.7,
    )
    image_tag_repo.set_state(
        db_session, img_b, "longhair", STATE_INDIV_ACCEPTED,
        raw_tag="longhair", confidence=0.6,
    )

    summary = tag_state_service.promote_to_whitelist(
        db_session, "longhair", loaded_image_ids=[img_a, img_b],
    )
    assert summary.affected_images == 2

    assert image_tag_repo.get_row_by_name(
        db_session, img_a, "longhair",
    ).state == STATE_WHITELIST
    assert image_tag_repo.get_row_by_name(
        db_session, img_b, "longhair",
    ).state == STATE_WHITELIST
    assert user_tag_repo.get_by_name(db_session, "longhair") is not None


def test_promote_to_whitelist_skips_individually_blocked(db_session, two_images):
    img_a, img_b = two_images
    image_tag_repo.set_state(
        db_session, img_a, "x", STATE_UNMATCHED,
        raw_tag="x", confidence=0.7,
    )
    image_tag_repo.set_state(
        db_session, img_b, "x", STATE_INDIV_BLOCKED,
        raw_tag="x", confidence=0.6,
    )
    tag_state_service.promote_to_whitelist(
        db_session, "x", loaded_image_ids=[img_a, img_b],
    )
    assert image_tag_repo.get_row_by_name(
        db_session, img_a, "x",
    ).state == STATE_WHITELIST
    # img_b stays individually_blocked.
    assert image_tag_repo.get_row_by_name(
        db_session, img_b, "x",
    ).state == STATE_INDIV_BLOCKED


def test_promote_keeps_manual_as_manual(db_session, two_images):
    """Q6: a manual row stays manual even when the name is promoted to
    the whitelist; only its user_tag_id is backfilled."""
    img_a, _ = two_images
    tag_state_service.add_manual(db_session, img_a, "cat")
    summary = tag_state_service.promote_to_whitelist(
        db_session, "cat", loaded_image_ids=[img_a],
    )
    row = image_tag_repo.get_row_by_name(db_session, img_a, "cat")
    assert row.state == STATE_MANUAL
    assert row.user_tag_id == summary.user_tag_id


def test_map_to_whitelist_creates_mapping_and_transitions(db_session, two_images):
    img_a, img_b = two_images
    image_tag_repo.set_state(
        db_session, img_a, "tabby_cat", STATE_UNMATCHED,
        raw_tag="tabby_cat", confidence=0.7,
    )
    image_tag_repo.set_state(
        db_session, img_b, "tabby_cat", STATE_INDIV_ACCEPTED,
        raw_tag="tabby_cat", confidence=0.65,
    )
    summary = tag_state_service.map_to_whitelist(
        db_session, "tabby_cat", "cat",
        model_id=None, loaded_image_ids=[img_a, img_b],
    )
    assert summary.affected_images == 2
    row_a = image_tag_repo.get_row_by_name(db_session, img_a, "cat")
    row_b = image_tag_repo.get_row_by_name(db_session, img_b, "cat")
    assert row_a.state == STATE_WHITELIST
    assert row_b.state == STATE_WHITELIST

    # Mapping row created.
    mappings = autotag_mapping_repo.list_all(db_session)
    raws = {m.raw_tag for m, _u in mappings}
    assert "tabby_cat" in raws


def test_blacklist_raw_clears_loaded_images(db_session, two_images):
    img_a, img_b = two_images
    image_tag_repo.set_state(
        db_session, img_a, "junk", STATE_UNMATCHED,
        raw_tag="junk", confidence=0.4,
    )
    image_tag_repo.set_state(
        db_session, img_b, "junk", STATE_WHITELIST,
        raw_tag="junk", confidence=0.9,
    )
    summary = tag_state_service.blacklist_raw(
        db_session, "junk", loaded_image_ids=[img_a, img_b],
    )
    assert summary.affected_images == 2
    assert image_tag_repo.get_row_by_name(db_session, img_a, "junk") is None
    assert image_tag_repo.get_row_by_name(db_session, img_b, "junk") is None
    assert autotag_ignore_repo.is_ignored(db_session, "junk")


def test_delete_whitelist_globally_demote_others(db_session, two_images):
    img_a, img_b = two_images
    ut = user_tag_repo.upsert(db_session, "cat")
    image_tag_repo.set_state(
        db_session, img_a, "cat", STATE_WHITELIST,
        raw_tag="cat", confidence=0.9, user_tag_id=ut.id,
    )
    image_tag_repo.set_state(
        db_session, img_b, "cat", STATE_WHITELIST,
        raw_tag="cat", confidence=0.8, user_tag_id=ut.id,
    )
    summary = tag_state_service.delete_whitelist_globally(
        db_session, "cat",
        loaded_image_ids=[img_a, img_b], sub_mode="demote_others",
    )
    assert summary.user_tag_deleted
    assert image_tag_repo.get_row_by_name(
        db_session, img_a, "cat",
    ).state == STATE_INDIV_ACCEPTED
    assert image_tag_repo.get_row_by_name(
        db_session, img_b, "cat",
    ).state == STATE_INDIV_ACCEPTED


def test_delete_whitelist_globally_demote_to_unmatched(db_session, two_images):
    """The third sub-mode: every autotag-origin row (whitelist, accepted,
    blocked) for the name becomes `unmatched` so the user can re-decide;
    `manual` rows are left intact so user-typed instances survive."""
    from src.repositories.image_tag_repo import (
        STATE_INDIV_BLOCKED, STATE_MANUAL, STATE_UNMATCHED,
    )
    img_a, img_b = two_images
    ut = user_tag_repo.upsert(db_session, "cat")
    # img_a: whitelist (autotag-matched). img_b: a mix — manual,
    # individually_accepted, and individually_blocked all on the same
    # name (we use img_b for all of these by adding via set_state).
    image_tag_repo.set_state(
        db_session, img_a, "cat", STATE_WHITELIST,
        raw_tag="cat", confidence=0.9, user_tag_id=ut.id,
    )
    # img_b "cat" is manual (user typed it).
    image_tag_repo.set_state(db_session, img_b, "cat", STATE_MANUAL)
    # And img_b also has a separate blocked/accepted name we exercise
    # by walking individual states. To exercise the blocked/accepted
    # demotion paths, use distinct names on img_a so the queries land
    # cleanly.
    image_tag_repo.set_state(
        db_session, img_a, "freckles", STATE_INDIV_ACCEPTED,
        raw_tag="freckles", confidence=0.6,
    )
    image_tag_repo.set_state(
        db_session, img_b, "freckles", STATE_INDIV_BLOCKED,
        raw_tag="freckles", confidence=0.6,
    )
    user_tag_repo.upsert(db_session, "freckles")

    # Run mode on "cat" — whitelist on img_a becomes unmatched; manual
    # on img_b is left intact.
    summary = tag_state_service.delete_whitelist_globally(
        db_session, "cat",
        loaded_image_ids=[img_a, img_b],
        sub_mode="demote_to_unmatched",
    )
    assert summary.user_tag_deleted
    assert image_tag_repo.get_row_by_name(
        db_session, img_a, "cat",
    ).state == STATE_UNMATCHED
    assert image_tag_repo.get_row_by_name(
        db_session, img_b, "cat",
    ).state == STATE_MANUAL, (
        "manual instance must be left intact when demoting to unmatched"
    )

    # Now exercise on "freckles" — both accepted and blocked land on
    # unmatched.
    summary = tag_state_service.delete_whitelist_globally(
        db_session, "freckles",
        loaded_image_ids=[img_a, img_b],
        sub_mode="demote_to_unmatched",
    )
    assert summary.user_tag_deleted
    assert image_tag_repo.get_row_by_name(
        db_session, img_a, "freckles",
    ).state == STATE_UNMATCHED
    assert image_tag_repo.get_row_by_name(
        db_session, img_b, "freckles",
    ).state == STATE_UNMATCHED


def test_delete_whitelist_globally_hard_delete(db_session, two_images):
    img_a, img_b = two_images
    ut = user_tag_repo.upsert(db_session, "cat")
    image_tag_repo.set_state(
        db_session, img_a, "cat", STATE_WHITELIST,
        raw_tag="cat", confidence=0.9, user_tag_id=ut.id,
    )
    image_tag_repo.set_state(
        db_session, img_b, "cat", STATE_INDIV_ACCEPTED,
        raw_tag="cat", confidence=0.7,
    )
    summary = tag_state_service.delete_whitelist_globally(
        db_session, "cat",
        loaded_image_ids=[img_a, img_b], sub_mode="hard_delete",
    )
    assert summary.user_tag_deleted
    assert image_tag_repo.get_row_by_name(db_session, img_a, "cat") is None
    assert image_tag_repo.get_row_by_name(db_session, img_b, "cat") is None


def test_apply_autotag_run_preserves_curated_rows(db_session, two_images):
    img_a, _ = two_images
    user_tag_repo.upsert(db_session, "cat")
    user_tag_repo.upsert(db_session, "dog")
    image_tag_repo.set_state(db_session, img_a, "dog", STATE_MANUAL)
    image_tag_repo.set_state(
        db_session, img_a, "navel", STATE_INDIV_BLOCKED,
        raw_tag="navel", confidence=0.7,
    )

    run = tag_state_service.apply_autotag_run(
        db_session, img_a, model_id=None,
        raw_tags=[("cat", 0.95), ("dog", 0.8), ("noise", 0.5)],
    )
    # Both raws resolve via the user_tag.name fallback. The harmonize
    # output buckets are state-blind — they're filtered when written.
    assert {r.display_name for r in run.whitelist} == {"cat", "dog"}
    assert {r.raw_tag for r in run.unmatched} == {"noise"}

    cat = image_tag_repo.get_row_by_name(db_session, img_a, "cat")
    assert cat.state == STATE_WHITELIST
    # 'dog' was claimed by manual → the new whitelist write was suppressed.
    dog = image_tag_repo.get_row_by_name(db_session, img_a, "dog")
    assert dog.state == STATE_MANUAL
    navel = image_tag_repo.get_row_by_name(db_session, img_a, "navel")
    assert navel.state == STATE_INDIV_BLOCKED  # preserved


# ---------------------------------------------------------------------------
# IA-tier mapping (Phase 2 of the IA-mapping feature)
# ---------------------------------------------------------------------------

def test_accept_unmatched_with_mapping_creates_ia_user_tag_and_promotes(
    db_session, two_images,
):
    img_a, img_b = two_images
    image_tag_repo.set_state(
        db_session, img_a, "score_9", STATE_UNMATCHED,
        raw_tag="score_9", confidence=0.98,
    )
    image_tag_repo.set_state(
        db_session, img_b, "score_9", STATE_UNMATCHED,
        raw_tag="score_9", confidence=0.95,
    )
    db_session.commit()

    summary = tag_state_service.accept_unmatched_with_mapping(
        db_session, raw_tag="score_9", canonical_name="Quality",
        loaded_image_ids=[img_a, img_b],
    )
    db_session.commit()

    # user_tag created at IA tier.
    ut = user_tag_repo.get_by_name(db_session, "Quality")
    assert ut is not None
    assert ut.tier == "individually_accepted"
    # Mapping created.
    mapped = autotag_mapping_repo.lookup_all(
        db_session, ["score_9"], model_id=None,
    )
    assert mapped == {"score_9": "Quality"}
    # Both images' rows are now IA with canonical name.
    for img in (img_a, img_b):
        row = image_tag_repo.get_row_by_name(db_session, img, "Quality")
        assert row is not None
        assert row.state == STATE_INDIV_ACCEPTED
        assert row.user_tag_id == ut.id
    assert summary.affected_images == 2


def test_accept_unmatched_with_mapping_refuses_existing_whitelist_name(
    db_session,
):
    user_tag_repo.upsert(db_session, "Quality")  # whitelist
    db_session.commit()
    with pytest.raises(tag_state_service.ConflictingTierError):
        tag_state_service.accept_unmatched_with_mapping(
            db_session, raw_tag="score_9", canonical_name="Quality",
            loaded_image_ids=[],
        )


def test_accept_unmatched_uses_existing_ia_mapping(db_session, two_images):
    """`accept_unmatched(image, raw_tag)` is the single-row 'a' path. If an
    IA mapping already exists for the raw, the row lands at IA with the
    mapped canonical — not the raw text."""
    img_a, _ = two_images
    ut = user_tag_repo.upsert(
        db_session, "Quality", tier="individually_accepted",
    )
    autotag_mapping_repo.upsert(
        db_session, raw_tag="score_9", user_tag=ut, source_model_id=None,
    )
    image_tag_repo.set_state(
        db_session, img_a, "score_9", STATE_UNMATCHED,
        raw_tag="score_9", confidence=0.95,
    )
    db_session.commit()

    row = tag_state_service.accept_unmatched(db_session, img_a, "score_9")
    db_session.commit()

    assert row is not None
    assert row.state == STATE_INDIV_ACCEPTED
    assert row.tag_text == "Quality"
    assert row.user_tag_id == ut.id


def test_accept_unmatched_with_no_mapping_keeps_raw_as_canonical(
    db_session, two_images,
):
    img_a, _ = two_images
    image_tag_repo.set_state(
        db_session, img_a, "score_9", STATE_UNMATCHED,
        raw_tag="score_9", confidence=0.95,
    )
    db_session.commit()
    row = tag_state_service.accept_unmatched(db_session, img_a, "score_9")
    assert row.tag_text == "score_9"
    assert row.user_tag_id is None  # no mapping → no FK


def test_apply_autotag_run_skips_ia_mapped_raws_keeps_them_unmatched(
    db_session, two_images,
):
    """IA mappings must NOT auto-promote during autotag runs. A raw that
    only has an IA mapping lands at unmatched; the user accepts it
    explicitly via 'a' / right-click."""
    from src.services import tag_harmonization_service
    img_a, _ = two_images
    ut = user_tag_repo.upsert(
        db_session, "Quality", tier="individually_accepted",
    )
    autotag_mapping_repo.upsert(
        db_session, raw_tag="score_9", user_tag=ut, source_model_id=None,
    )
    db_session.commit()

    run = tag_harmonization_service.harmonize(
        db_session, [("score_9", 0.98)], model_id=None,
    )
    # IA-mapped raw falls into the unmatched bucket, not whitelist.
    assert {r.display_name for r in run.whitelist} == set()
    assert {u.raw_tag for u in run.unmatched} == {"score_9"}


def test_apply_autotag_run_still_honors_whitelist_mappings(
    db_session, two_images,
):
    """Regression: the IA-tier filter doesn't break the whitelist path."""
    from src.services import tag_harmonization_service
    ut = user_tag_repo.upsert(db_session, "Cat")  # whitelist
    autotag_mapping_repo.upsert(
        db_session, raw_tag="cat_1girl", user_tag=ut, source_model_id=None,
    )
    db_session.commit()
    run = tag_harmonization_service.harmonize(
        db_session, [("cat_1girl", 0.95)], model_id=None,
    )
    assert {r.display_name for r in run.whitelist} == {"Cat"}
    assert run.unmatched == []


def test_two_raws_can_map_to_same_ia_canonical(db_session, two_images):
    """Multiple raws → one IA canonical is supported by the data model
    (autotag_mapping.raw_tag is unique; user_tag.name is unique; many
    autotag_mapping rows can point at the same user_tag)."""
    img_a, img_b = two_images
    # Seed both raws on different images.
    image_tag_repo.set_state(
        db_session, img_a, "raw_a", STATE_UNMATCHED,
        raw_tag="raw_a", confidence=0.9,
    )
    image_tag_repo.set_state(
        db_session, img_b, "raw_b", STATE_UNMATCHED,
        raw_tag="raw_b", confidence=0.9,
    )
    db_session.commit()
    # Map both to "Shared".
    tag_state_service.accept_unmatched_with_mapping(
        db_session, raw_tag="raw_a", canonical_name="Shared",
        loaded_image_ids=[img_a, img_b],
    )
    tag_state_service.accept_unmatched_with_mapping(
        db_session, raw_tag="raw_b", canonical_name="Shared",
        loaded_image_ids=[img_a, img_b],
    )
    db_session.commit()

    # Single user_tag at IA tier.
    ut = user_tag_repo.get_by_name(db_session, "Shared")
    assert ut.tier == "individually_accepted"
    # Both raws resolve to the same canonical.
    mapped = autotag_mapping_repo.lookup_all(
        db_session, ["raw_a", "raw_b"], model_id=None,
    )
    assert mapped == {"raw_a": "Shared", "raw_b": "Shared"}
    # Both per-image rows now point at the same user_tag.
    row_a = image_tag_repo.get_row_by_name(db_session, img_a, "Shared")
    row_b = image_tag_repo.get_row_by_name(db_session, img_b, "Shared")
    assert row_a.user_tag_id == ut.id == row_b.user_tag_id
