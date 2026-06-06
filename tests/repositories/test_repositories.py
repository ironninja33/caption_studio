"""Phase 1 repository tests."""
import pytest

from sqlalchemy import select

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


# ----- unmatched (Phase 5: state='unmatched' on image_tag) ---------------

def test_unmatched_set_and_remove(db_session):
    """Phase 5 — unmatched lives in image_tag with state='unmatched'."""
    from src.db.schema import ImageRecord
    from src.repositories.image_tag_repo import STATE_UNMATCHED
    rec = ImageRecord(image_hash="x"); db_session.add(rec); db_session.commit()
    image_tag_repo.set_state(
        db_session, rec.id, "foo_raw", STATE_UNMATCHED,
        origin="autotag", raw_tag="foo_raw",
    )
    rows = image_tag_repo.list_for_image_in_states(
        db_session, rec.id, (STATE_UNMATCHED,),
    )
    assert len(rows) == 1
    # Idempotent.
    image_tag_repo.set_state(
        db_session, rec.id, "foo_raw", STATE_UNMATCHED,
        origin="autotag", raw_tag="foo_raw",
    )
    rows = image_tag_repo.list_for_image_in_states(
        db_session, rec.id, (STATE_UNMATCHED,),
    )
    assert len(rows) == 1
    # Remove.
    image_tag_repo.delete_by_name(db_session, rec.id, "foo_raw")
    rows = image_tag_repo.list_for_image_in_states(
        db_session, rec.id, (STATE_UNMATCHED,),
    )
    assert rows == []


def test_distinct_manual_tag_names_collects_only_manual_state(db_session):
    """`distinct_manual_tag_names` powers the manual side of the tag
    autocomplete. It must include every manual tag across the dataset
    (deduped case-insensitively), and ignore unmatched / blocked /
    accepted / whitelist rows."""
    from src.repositories.image_tag_repo import (
        STATE_INDIV_ACCEPTED, STATE_INDIV_BLOCKED, STATE_MANUAL,
        STATE_UNMATCHED, STATE_WHITELIST,
    )
    a = image_record_repo.upsert(db_session, image_hash="h_a", path="/a.png")
    b = image_record_repo.upsert(db_session, image_hash="h_b", path="/b.png")
    # Manual tags spread across two images, with a casing duplicate.
    image_tag_repo.set_state(db_session, a.id, "redhead", STATE_MANUAL,
                             origin="user", raw_tag="redhead")
    image_tag_repo.set_state(db_session, a.id, "freckles", STATE_MANUAL,
                             origin="user", raw_tag="freckles")
    image_tag_repo.set_state(db_session, b.id, "Redhead", STATE_MANUAL,
                             origin="user", raw_tag="Redhead")
    image_tag_repo.set_state(db_session, b.id, "smiling", STATE_MANUAL,
                             origin="user", raw_tag="smiling")
    # Non-manual rows must be ignored.
    image_tag_repo.set_state(db_session, a.id, "noise_unmatched",
                             STATE_UNMATCHED, raw_tag="noise_unmatched")
    image_tag_repo.set_state(db_session, b.id, "noise_blocked",
                             STATE_INDIV_BLOCKED, raw_tag="noise_blocked")
    image_tag_repo.set_state(db_session, b.id, "noise_accepted",
                             STATE_INDIV_ACCEPTED, raw_tag="noise_accepted")
    image_tag_repo.set_state(db_session, a.id, "noise_whitelist",
                             STATE_WHITELIST, raw_tag="noise_whitelist")
    db_session.commit()

    out = image_tag_repo.distinct_manual_tag_names(db_session)
    # 3 distinct names (case-folded), alphabetical.
    assert [n.lower() for n in out] == ["freckles", "redhead", "smiling"]


def test_distinct_manual_tag_names_empty_when_no_manual_rows(db_session):
    from src.repositories.image_tag_repo import STATE_UNMATCHED
    rec = image_record_repo.upsert(db_session, image_hash="hx", path="/x.png")
    image_tag_repo.set_state(db_session, rec.id, "only_unmatched",
                             STATE_UNMATCHED, raw_tag="only_unmatched")
    db_session.commit()
    assert image_tag_repo.distinct_manual_tag_names(db_session) == []


def test_distinct_previously_ia_raws_returns_only_ia_raws_lowercased(db_session):
    """The set of raw_tag values seen at IA state — lifts unmatched
    candidates of the same raw to the top of the unmatched section."""
    from src.repositories.image_tag_repo import (
        STATE_INDIV_ACCEPTED, STATE_INDIV_BLOCKED, STATE_MANUAL,
        STATE_UNMATCHED, STATE_WHITELIST,
    )
    a = image_record_repo.upsert(db_session, image_hash="ha", path="/a.png")
    b = image_record_repo.upsert(db_session, image_hash="hb", path="/b.png")
    # IA rows on two different images, with case-mixed raws.
    image_tag_repo.set_state(
        db_session, a.id, "Quality", STATE_INDIV_ACCEPTED,
        raw_tag="Score_9",
    )
    image_tag_repo.set_state(
        db_session, b.id, "Freckles", STATE_INDIV_ACCEPTED,
        raw_tag="freckle",
    )
    # Other-state rows must NOT contribute.
    image_tag_repo.set_state(
        db_session, a.id, "whitelist_tag", STATE_WHITELIST,
        raw_tag="not_in_set_wl",
    )
    image_tag_repo.set_state(
        db_session, b.id, "blocked_tag", STATE_INDIV_BLOCKED,
        raw_tag="not_in_set_blocked",
    )
    image_tag_repo.set_state(
        db_session, a.id, "unmatched_tag", STATE_UNMATCHED,
        raw_tag="not_in_set_unmatched",
    )
    image_tag_repo.set_state(
        db_session, b.id, "manual_tag", STATE_MANUAL,
    )
    db_session.commit()

    raws = image_tag_repo.distinct_previously_ia_raws(db_session)
    assert raws == {"score_9", "freckle"}, f"got: {raws}"


# ---------------------------------------------------------------------------
# IA-tier user_tag (Phase 1 of the IA-mapping feature)
# ---------------------------------------------------------------------------

def test_user_tag_upsert_defaults_to_whitelist_tier(db_session):
    ut = user_tag_repo.upsert(db_session, "freckles")
    assert ut.tier == "whitelist"


def test_user_tag_upsert_creates_ia_tier_when_explicit(db_session):
    ut = user_tag_repo.upsert(
        db_session, "score_9", tier="individually_accepted",
    )
    assert ut.tier == "individually_accepted"


def test_user_tag_upsert_preserves_tier_on_existing_row(db_session):
    """The tier kwarg only takes effect on row creation. A subsequent
    upsert with a different tier must NOT silently promote/demote the
    existing row — explicit tier changes go through dedicated paths."""
    ut1 = user_tag_repo.upsert(
        db_session, "thing", tier="individually_accepted",
    )
    assert ut1.tier == "individually_accepted"
    # Re-upsert with default tier (which would be 'whitelist').
    ut2 = user_tag_repo.upsert(db_session, "thing")
    assert ut2.id == ut1.id
    assert ut2.tier == "individually_accepted", (
        "tier was silently changed by a re-upsert"
    )


def test_user_tag_all_names_filters_by_tier(db_session):
    user_tag_repo.upsert(db_session, "alpha")  # whitelist
    user_tag_repo.upsert(db_session, "beta")   # whitelist
    user_tag_repo.upsert(
        db_session, "gamma", tier="individually_accepted",
    )
    user_tag_repo.upsert(
        db_session, "delta", tier="individually_accepted",
    )
    assert user_tag_repo.all_names(db_session) == ["alpha", "beta"]
    assert user_tag_repo.all_names(
        db_session, tier="individually_accepted",
    ) == ["delta", "gamma"]
    assert sorted(user_tag_repo.all_names(db_session, tier=None)) == [
        "alpha", "beta", "delta", "gamma",
    ]


def test_user_tag_upsert_rejects_invalid_tier(db_session):
    with pytest.raises(ValueError):
        user_tag_repo.upsert(db_session, "x", tier="bogus")


def test_merge_into_ia_to_ia_preserves_tier_and_repoints_mappings(db_session):
    """The user_tag_repo.merge_into path is what `on_tag_rename_all` uses
    when the rename target already exists. For IA → IA merges, the result
    must stay IA and both source's raws end up pointing at the survivor."""
    from src.repositories import autotag_mapping_repo
    norm1 = user_tag_repo.upsert(
        db_session, "norm1", tier="individually_accepted",
    )
    norm2 = user_tag_repo.upsert(
        db_session, "norm2", tier="individually_accepted",
    )
    autotag_mapping_repo.upsert(
        db_session, raw_tag="raw1", user_tag=norm1, source_model_id=None,
    )
    autotag_mapping_repo.upsert(
        db_session, raw_tag="raw2", user_tag=norm2, source_model_id=None,
    )
    db_session.commit()

    assert user_tag_repo.merge_into(db_session, "norm1", "norm2") is True
    db_session.commit()

    survivor = user_tag_repo.get_by_name(db_session, "norm2")
    assert survivor is not None
    assert survivor.tier == "individually_accepted"
    assert user_tag_repo.get_by_name(db_session, "norm1") is None

    from src.db.schema import AutotagMapping
    raws_pointing_at_survivor = sorted(db_session.execute(
        select(AutotagMapping.raw_tag).where(
            AutotagMapping.user_tag_id == survivor.id,
        )
    ).scalars())
    assert raws_pointing_at_survivor == ["raw1", "raw2"]


def test_merge_into_ia_to_whitelist_promotes_repointed_image_tag_state(db_session):
    """IA → whitelist merge bumps re-pointed image_tag rows' state from
    `individually_accepted` to `whitelist` — the deliberate cross-tier
    promote when the user renames an IA canonical to an existing whitelist
    name."""
    from src.repositories.image_tag_repo import (
        STATE_INDIV_ACCEPTED, STATE_WHITELIST,
    )
    src_ut = user_tag_repo.upsert(
        db_session, "ia_name", tier="individually_accepted",
    )
    dst_ut = user_tag_repo.upsert(db_session, "wl_name")  # whitelist
    rec = image_record_repo.upsert(
        db_session, image_hash="h_p1", path="/p1.png",
    )
    image_tag_repo.set_state(
        db_session, rec.id, "ia_name", STATE_INDIV_ACCEPTED,
        raw_tag="r", user_tag_id=src_ut.id, confidence=0.7,
    )
    db_session.commit()

    assert user_tag_repo.merge_into(db_session, "ia_name", "wl_name") is True
    db_session.commit()

    survivor = user_tag_repo.get_by_name(db_session, "wl_name")
    assert survivor.tier == "whitelist"
    row = image_tag_repo.get_row_by_name(db_session, rec.id, "ia_name")
    # The image_tag row's tag_text is still "ia_name" (rename loop runs
    # in on_tag_rename_all; here we're testing the merge primitive only).
    # But its state must have bumped to whitelist.
    assert row.state == STATE_WHITELIST


def test_merge_into_whitelist_into_ia_raises(db_session):
    """Demoting a whitelist canonical via rename is forbidden."""
    from src.repositories.user_tag_repo import TierError
    src_ut = user_tag_repo.upsert(db_session, "wl_name")  # whitelist
    dst_ut = user_tag_repo.upsert(
        db_session, "ia_name", tier="individually_accepted",
    )
    db_session.commit()
    with pytest.raises(TierError):
        user_tag_repo.merge_into(db_session, "wl_name", "ia_name")


def test_merge_into_repoints_unique_raws_and_deletes_source(db_session):
    """Normal case: source and target each have their own raws. After
    merge, all of source's raws point at the target, target's raws are
    untouched, source row is gone. (The pathological `(raw, src)` +
    `(raw, dst)` collision case is actually impossible to set up — the
    schema's UNIQUE constraint on `autotag_mapping.raw_tag` prevents
    it. The defensive dedup code in `merge_into` is unreachable via
    valid DB data but kept as belt-and-suspenders.)"""
    from src.db.schema import AutotagMapping
    from src.repositories import autotag_mapping_repo
    src_ut = user_tag_repo.upsert(db_session, "src_name")
    dst_ut = user_tag_repo.upsert(db_session, "dst_name")
    autotag_mapping_repo.upsert(
        db_session, raw_tag="raw_src1", user_tag=src_ut, source_model_id=None,
    )
    autotag_mapping_repo.upsert(
        db_session, raw_tag="raw_src2", user_tag=src_ut, source_model_id=None,
    )
    autotag_mapping_repo.upsert(
        db_session, raw_tag="raw_dst1", user_tag=dst_ut, source_model_id=None,
    )
    db_session.commit()

    assert user_tag_repo.merge_into(db_session, "src_name", "dst_name") is True
    db_session.commit()

    survivor = user_tag_repo.get_by_name(db_session, "dst_name")
    assert user_tag_repo.get_by_name(db_session, "src_name") is None
    raws = sorted(db_session.execute(
        select(AutotagMapping.raw_tag).where(
            AutotagMapping.user_tag_id == survivor.id,
        )
    ).scalars())
    assert raws == ["raw_dst1", "raw_src1", "raw_src2"]
