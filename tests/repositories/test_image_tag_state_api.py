"""Phase 2 — state-aware API on image_tag_repo."""
from __future__ import annotations

import pytest

from src.db.schema import ImageRecord, UserTag
from src.repositories import image_tag_repo
from src.repositories.image_tag_repo import (
    STATE_INDIV_ACCEPTED, STATE_INDIV_BLOCKED, STATE_MANUAL,
    STATE_UNMATCHED, STATE_WHITELIST,
    WRITEABLE_STATES,
)


@pytest.fixture
def img(db_session):
    rec = ImageRecord(image_hash="h1")
    db_session.add(rec)
    db_session.commit()
    return rec.id


def test_set_state_inserts_and_updates(db_session, img):
    row = image_tag_repo.set_state(db_session, img, "cat", STATE_MANUAL)
    assert row.state == STATE_MANUAL
    assert row.origin == "user"

    # Same image + same tag_text → upsert, not duplicate.
    row2 = image_tag_repo.set_state(db_session, img, "Cat", STATE_WHITELIST)
    assert row2.id == row.id  # same row, just transitioned
    assert row2.state == STATE_WHITELIST

    rows = image_tag_repo.list_for_image(db_session, img)
    assert len(rows) == 1


def test_dedup_keeps_highest_rank_survivor(db_session, img):
    # Force two rows for the same (image, tag) by inserting via raw repo.
    image_tag_repo.set_state(db_session, img, "cat", STATE_UNMATCHED,
                             raw_tag="cat", confidence=0.8)
    # Sneak a second row in via direct ORM since set_state would upsert.
    from src.db.schema import ImageTag
    db_session.add(ImageTag(
        image_id=img, tag_text="Cat", position=0,
        origin="user", state=STATE_MANUAL,
    ))
    db_session.flush()

    deleted = image_tag_repo.dedup(db_session, img)
    assert deleted == 1
    rows = image_tag_repo.list_for_image(db_session, img)
    assert len(rows) == 1
    assert rows[0].state == STATE_MANUAL  # rank 1 wins over rank 5


def test_writeable_tags_for_image_order(db_session, img):
    image_tag_repo.set_state(db_session, img, "dog", STATE_MANUAL)
    image_tag_repo.set_state(
        db_session, img, "cat", STATE_WHITELIST,
        raw_tag="cat", confidence=0.95, source_model_id=None,
    )
    image_tag_repo.set_state(
        db_session, img, "long_hair", STATE_INDIV_ACCEPTED,
        raw_tag="long_hair", confidence=0.62,
    )
    image_tag_repo.set_state(
        db_session, img, "noise", STATE_UNMATCHED,
        raw_tag="noise", confidence=0.5,
    )
    image_tag_repo.set_state(
        db_session, img, "navel", STATE_INDIV_BLOCKED,
        raw_tag="navel", confidence=0.7,
    )

    tags = image_tag_repo.writeable_tags_for_image(db_session, img)
    names = [t.tag_text for t in tags]
    # manual first, then whitelist (highest conf), then accepted.
    assert names == ["dog", "cat", "long_hair"]


def test_replace_autotag_results_preserves_manual_and_curated(db_session, img):
    """The bulk replace must NOT touch manual / individually_accepted /
    individually_blocked rows. Emissions matching those names are
    suppressed by the rank rule. Prior whitelist + unmatched rows
    survive (purely additive)."""
    image_tag_repo.set_state(db_session, img, "dog", STATE_MANUAL)
    image_tag_repo.set_state(
        db_session, img, "long_hair", STATE_INDIV_ACCEPTED,
        raw_tag="long_hair", confidence=0.5,
    )
    image_tag_repo.set_state(
        db_session, img, "navel", STATE_INDIV_BLOCKED,
        raw_tag="navel", confidence=0.6,
    )
    image_tag_repo.set_state(
        db_session, img, "cat", STATE_WHITELIST,
        raw_tag="cat", confidence=0.9,
    )
    image_tag_repo.set_state(
        db_session, img, "junk", STATE_UNMATCHED,
        raw_tag="junk", confidence=0.4,
    )

    wl, um = image_tag_repo.replace_autotag_results(
        db_session, img,
        whitelist=[
            {"tag_text": "feline", "raw_tag": "feline", "confidence": 0.8},
            # 'dog' matches a manual — suppressed by claimed-set.
            {"tag_text": "dog", "raw_tag": "dog", "confidence": 0.7},
            # 'long_hair' matches an individually_accepted — also suppressed.
            {"tag_text": "long_hair", "raw_tag": "long_hair", "confidence": 0.6},
        ],
        unmatched=[
            {"tag_text": "newraw", "raw_tag": "newraw", "confidence": 0.4},
        ],
        model_id=None,
    )

    # `wl` = newly-inserted whitelist rows; `um` = merged unmatched set.
    assert {r.tag_text for r in wl} == {"feline"}
    assert {r.tag_text for r in um} == {"junk", "newraw"}

    all_rows = image_tag_repo.list_for_image(db_session, img)
    by_state = {(r.tag_text, r.state) for r in all_rows}
    assert ("dog", STATE_MANUAL) in by_state
    assert ("long_hair", STATE_INDIV_ACCEPTED) in by_state
    assert ("navel", STATE_INDIV_BLOCKED) in by_state
    assert ("feline", STATE_WHITELIST) in by_state
    assert ("newraw", STATE_UNMATCHED) in by_state
    # Prior whitelist 'cat' and unmatched 'junk' persist (additive).
    assert ("cat", STATE_WHITELIST) in by_state
    assert ("junk", STATE_UNMATCHED) in by_state


def test_find_across_filters_by_state(db_session):
    rec1 = ImageRecord(image_hash="a"); rec2 = ImageRecord(image_hash="b")
    db_session.add_all([rec1, rec2])
    db_session.commit()
    image_tag_repo.set_state(db_session, rec1.id, "x", STATE_UNMATCHED,
                             raw_tag="x", confidence=0.5)
    image_tag_repo.set_state(db_session, rec2.id, "x", STATE_INDIV_ACCEPTED,
                             raw_tag="x", confidence=0.6)
    # The 'manual' instance shouldn't match the (unmatched, accepted) filter.
    image_tag_repo.set_state(db_session, rec2.id, "y", STATE_MANUAL)
    rec3 = ImageRecord(image_hash="c"); db_session.add(rec3); db_session.commit()
    image_tag_repo.set_state(db_session, rec3.id, "x", STATE_MANUAL)

    found = image_tag_repo.find_across(
        db_session, [rec1.id, rec2.id, rec3.id], "x",
        states=(STATE_UNMATCHED, STATE_INDIV_ACCEPTED),
    )
    assert set(found.keys()) == {rec1.id, rec2.id}


def test_transition_emits_origin_swap(db_session, img):
    """Transitioning a manual row to an autotag state flips origin so
    the (state, origin) invariant holds."""
    image_tag_repo.set_state(db_session, img, "cat", STATE_MANUAL)
    row = image_tag_repo.get_row_by_name(db_session, img, "cat")
    assert row.origin == "user"
    image_tag_repo.transition(db_session, row.id, STATE_WHITELIST)
    row = image_tag_repo.get_row_by_name(db_session, img, "cat")
    assert row.state == STATE_WHITELIST
    assert row.origin == "autotag"
