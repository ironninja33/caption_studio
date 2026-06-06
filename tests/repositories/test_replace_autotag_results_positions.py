"""`image_tag_repo.replace_autotag_results` is additive + confidence-sorted.

A whitelist row whose name survives a tagger re-run keeps its DB position
(emissions for already-present writeable names are skipped). Manual +
accepted + blocked rows are untouched. Unmatched rows from prior runs
are merged with new ones (dedup by raw, keep max confidence) and re-packed
DESC by confidence starting after the highest blocked position.
"""
from datetime import datetime, timezone

from src.db.schema import ImageRecord, ImageTag, UserTag
from src.repositories import image_tag_repo
from src.repositories.image_tag_repo import (
    STATE_INDIV_ACCEPTED, STATE_INDIV_BLOCKED, STATE_MANUAL,
    STATE_UNMATCHED, STATE_WHITELIST,
)


def _make_record(session) -> ImageRecord:
    rec = ImageRecord(image_hash="h", last_path="x.png", width=8, height=8)
    session.add(rec)
    session.flush()
    return rec


def _all_rows(session, image_id: int) -> list[ImageTag]:
    return list(session.query(ImageTag).filter(
        ImageTag.image_id == image_id,
    ).order_by(ImageTag.position).all())


def test_preserves_position_for_surviving_whitelist(db_session):
    rec = _make_record(db_session)
    # Seed: manual + two whitelist + unmatched.
    image_tag_repo.set_state(db_session, rec.id, "m1", STATE_MANUAL)
    image_tag_repo.set_state(
        db_session, rec.id, "w1", STATE_WHITELIST, confidence=0.9,
    )
    image_tag_repo.set_state(
        db_session, rec.id, "w2", STATE_WHITELIST, confidence=0.7,
    )
    image_tag_repo.set_state(
        db_session, rec.id, "u1", STATE_UNMATCHED, raw_tag="u1", confidence=0.4,
    )
    db_session.flush()
    # Capture positions before the run.
    before = {r.tag_text: r.position for r in _all_rows(db_session, rec.id)}

    # Re-run the tagger — same whitelist names re-emitted.
    wl, um = image_tag_repo.replace_autotag_results(
        db_session, rec.id,
        whitelist=[
            {"tag_text": "w1", "raw_tag": "w1", "confidence": 0.85},
            {"tag_text": "w2", "raw_tag": "w2", "confidence": 0.65},
        ],
        unmatched=[],
        model_id=None,
    )
    db_session.flush()

    after = {r.tag_text: r.position for r in _all_rows(db_session, rec.id) if r.state != STATE_UNMATCHED}
    # Manual + both prior whitelist rows keep their positions.
    assert after["m1"] == before["m1"]
    assert after["w1"] == before["w1"]
    assert after["w2"] == before["w2"]
    # Emissions for already-present whitelist names are skipped —
    # original confidence is preserved (no in-place refresh).
    confs = {r.tag_text: r.confidence for r in _all_rows(db_session, rec.id)}
    assert confs["w1"] == 0.9
    assert confs["w2"] == 0.7


def test_appends_new_whitelist_at_end(db_session):
    rec = _make_record(db_session)
    image_tag_repo.set_state(db_session, rec.id, "m1", STATE_MANUAL)
    image_tag_repo.set_state(db_session, rec.id, "w1", STATE_WHITELIST)
    db_session.flush()
    image_tag_repo.replace_autotag_results(
        db_session, rec.id,
        whitelist=[
            {"tag_text": "w1", "raw_tag": "w1", "confidence": 0.9},
            {"tag_text": "w2", "raw_tag": "w2", "confidence": 0.8},
        ],
        unmatched=[],
        model_id=None,
    )
    db_session.flush()
    rows = _all_rows(db_session, rec.id)
    # 'w2' is the new addition; it should be at position > 'w1'.
    w1_pos = next(r.position for r in rows if r.tag_text == "w1")
    w2_pos = next(r.position for r in rows if r.tag_text == "w2")
    assert w2_pos > w1_pos


def test_keeps_whitelist_no_longer_emitted(db_session):
    """Tagger runs are additive — prior whitelist rows persist even if
    the new run doesn't re-emit them."""
    rec = _make_record(db_session)
    image_tag_repo.set_state(db_session, rec.id, "w_old", STATE_WHITELIST)
    db_session.flush()
    image_tag_repo.replace_autotag_results(
        db_session, rec.id,
        whitelist=[{"tag_text": "w_new", "raw_tag": "w_new", "confidence": 0.5}],
        unmatched=[],
        model_id=None,
    )
    db_session.flush()
    names = {r.tag_text for r in _all_rows(db_session, rec.id)}
    assert names == {"w_old", "w_new"}


def test_does_not_touch_manual(db_session):
    rec = _make_record(db_session)
    image_tag_repo.set_state(db_session, rec.id, "m1", STATE_MANUAL)
    db_session.flush()
    image_tag_repo.replace_autotag_results(
        db_session, rec.id,
        whitelist=[{"tag_text": "m1", "raw_tag": "m1", "confidence": 0.99}],
        unmatched=[],
        model_id=None,
    )
    db_session.flush()
    rows = _all_rows(db_session, rec.id)
    # The 'm1' emission was suppressed by the rank rule — only the
    # manual row exists.
    assert len(rows) == 1
    assert rows[0].state == STATE_MANUAL
    assert rows[0].confidence is None


def test_does_not_touch_individually_accepted(db_session):
    rec = _make_record(db_session)
    image_tag_repo.set_state(
        db_session, rec.id, "acc", STATE_INDIV_ACCEPTED,
        raw_tag="acc", confidence=0.6,
    )
    db_session.flush()
    # The new run emits the same name — should be suppressed.
    image_tag_repo.replace_autotag_results(
        db_session, rec.id,
        whitelist=[{"tag_text": "acc", "raw_tag": "acc", "confidence": 0.95}],
        unmatched=[],
        model_id=None,
    )
    db_session.flush()
    rows = _all_rows(db_session, rec.id)
    assert len(rows) == 1
    assert rows[0].state == STATE_INDIV_ACCEPTED
    assert rows[0].confidence == 0.6


def test_does_not_touch_individually_blocked(db_session):
    rec = _make_record(db_session)
    image_tag_repo.set_state(
        db_session, rec.id, "blk", STATE_INDIV_BLOCKED,
        raw_tag="blk", confidence=0.5,
    )
    db_session.flush()
    image_tag_repo.replace_autotag_results(
        db_session, rec.id,
        whitelist=[{"tag_text": "blk", "raw_tag": "blk", "confidence": 0.95}],
        unmatched=[],
        model_id=None,
    )
    db_session.flush()
    rows = _all_rows(db_session, rec.id)
    assert len(rows) == 1
    assert rows[0].state == STATE_INDIV_BLOCKED


def test_writeable_tags_for_image_returns_position_order(db_session):
    """The repo helper returns rows in pure position order — no
    bucket-by-state sorting."""
    rec = _make_record(db_session)
    # Insert in mixed-state order: whitelist first, then manual, then
    # accepted — positions are sequential.
    image_tag_repo.set_state(db_session, rec.id, "w_first", STATE_WHITELIST)
    image_tag_repo.set_state(db_session, rec.id, "m_second", STATE_MANUAL)
    image_tag_repo.set_state(
        db_session, rec.id, "acc_third", STATE_INDIV_ACCEPTED,
        raw_tag="acc_third", confidence=0.5,
    )
    db_session.flush()
    rows = image_tag_repo.writeable_tags_for_image(db_session, rec.id)
    assert [r.tag_text for r in rows] == ["w_first", "m_second", "acc_third"]


def test_new_whitelist_appends_at_n_desc_by_confidence(db_session):
    """New whitelist names append at positions n..n+k-1 where n is the
    existing writeable count, sorted DESC by confidence."""
    rec = _make_record(db_session)
    image_tag_repo.set_state(db_session, rec.id, "m1", STATE_MANUAL)
    image_tag_repo.set_state(db_session, rec.id, "m2", STATE_MANUAL)
    db_session.flush()

    image_tag_repo.replace_autotag_results(
        db_session, rec.id,
        whitelist=[
            {"tag_text": "low", "raw_tag": "low", "confidence": 0.3},
            {"tag_text": "high", "raw_tag": "high", "confidence": 0.9},
            {"tag_text": "mid", "raw_tag": "mid", "confidence": 0.6},
        ],
        unmatched=[],
        model_id=None,
    )
    db_session.flush()
    writeable = image_tag_repo.writeable_tags_for_image(db_session, rec.id)
    # m1, m2 first (in seed order), then whitelist DESC by conf.
    assert [r.tag_text for r in writeable] == ["m1", "m2", "high", "mid", "low"]
    # Positions are contiguous starting at the existing-writeable count.
    assert [r.position for r in writeable] == [0, 1, 2, 3, 4]


def test_unmatched_merge_with_max_confidence(db_session):
    """Existing unmatched rows merge with new emissions; dedup by raw_tag,
    keep max confidence."""
    rec = _make_record(db_session)
    image_tag_repo.set_state(
        db_session, rec.id, "foo", STATE_UNMATCHED,
        raw_tag="foo", confidence=0.5,
    )
    image_tag_repo.set_state(
        db_session, rec.id, "bar", STATE_UNMATCHED,
        raw_tag="bar", confidence=0.7,
    )
    db_session.flush()

    image_tag_repo.replace_autotag_results(
        db_session, rec.id,
        whitelist=[],
        unmatched=[
            # foo re-emitted with higher conf → update to 0.9.
            {"tag_text": "foo", "raw_tag": "foo", "confidence": 0.9},
            # bar re-emitted with lower conf → keep 0.7.
            {"tag_text": "bar", "raw_tag": "bar", "confidence": 0.2},
            # baz is new.
            {"tag_text": "baz", "raw_tag": "baz", "confidence": 0.8},
        ],
        model_id=None,
    )
    db_session.flush()

    um_rows = [r for r in _all_rows(db_session, rec.id) if r.state == STATE_UNMATCHED]
    by_raw = {r.raw_tag: r for r in um_rows}
    assert by_raw["foo"].confidence == 0.9
    assert by_raw["bar"].confidence == 0.7
    assert by_raw["baz"].confidence == 0.8


def test_unmatched_repack_desc_by_confidence(db_session):
    """After merge, unmatched rows are re-packed at positions starting
    from max(blocked.position)+1, sorted DESC by confidence."""
    rec = _make_record(db_session)
    # Seed an individually_blocked row to anchor the start position.
    image_tag_repo.set_state(
        db_session, rec.id, "blk", STATE_INDIV_BLOCKED,
        raw_tag="blk", confidence=0.5,
    )
    # Seed two existing unmatched.
    image_tag_repo.set_state(
        db_session, rec.id, "lo", STATE_UNMATCHED,
        raw_tag="lo", confidence=0.3,
    )
    image_tag_repo.set_state(
        db_session, rec.id, "mid", STATE_UNMATCHED,
        raw_tag="mid", confidence=0.6,
    )
    db_session.flush()
    blocked_pos = next(
        r.position for r in _all_rows(db_session, rec.id)
        if r.state == STATE_INDIV_BLOCKED
    )

    image_tag_repo.replace_autotag_results(
        db_session, rec.id,
        whitelist=[],
        unmatched=[
            {"tag_text": "hi", "raw_tag": "hi", "confidence": 0.95},
        ],
        model_id=None,
    )
    db_session.flush()

    um_rows = sorted(
        (r for r in _all_rows(db_session, rec.id) if r.state == STATE_UNMATCHED),
        key=lambda r: r.position,
    )
    # Order is DESC by confidence: hi (0.95), mid (0.6), lo (0.3).
    assert [r.raw_tag for r in um_rows] == ["hi", "mid", "lo"]
    # Positions start right after the blocked row.
    assert um_rows[0].position == blocked_pos + 1
    assert um_rows[1].position == blocked_pos + 2
    assert um_rows[2].position == blocked_pos + 3


def test_unmatched_repack_default_start_2000_when_no_blocked(db_session):
    """With no individually_blocked rows, unmatched positions start at 2000."""
    rec = _make_record(db_session)
    image_tag_repo.replace_autotag_results(
        db_session, rec.id,
        whitelist=[],
        unmatched=[
            {"tag_text": "a", "raw_tag": "a", "confidence": 0.9},
            {"tag_text": "b", "raw_tag": "b", "confidence": 0.5},
        ],
        model_id=None,
    )
    db_session.flush()
    um_rows = sorted(
        (r for r in _all_rows(db_session, rec.id) if r.state == STATE_UNMATCHED),
        key=lambda r: r.position,
    )
    assert [r.raw_tag for r in um_rows] == ["a", "b"]
    assert um_rows[0].position == 2000
    assert um_rows[1].position == 2001


def test_emissions_shadowed_by_blocked_are_suppressed(db_session):
    """A whitelist or unmatched emission whose name is in an
    individually_blocked row is suppressed (rank rule)."""
    rec = _make_record(db_session)
    image_tag_repo.set_state(
        db_session, rec.id, "blk", STATE_INDIV_BLOCKED,
        raw_tag="blk", confidence=0.5,
    )
    db_session.flush()
    image_tag_repo.replace_autotag_results(
        db_session, rec.id,
        whitelist=[{"tag_text": "blk", "raw_tag": "blk", "confidence": 0.95}],
        unmatched=[{"tag_text": "blk", "raw_tag": "blk", "confidence": 0.95}],
        model_id=None,
    )
    db_session.flush()
    rows = _all_rows(db_session, rec.id)
    assert len(rows) == 1
    assert rows[0].state == STATE_INDIV_BLOCKED
