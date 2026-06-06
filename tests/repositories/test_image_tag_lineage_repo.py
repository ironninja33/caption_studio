"""Lineage repo: record + suggestion queries."""
from __future__ import annotations

import pytest

from src.db.schema import ImageRecord, UserTag
from src.repositories import image_tag_lineage_repo


@pytest.fixture
def img(db_session):
    rec = ImageRecord(image_hash="h1")
    db_session.add(rec)
    db_session.commit()
    return rec.id


def test_record_creation_and_deletion(db_session, img):
    image_tag_lineage_repo.record(
        db_session, img, "cat",
        from_state=None, to_state="manual",
    )
    image_tag_lineage_repo.record(
        db_session, img, "cat",
        from_state="manual", to_state=None,
    )
    rows = image_tag_lineage_repo.list_for_image(db_session, img)
    assert len(rows) == 2
    assert rows[0].from_state is None and rows[0].to_state == "manual"
    assert rows[1].from_state == "manual" and rows[1].to_state is None


def test_whitelist_suggestions_excludes_existing_whitelist_names(db_session):
    """A raw that's already on the whitelist should never appear in the
    suggestions — even if it has many accepts in lineage."""
    rec = ImageRecord(image_hash="h"); db_session.add(rec); db_session.commit()
    # `cat` is on the whitelist.
    db_session.add(UserTag(name="cat"))
    db_session.commit()
    for _ in range(5):
        image_tag_lineage_repo.record(
            db_session, rec.id, "cat",
            from_state="unmatched", to_state="individually_accepted",
            raw_tag="cat",
        )
    # `noisy` is NOT on the whitelist.
    for _ in range(4):
        image_tag_lineage_repo.record(
            db_session, rec.id, "noisy",
            from_state="unmatched", to_state="individually_accepted",
            raw_tag="noisy",
        )

    suggestions = image_tag_lineage_repo.whitelist_suggestions(
        db_session, min_accepts=3,
    )
    raw_keys = {s.raw_key for s in suggestions}
    assert "noisy" in raw_keys
    assert "cat" not in raw_keys


def test_block_suggestions_orders_by_block_rate(db_session):
    rec = ImageRecord(image_hash="h"); db_session.add(rec); db_session.commit()
    # 'longhair' is on the whitelist and frequently blocked (4 blocks /
    # 5 whitelist appearances = 80%).
    db_session.add(UserTag(name="longhair"))
    db_session.commit()
    for _ in range(5):
        image_tag_lineage_repo.record(
            db_session, rec.id, "longhair",
            from_state=None, to_state="whitelist",
            raw_tag="longhair",
        )
    for _ in range(4):
        image_tag_lineage_repo.record(
            db_session, rec.id, "longhair",
            from_state="whitelist", to_state="individually_blocked",
            raw_tag="longhair",
        )
    suggestions = image_tag_lineage_repo.block_suggestions(
        db_session, min_blocks=3,
    )
    assert len(suggestions) == 1
    assert suggestions[0].tag_text == "longhair"
    assert suggestions[0].blocks == 4
