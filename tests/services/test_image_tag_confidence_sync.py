"""image_tag.confidence + image_tag.origin must round-trip through the
ImageSyncService when a tagger run produces matched autotag rows.
"""
from pathlib import Path

import pytest
from PIL import Image

from src.db.schema import ImageTag
from src.models.caption_item import CaptionItem
from src.services import image_sync_service


def _png(path: Path):
    Image.new("RGB", (8, 8), (100, 100, 50)).save(path)


def _make_item(tmp_path: Path, content: str) -> CaptionItem:
    img = tmp_path / "img.png"
    _png(img)
    (tmp_path / "img.txt").write_text(content, encoding="utf-8")
    return CaptionItem(img, "sub")


def test_user_tags_have_null_confidence(qapp, db_session, tmp_path):
    item = _make_item(tmp_path, "alpha, beta, A caption.")
    image_sync_service.reconcile_items(db_session, [item])
    db_session.commit()
    rows = db_session.query(ImageTag).order_by(ImageTag.position).all()
    assert [r.tag_text for r in rows] == ["alpha", "beta"]
    assert all(r.origin == "user" for r in rows)
    assert all(r.confidence is None for r in rows)


def test_autotag_rows_carry_confidence(qapp, db_session, tmp_path):
    item = _make_item(tmp_path, "user_a, A caption.")
    image_sync_service.reconcile_items(db_session, [item])
    db_session.commit()
    # Now simulate a tagger run.
    item.replace_autotag_section(
        matched_with_conf=[("hi", 0.95), ("lo", 0.4)], unmatched_with_conf=[],
    )
    image_sync_service.on_item_changed(db_session, item)
    db_session.commit()

    rows = db_session.query(ImageTag).order_by(ImageTag.position).all()
    assert [r.tag_text for r in rows] == ["user_a", "hi", "lo"]
    # Origin per row.
    assert rows[0].origin == "user" and rows[0].confidence is None
    assert rows[1].origin == "autotag-harmonized" and rows[1].confidence == 0.95
    assert rows[2].origin == "autotag-harmonized" and rows[2].confidence == 0.4


def test_user_tag_persists_when_a_subsequent_tagger_run_replaces_autotags(
    qapp, db_session, tmp_path,
):
    """The user tag (origin='user') must keep its origin/confidence
    NULL after a second tagger run replaces the autotag section."""
    item = _make_item(tmp_path, "stay, A caption.")
    image_sync_service.reconcile_items(db_session, [item])
    db_session.commit()

    item.replace_autotag_section(
        matched_with_conf=[("first", 0.9)], unmatched_with_conf=[],
    )
    image_sync_service.on_item_changed(db_session, item)
    db_session.commit()

    item.replace_autotag_section(
        matched_with_conf=[("second", 0.7)], unmatched_with_conf=[],
    )
    image_sync_service.on_item_changed(db_session, item)
    db_session.commit()

    rows = db_session.query(ImageTag).order_by(ImageTag.position).all()
    assert [r.tag_text for r in rows] == ["stay", "second"]
    assert rows[0].origin == "user" and rows[0].confidence is None
    assert rows[1].origin == "autotag-harmonized" and rows[1].confidence == 0.7
