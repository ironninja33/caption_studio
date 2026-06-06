"""Ingestion-order invariant — `.txt` order maps 1:1 to `image_tag.position`.

Covers all three default-state branches (the Q7 dialog choices):
- `manual` (default) via `_reconcile_tags`
- `whitelist` via `_ingest_new_with_default_state`
- `unmatched` via `_ingest_new_with_default_state`

Verifies that the order on disk becomes the order in the DB, regardless
of the tags' alphabetical or any other property.
"""
from pathlib import Path

from PIL import Image

from src.db.schema import ImageTag
from src.models.caption_item import CaptionItem
from src.repositories.image_tag_repo import (
    STATE_MANUAL, STATE_WHITELIST, STATE_UNMATCHED,
)
from src.services import image_sync_service


def _make_item(tmp_path: Path, name: str, content: str) -> CaptionItem:
    img = tmp_path / f"{name}.png"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(img, format="PNG")
    (tmp_path / f"{name}.txt").write_text(content, encoding="utf-8")
    return CaptionItem(img, "sub")


def _positions_by_name(db_session, image_id: int) -> dict[str, int]:
    rows = db_session.query(ImageTag).filter(
        ImageTag.image_id == image_id,
    ).all()
    return {r.tag_text: r.position for r in rows}


def test_ingest_default_manual_preserves_disk_order(qapp, db_session, tmp_path):
    item = _make_item(tmp_path, "img", "c, a, b")
    image_sync_service.reconcile_items(db_session, [item])
    db_session.commit()
    positions = _positions_by_name(db_session, item.record_id)
    assert positions == {"c": 0, "a": 1, "b": 2}
    states = {
        r.tag_text: r.state
        for r in db_session.query(ImageTag).filter(ImageTag.image_id == item.record_id).all()
    }
    assert states == {"c": STATE_MANUAL, "a": STATE_MANUAL, "b": STATE_MANUAL}


def test_ingest_default_whitelist_preserves_disk_order(qapp, db_session, tmp_path):
    item = _make_item(tmp_path, "img", "c, a, b")
    image_sync_service.reconcile_items(
        db_session, [item], default_new_image_state="whitelist",
    )
    db_session.commit()
    positions = _positions_by_name(db_session, item.record_id)
    assert positions == {"c": 0, "a": 1, "b": 2}
    states = {
        r.tag_text: r.state
        for r in db_session.query(ImageTag).filter(ImageTag.image_id == item.record_id).all()
    }
    assert states == {"c": STATE_WHITELIST, "a": STATE_WHITELIST, "b": STATE_WHITELIST}


def test_ingest_default_unmatched_preserves_disk_order(qapp, db_session, tmp_path):
    item = _make_item(tmp_path, "img", "c, a, b")
    image_sync_service.reconcile_items(
        db_session, [item], default_new_image_state="unmatched",
    )
    db_session.commit()
    # Unmatched lives outside the writeable run — positions are 1000+,
    # in disk order.
    positions = _positions_by_name(db_session, item.record_id)
    assert positions == {"c": 1000, "a": 1001, "b": 1002}
    states = {
        r.tag_text: r.state
        for r in db_session.query(ImageTag).filter(ImageTag.image_id == item.record_id).all()
    }
    assert states == {"c": STATE_UNMATCHED, "a": STATE_UNMATCHED, "b": STATE_UNMATCHED}
    # And .txt is rewritten to drop them (writeable run is empty).
    assert item.caption_path.read_text(encoding="utf-8") == ""


def test_reingest_existing_image_preserves_disk_order(qapp, db_session, tmp_path):
    """A `.txt` edited externally between sessions: existing DB rows
    re-anchor their positions to the new on-disk order."""
    item = _make_item(tmp_path, "img", "a, b, c")
    image_sync_service.reconcile_items(db_session, [item])
    db_session.commit()
    assert _positions_by_name(db_session, item.record_id) == {"a": 0, "b": 1, "c": 2}
    # Edit the .txt externally and re-load.
    item.caption_path.write_text("c, a, b", encoding="utf-8")
    item2 = CaptionItem(item.image_path, "sub")
    image_sync_service.reconcile_items(db_session, [item2])
    db_session.commit()
    assert _positions_by_name(db_session, item2.record_id) == {"c": 0, "a": 1, "b": 2}
