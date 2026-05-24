"""Phase 1 ImageSyncService tests."""
from pathlib import Path

import pytest
from PIL import Image

from src.db.schema import ImageRecord, ImageTag, ImageCaptionCurrent
from src.models.caption_item import CaptionItem
from src.services import image_sync_service


def _make_png(path: Path, size=(8, 8)):
    Image.new("RGB", size, (255, 0, 0)).save(path, format="PNG")


def _make_item(tmp_path: Path, name: str, content: str | None) -> CaptionItem:
    img = tmp_path / f"{name}.png"
    _make_png(img)
    if content is not None:
        (tmp_path / f"{name}.txt").write_text(content, encoding="utf-8")
    return CaptionItem(img, "sub")


def test_reconcile_with_disk_populates_db(qapp, db_session, tmp_path):
    item = _make_item(tmp_path, "img1", "tag1, tag2, A caption.")
    image_sync_service.reconcile_items(db_session, [item])
    db_session.commit()
    assert db_session.query(ImageRecord).count() == 1
    rec = db_session.query(ImageRecord).first()
    assert rec.width == 8 and rec.height == 8
    assert db_session.query(ImageTag).count() == 2
    cap = db_session.query(ImageCaptionCurrent).first()
    assert cap.text == "A caption."


def test_reconcile_idempotent(qapp, db_session, tmp_path):
    item = _make_item(tmp_path, "img", "a, b, c, A caption.")
    image_sync_service.reconcile_items(db_session, [item])
    db_session.commit()
    image_sync_service.reconcile_items(db_session, [item])
    db_session.commit()
    # No revisions created (text + positions unchanged).
    from src.db.schema import ImageTagRevision
    assert db_session.query(ImageTagRevision).count() == 0
    assert db_session.query(ImageTag).count() == 3


def test_missing_txt_preserves_db(qapp, db_session, tmp_path):
    # Initial reconcile with .txt.
    item = _make_item(tmp_path, "img", "kept_tag, X caption.")
    image_sync_service.reconcile_items(db_session, [item])
    db_session.commit()
    assert db_session.query(ImageTag).count() == 1

    # Remove .txt and reconcile again — DB rows must survive (§4.4 step 3).
    item.caption_path.unlink()
    item2 = CaptionItem(item.image_path, "sub")
    image_sync_service.reconcile_items(db_session, [item2])
    db_session.commit()
    assert db_session.query(ImageTag).count() == 1


def test_reorder_updates_position_no_revision(qapp, db_session, tmp_path):
    """Pure reorder is a position-only update; no revision is created."""
    from src.db.schema import ImageTagRevision

    item = _make_item(tmp_path, "img", "a, b, c, A caption.")
    image_sync_service.reconcile_items(db_session, [item])
    db_session.commit()
    assert db_session.query(ImageTagRevision).count() == 0

    # Reorder on disk (same set, different order).
    item.caption_path.write_text("c, a, b, A caption.", encoding="utf-8")
    item2 = CaptionItem(item.image_path, "sub")
    image_sync_service.reconcile_items(db_session, [item2])
    db_session.commit()

    # Still no revision.
    assert db_session.query(ImageTagRevision).count() == 0
    # Positions reflect the new order.
    rows = (db_session.query(ImageTag)
            .filter_by(image_id=item.record_id)
            .order_by(ImageTag.position)
            .all())
    assert [r.tag_text for r in rows] == ["c", "a", "b"]


def test_tag_set_change_creates_revision(qapp, db_session, tmp_path):
    from src.db.schema import ImageTagRevision

    item = _make_item(tmp_path, "img", "a, b, A caption.")
    image_sync_service.reconcile_items(db_session, [item])
    db_session.commit()

    item.caption_path.write_text("a, b, c, A caption.", encoding="utf-8")
    item2 = CaptionItem(item.image_path, "sub")
    image_sync_service.reconcile_items(db_session, [item2])
    db_session.commit()

    assert db_session.query(ImageTagRevision).count() == 1


def test_history_summary(qapp, db_session, tmp_path):
    # Create an image record by reconciling once.
    item = _make_item(tmp_path, "img1", "hist_tag, Some hist caption.")
    image_sync_service.reconcile_items(db_session, [item])
    db_session.commit()

    # Now simulate "opening a fresh dataset" with the same image content.
    new_dir = tmp_path / "other"
    new_dir.mkdir()
    # Same content as img1.png so the hash matches.
    new_path = new_dir / "img1_copy.png"
    new_path.write_bytes(item.image_path.read_bytes())
    new_item = CaptionItem(new_path, "sub2")

    summary = image_sync_service.matching_history_summary(
        db_session, [new_item]
    )
    assert summary.matched_images == 1
    assert summary.tagged_in_history == 1
    assert summary.captioned_in_history == 1
