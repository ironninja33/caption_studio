"""Backfill: pre-existing autotagged / autocaptioned images get
`autotagged_at` / `autocaptioned_at` populated on the next schema init
so the review-tracking feature can mark them eligible."""
from datetime import datetime, timezone

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker

from src.db.bootstrap import init_schema
from src.db.schema import (
    Base, ImageRecord, ImageTag,
    ImageCaptionCurrent, ImageProcessingState,
)


def _engine_with_fk():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _on(c, _):
        c.cursor().execute("PRAGMA foreign_keys=ON")
    return engine


def _session(engine):
    Sf = sessionmaker(bind=engine, expire_on_commit=False)
    return Sf()


def test_autotagged_at_backfilled_from_image_tag(qapp):
    engine = _engine_with_fk()
    Base.metadata.create_all(engine)
    s = _session(engine)
    rec = ImageRecord(image_hash="h1", last_path="/x.jpg")
    s.add(rec)
    s.flush()
    s.add(ImageTag(
        image_id=rec.id, tag_text="cat", position=0,
        origin="autotag-harmonized",
        updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    ))
    s.commit()
    s.close()

    # Re-bootstrap (idempotent). This should infer autotagged_at.
    init_schema(engine)

    s = _session(engine)
    state = s.execute(
        text("SELECT autotagged_at FROM image_processing_state WHERE image_id=:i"),
        {"i": rec.id},
    ).scalar()
    assert state is not None  # was inferred
    s.close()


def test_autotagged_at_backfilled_from_unmatched_state(qapp):
    """Phase 5 — autotagged_at backfill uses image_tag.state='unmatched'
    (the legacy image_unmatched_autotag table is gone)."""
    engine = _engine_with_fk()
    Base.metadata.create_all(engine)
    s = _session(engine)
    rec = ImageRecord(image_hash="h1", last_path="/x.jpg")
    s.add(rec)
    s.flush()
    s.add(ImageTag(
        image_id=rec.id, tag_text="long_hair", position=1000,
        origin="autotag", state="unmatched", raw_tag="long_hair",
        confidence=0.7,
    ))
    s.commit()
    s.close()

    init_schema(engine)

    s = _session(engine)
    state = s.execute(
        text("SELECT autotagged_at FROM image_processing_state WHERE image_id=:i"),
        {"i": rec.id},
    ).scalar()
    assert state is not None
    s.close()


def test_autocaptioned_at_backfilled_from_caption(qapp):
    engine = _engine_with_fk()
    Base.metadata.create_all(engine)
    s = _session(engine)
    rec = ImageRecord(image_hash="h1", last_path="/x.jpg")
    s.add(rec)
    s.flush()
    s.add(ImageCaptionCurrent(
        image_id=rec.id, text="A photo.", origin="auto",
        updated_at=datetime(2026, 1, 3, tzinfo=timezone.utc),
    ))
    s.commit()
    s.close()

    init_schema(engine)

    s = _session(engine)
    state = s.execute(
        text("SELECT autocaptioned_at FROM image_processing_state WHERE image_id=:i"),
        {"i": rec.id},
    ).scalar()
    assert state is not None
    s.close()


def test_backfill_does_not_overwrite_existing_value(qapp):
    """Idempotent: if autotagged_at is already set, backfill leaves it
    alone (in particular, doesn't reset to a later max)."""
    engine = _engine_with_fk()
    Base.metadata.create_all(engine)
    s = _session(engine)
    rec = ImageRecord(image_hash="h1", last_path="/x.jpg")
    s.add(rec)
    s.flush()
    original_ts = datetime(2025, 6, 1, tzinfo=timezone.utc)
    s.add(ImageProcessingState(image_id=rec.id, autotagged_at=original_ts))
    s.add(ImageTag(
        image_id=rec.id, tag_text="cat", position=0,
        origin="autotag-harmonized",
        updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    ))
    s.commit()
    s.close()

    init_schema(engine)

    s = _session(engine)
    state = s.execute(
        text("SELECT autotagged_at FROM image_processing_state WHERE image_id=:i"),
        {"i": rec.id},
    ).scalar()
    s.close()
    # The pre-existing value survives.
    assert str(state).startswith("2025-06-01")


def test_pristine_image_remains_ineligible(qapp):
    """An image with no autotag / autocaption rows should have NULL
    autotagged_at and autocaptioned_at after backfill."""
    engine = _engine_with_fk()
    Base.metadata.create_all(engine)
    s = _session(engine)
    rec = ImageRecord(image_hash="h1", last_path="/x.jpg")
    s.add(rec)
    s.commit()
    s.close()

    init_schema(engine)

    s = _session(engine)
    row = s.execute(
        text("SELECT autotagged_at, autocaptioned_at "
             "FROM image_processing_state WHERE image_id=:i"),
        {"i": rec.id},
    ).first()
    # No row inserted (none of the source tables had a row).
    assert row is None
    s.close()
