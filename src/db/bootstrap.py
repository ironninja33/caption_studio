"""Schema bootstrap.

For a single-user desktop app we don't need an Alembic-style version table on
day one — but we DO need to support future migrations cleanly. The strategy:

1. `init_schema(engine)` runs `Base.metadata.create_all(engine)` on a fresh DB
   so v1 installs work without any external tooling.
2. As soon as the schema needs to evolve in v2+, we stamp the existing
   database with Alembic's initial revision and ship real migrations from
   there.

`src/db/migrations/` holds the Alembic environment so the infrastructure is
already in place; it just isn't load-bearing today.
"""
from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.db.schema import Base


# Lightweight idempotent column adds for tables that already exist on disk.
# When we add a new column to an existing model, `create_all` won't touch
# the existing table; we apply the column here so users upgrading without a
# full Alembic-managed migration don't have to wipe their DB.
#
# Each entry: (table_name, column_name, sqlite_type, [optional fill_default])
_ADD_COLUMN_BACKFILLS = [
    # confidence on image_tag — added when we started ordering matched
    # autotags by descending probability. NULL on existing rows; populated
    # next time the user runs the tagger on the image.
    ("image_tag", "confidence", "REAL", None),
    # reviewed_at on image_processing_state — added for the manual-review
    # tracking feature. NULL means "never reviewed (or reset)". Eligibility
    # to be marked reviewed requires either autotagged_at or autocaptioned_at
    # to be set; a fresh auto event invalidates an existing review.
    ("image_processing_state", "reviewed_at", "DATETIME", None),
]


def init_schema(engine: Engine) -> None:
    """Create any missing tables AND backfill any columns added after the
    initial release. Idempotent."""
    Base.metadata.create_all(engine)

    with engine.begin() as conn:
        for table, column, sqltype, _default in _ADD_COLUMN_BACKFILLS:
            cols = conn.exec_driver_sql(
                f"PRAGMA table_info({table})"
            ).fetchall()
            existing_cols = {row[1] for row in cols}
            if column in existing_cols:
                continue
            conn.exec_driver_sql(
                f"ALTER TABLE {table} ADD COLUMN {column} {sqltype}"
            )
        # After column adds (or on every boot — both are idempotent),
        # backfill auto-event timestamps that older code didn't write.
        # Without this, the review-tracking feature's eligibility check
        # would treat every pre-existing autotagged / autocaptioned image
        # as "no auto event happened", so neither the dwell timer nor the
        # right-click "Mark reviewed" path could mark anything.
        _backfill_auto_event_timestamps(conn)


def _backfill_auto_event_timestamps(conn) -> None:
    """Infer `image_processing_state.autotagged_at` / `autocaptioned_at`
    for rows where the timestamps are NULL but other tables show
    evidence the event happened.

    Three idempotent UPDATEs (each gated on `... IS NULL` so re-running
    on an already-backfilled DB is a no-op):

      1. `image_tag` rows with origin in {'autotag','autotag-harmonized'}
         → set `autotagged_at` to MAX(image_tag.updated_at).
      2. `image_unmatched_autotag` rows (only the tagger writes these)
         → set `autotagged_at` to MAX(image_unmatched_autotag.created_at)
            if still NULL.
      3. `image_caption_current` rows with origin='auto'
         → set `autocaptioned_at` to MAX(image_caption_current.updated_at).

    Also ensures every image referenced by these tables has a row in
    `image_processing_state` (otherwise the UPDATE is a no-op for that
    image because the WHERE matches nothing). The INSERT-OR-IGNORE
    upserts a state row keyed by image_id before each UPDATE.
    """
    # 1a. Ensure state rows exist for every image we're about to update.
    conn.exec_driver_sql("""
        INSERT OR IGNORE INTO image_processing_state (image_id)
        SELECT DISTINCT image_id FROM image_tag
        WHERE origin IN ('autotag', 'autotag-harmonized')
    """)
    conn.exec_driver_sql("""
        INSERT OR IGNORE INTO image_processing_state (image_id)
        SELECT DISTINCT image_id FROM image_unmatched_autotag
    """)
    conn.exec_driver_sql("""
        INSERT OR IGNORE INTO image_processing_state (image_id)
        SELECT DISTINCT image_id FROM image_caption_current
        WHERE origin = 'auto'
    """)

    # 1b. Backfill autotagged_at from image_tag.
    conn.exec_driver_sql("""
        UPDATE image_processing_state
        SET autotagged_at = (
            SELECT MAX(updated_at) FROM image_tag
            WHERE image_tag.image_id = image_processing_state.image_id
              AND image_tag.origin IN ('autotag', 'autotag-harmonized')
        )
        WHERE autotagged_at IS NULL
          AND EXISTS (
            SELECT 1 FROM image_tag
            WHERE image_tag.image_id = image_processing_state.image_id
              AND image_tag.origin IN ('autotag', 'autotag-harmonized')
          )
    """)

    # 1c. Backfill autotagged_at from image_unmatched_autotag (only the
    # tagger writes these rows).
    conn.exec_driver_sql("""
        UPDATE image_processing_state
        SET autotagged_at = (
            SELECT MAX(created_at) FROM image_unmatched_autotag
            WHERE image_unmatched_autotag.image_id
                  = image_processing_state.image_id
        )
        WHERE autotagged_at IS NULL
          AND EXISTS (
            SELECT 1 FROM image_unmatched_autotag
            WHERE image_unmatched_autotag.image_id
                  = image_processing_state.image_id
          )
    """)

    # 1d. Backfill tagged_at to track the autotag event too (some code
    # paths read tagged_at directly).
    conn.exec_driver_sql("""
        UPDATE image_processing_state
        SET tagged_at = autotagged_at
        WHERE tagged_at IS NULL AND autotagged_at IS NOT NULL
    """)

    # 2. Backfill autocaptioned_at from image_caption_current with
    # origin='auto'.
    conn.exec_driver_sql("""
        UPDATE image_processing_state
        SET autocaptioned_at = (
            SELECT MAX(updated_at) FROM image_caption_current
            WHERE image_caption_current.image_id
                  = image_processing_state.image_id
              AND image_caption_current.origin = 'auto'
        )
        WHERE autocaptioned_at IS NULL
          AND EXISTS (
            SELECT 1 FROM image_caption_current
            WHERE image_caption_current.image_id
                  = image_processing_state.image_id
              AND image_caption_current.origin = 'auto'
          )
    """)

    conn.exec_driver_sql("""
        UPDATE image_processing_state
        SET captioned_at = autocaptioned_at
        WHERE captioned_at IS NULL AND autocaptioned_at IS NOT NULL
    """)
