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
# Each entry: (table_name, column_name, sqlite_type_and_constraints,
#              [optional fill_default])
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
    # state on image_tag — Phase 1 of the tag state refactor (see
    # docs/plans/claude_tag_state_refactor_impl.md). Default 'manual' lets
    # the column add on existing rows without violating NOT NULL; the
    # subsequent data-fold step (`_fold_tag_state_data`) rewrites the
    # value to match the row's true state.
    ("image_tag", "state", "TEXT NOT NULL DEFAULT 'manual'", None),
    # tier on user_tag — distinguishes whitelist canonicals (autotag runs
    # auto-promote matching raws) from individually-accepted canonicals
    # (raws stay 'unmatched'; the user must explicitly accept each per
    # image, with the mapping providing the normalized canonical name).
    # Default 'whitelist' preserves existing behavior for pre-IA-feature
    # rows. See docs/plans/claude_ia_mapping.md.
    ("user_tag", "tier",
     "TEXT NOT NULL DEFAULT 'whitelist'", None),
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
        # Phase 1 of the tag state refactor — backfill state from origin
        # and fold the per-image unmatched + blocked-passthrough tables
        # into image_tag. Idempotent via NOT EXISTS guards.
        _fold_tag_state_data(conn)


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
    if _table_exists(conn, "image_unmatched_autotag"):
        # Pre-Phase-5 DB: still has the legacy table.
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

    # 1c. Backfill autotagged_at from image_unmatched_autotag (legacy
    # table — only present on pre-Phase-5 databases).
    if _table_exists(conn, "image_unmatched_autotag"):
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


def _fold_tag_state_data(conn) -> None:
    """Phase 1 of the tag state refactor (see
    docs/plans/claude_tag_state_refactor_impl.md §6.2).

    Five idempotent steps:
      A. Backfill `image_tag.state` from `origin`.
      B. Backfill `image_tag.user_tag_id` on `manual` rows whose tag_text
         matches a whitelist entry (joinability — no behavior change).
      C. Fold `image_unmatched_autotag` rows into `image_tag` with
         `state='unmatched'`.
      D. Fold `image_blocked_passthrough_autotag` rows into `image_tag`
         with `state='individually_blocked'`.
      E. Expand each `autotag_passthrough_block` policy into per-image
         `state='individually_blocked'` rows (downgrades the matching
         `whitelist` rows). In the live DB this is effectively a no-op
         since no `image_tag` rows have `origin='autotag'` yet.

    Every step uses NOT EXISTS / IS NULL guards so re-running on an
    already-migrated DB is a no-op. The old source tables are NOT
    dropped here — Phase 5 of the refactor handles cleanup once all
    consumers have switched to reading `image_tag.state`.
    """
    # Detect whether the new column exists. If it doesn't (e.g., the
    # ALTER TABLE step earlier didn't run for some reason), bail rather
    # than tripping a misleading SQL error below.
    cols = conn.exec_driver_sql("PRAGMA table_info(image_tag)").fetchall()
    if "state" not in {row[1] for row in cols}:
        return

    # --- A. Backfill state from origin ----------------------------------
    # The live DB has 7,385 rows with origin='user' and 0 with the
    # autotag-* origins; the second/third UPDATEs are precautionary.
    # Only rows whose state is still the column default ('manual') get
    # touched — preserves any explicit state already written by newer code.
    conn.exec_driver_sql("""
        UPDATE image_tag SET state = 'manual'
        WHERE origin = 'user' AND state = 'manual'
    """)
    conn.exec_driver_sql("""
        UPDATE image_tag SET state = 'whitelist'
        WHERE origin = 'autotag-harmonized' AND state = 'manual'
    """)
    conn.exec_driver_sql("""
        UPDATE image_tag SET state = 'whitelist'
        WHERE origin = 'autotag' AND state = 'manual'
    """)

    # --- B. Backfill user_tag_id on manual rows ------------------------
    conn.exec_driver_sql("""
        UPDATE image_tag
        SET user_tag_id = (
            SELECT u.id FROM user_tag u
            WHERE LOWER(u.name) = LOWER(image_tag.tag_text)
            LIMIT 1
        )
        WHERE user_tag_id IS NULL
          AND state = 'manual'
          AND EXISTS (
              SELECT 1 FROM user_tag u
              WHERE LOWER(u.name) = LOWER(image_tag.tag_text)
          )
    """)

    # --- C. Fold image_unmatched_autotag → image_tag (state='unmatched')
    # Skip rows already represented in image_tag (case-insensitive on
    # tag_text) — this is the idempotency guard, and also avoids
    # collisions if the user previously typed the same name manually.
    # `position` is offset by 1000 so unmatched rows sort after any
    # writeable rows in disk order (they don't actually go to .txt).
    if _table_exists(conn, "image_unmatched_autotag"):
        conn.exec_driver_sql("""
            INSERT INTO image_tag
                (image_id, tag_text, position, origin, state,
                 source_model_id, raw_tag, confidence, updated_at)
            SELECT
                u.image_id, u.raw_tag,
                1000 + (
                    SELECT COUNT(*) FROM image_unmatched_autotag u2
                    WHERE u2.image_id = u.image_id AND u2.id <= u.id
                ),
                'autotag', 'unmatched', u.source_model_id, u.raw_tag,
                u.confidence,
                COALESCE(u.created_at, CURRENT_TIMESTAMP)
            FROM image_unmatched_autotag u
            WHERE NOT EXISTS (
                SELECT 1 FROM image_tag t
                WHERE t.image_id = u.image_id
                  AND LOWER(t.tag_text) = LOWER(u.raw_tag)
            )
        """)

    # --- D. Fold image_blocked_passthrough_autotag → individually_blocked
    if _table_exists(conn, "image_blocked_passthrough_autotag"):
        conn.exec_driver_sql("""
            INSERT INTO image_tag
                (image_id, tag_text, position, origin, state,
                 user_tag_id, source_model_id, raw_tag, confidence,
                 updated_at)
            SELECT
                b.image_id, b.user_tag_name,
                2000 + (
                    SELECT COUNT(*) FROM image_blocked_passthrough_autotag b2
                    WHERE b2.image_id = b.image_id AND b2.id <= b.id
                ),
                'autotag', 'individually_blocked',
                (SELECT u.id FROM user_tag u
                 WHERE LOWER(u.name) = LOWER(b.user_tag_name) LIMIT 1),
                b.source_model_id, b.raw_tag, b.confidence,
                COALESCE(b.created_at, CURRENT_TIMESTAMP)
            FROM image_blocked_passthrough_autotag b
            WHERE NOT EXISTS (
                SELECT 1 FROM image_tag t
                WHERE t.image_id = b.image_id
                  AND LOWER(t.tag_text) = LOWER(b.user_tag_name)
            )
        """)

    # --- E. Expand autotag_passthrough_block into per-image rows -------
    # Each policy row says "raw R on model M (or all models) should not
    # auto-promote through the user_tag.name fallback." Under the new
    # model, this means every image_tag row with state='whitelist' that
    # matches R from M (or any model when M is NULL) downgrades to
    # individually_blocked. With only 2 policy rows + 0 'autotag'-origin
    # rows in the live DB, this is effectively a no-op today.
    if _table_exists(conn, "autotag_passthrough_block"):
        conn.exec_driver_sql("""
            UPDATE image_tag
            SET state = 'individually_blocked'
            WHERE state = 'whitelist'
              AND id IN (
                  SELECT t.id
                  FROM image_tag t
                  JOIN autotag_passthrough_block p
                    ON LOWER(t.tag_text) = LOWER(p.raw_tag)
                   AND (p.source_model_id IS NULL
                        OR t.source_model_id = p.source_model_id)
              )
        """)

    # --- F. Phase 5 cleanup — drop the now-redundant legacy tables.
    # Data has been folded into image_tag.state by steps C, D, E; the
    # tables no longer have consumers in the codebase. Safe DROPs (each
    # gated on existence so re-running on an already-cleaned DB is a no-op).
    for legacy in (
        "image_unmatched_autotag",
        "image_blocked_passthrough_autotag",
        "autotag_passthrough_block",
    ):
        if _table_exists(conn, legacy):
            conn.exec_driver_sql(f"DROP TABLE {legacy}")


def _table_exists(conn, name: str) -> bool:
    """SQLite-only: does a table with this name exist?"""
    row = conn.exec_driver_sql(
        f"SELECT 1 FROM sqlite_master WHERE type='table' AND name='{name}'"
    ).fetchone()
    return row is not None
