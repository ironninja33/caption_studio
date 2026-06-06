"""Phase 1 + Phase 5 migration tests.

Verifies that `_fold_tag_state_data` (called from `init_schema`):
- Backfills `image_tag.state` from `origin`.
- Backfills `image_tag.user_tag_id` on `manual` rows whose name matches.
- Folds `image_unmatched_autotag` into `image_tag.state='unmatched'`.
- Folds `image_blocked_passthrough_autotag` into `state='individually_blocked'`.
- Expands `autotag_passthrough_block` policies into per-image blocks.
- Drops the three legacy tables after folding (Phase 5 cleanup).
- Is idempotent.
"""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker

from src.db.schema import (
    Base, UserTag, AutotagMapping, ImageRecord, ImageTag, Model,
)
from src.db.bootstrap import _fold_tag_state_data, init_schema


def _make_engine():
    eng = create_engine("sqlite:///:memory:")

    @event.listens_for(eng, "connect")
    def _fk(c, _):
        c.cursor().execute("PRAGMA foreign_keys=ON")

    return eng


def _create_legacy_tables(conn):
    """The 3 legacy tables are dropped from the schema as of Phase 5.
    Tests still need them present to verify the fold works on upgrades
    from pre-Phase-5 databases."""
    conn.exec_driver_sql("""
        CREATE TABLE image_unmatched_autotag (
            id INTEGER PRIMARY KEY,
            image_id INTEGER NOT NULL REFERENCES image_record(id) ON DELETE CASCADE,
            raw_tag VARCHAR NOT NULL,
            source_model_id INTEGER REFERENCES model(id) ON DELETE SET NULL,
            confidence REAL,
            created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE (image_id, raw_tag, source_model_id)
        )
    """)
    conn.exec_driver_sql("""
        CREATE TABLE image_blocked_passthrough_autotag (
            id INTEGER PRIMARY KEY,
            image_id INTEGER NOT NULL REFERENCES image_record(id) ON DELETE CASCADE,
            raw_tag VARCHAR NOT NULL,
            user_tag_name VARCHAR NOT NULL,
            source_model_id INTEGER REFERENCES model(id) ON DELETE SET NULL,
            confidence REAL,
            created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE (image_id, raw_tag, source_model_id)
        )
    """)
    conn.exec_driver_sql("""
        CREATE TABLE autotag_passthrough_block (
            id INTEGER PRIMARY KEY,
            raw_tag VARCHAR COLLATE NOCASE NOT NULL,
            source_model_id INTEGER REFERENCES model(id) ON DELETE SET NULL,
            created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE (raw_tag, source_model_id)
        )
    """)


@pytest.fixture
def engine_with_data():
    """Engine with the new schema PLUS the three legacy tables, seeded
    the way the live DB looked just before Phase 1 migration."""
    eng = _make_engine()
    Base.metadata.create_all(eng)
    with eng.begin() as conn:
        _create_legacy_tables(conn)

    SessionFactory = sessionmaker(bind=eng, expire_on_commit=False)
    s = SessionFactory()

    cat = UserTag(name="cat")
    dog = UserTag(name="dog")
    navel = UserTag(name="navel")
    s.add_all([cat, dog, navel])
    s.flush()

    m_pixai = Model(kind="tag", provider="huggingface", name="pixai")
    s.add(m_pixai)
    s.flush()

    img1 = ImageRecord(image_hash="h1")
    img2 = ImageRecord(image_hash="h2")
    s.add_all([img1, img2])
    s.flush()

    s.add(ImageTag(image_id=img1.id, tag_text="cat", position=0, origin="user"))
    s.add(ImageTag(image_id=img1.id, tag_text="kitten", position=1, origin="user"))
    s.add(ImageTag(image_id=img2.id, tag_text="dog", position=0, origin="user"))
    s.add(ImageTag(
        image_id=img2.id, tag_text="cat", position=1,
        origin="autotag-harmonized", source_model_id=m_pixai.id,
        confidence=0.91, raw_tag="cat",
    ))
    s.commit()
    s.close()

    # Seed legacy tables via raw SQL.
    with eng.begin() as conn:
        conn.exec_driver_sql(
            "INSERT INTO image_unmatched_autotag "
            "(image_id, raw_tag, source_model_id, confidence, created_at) "
            "VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)",
            (img1.id, "long_hair", m_pixai.id, 0.82),
        )
        conn.exec_driver_sql(
            "INSERT INTO image_unmatched_autotag "
            "(image_id, raw_tag, source_model_id, confidence, created_at) "
            "VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)",
            (img2.id, "long_hair", m_pixai.id, 0.85),
        )
        conn.exec_driver_sql(
            "INSERT INTO image_unmatched_autotag "
            "(image_id, raw_tag, source_model_id, confidence, created_at) "
            "VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)",
            (img2.id, "black_hair", m_pixai.id, 0.70),
        )
        conn.exec_driver_sql(
            "INSERT INTO image_blocked_passthrough_autotag "
            "(image_id, raw_tag, user_tag_name, source_model_id, confidence, created_at) "
            "VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)",
            (img2.id, "navel", "navel", m_pixai.id, 0.62),
        )
        conn.exec_driver_sql(
            "INSERT INTO autotag_passthrough_block "
            "(raw_tag, source_model_id, created_at) "
            "VALUES (?, ?, CURRENT_TIMESTAMP)",
            ("cat", m_pixai.id),
        )

    return eng, img1.id, img2.id, cat.id, dog.id, navel.id, m_pixai.id


def _fetch(eng, sql, **params):
    with eng.connect() as c:
        return [dict(r._mapping) for r in c.execute(text(sql), params)]


def test_fold_assigns_state_from_origin(engine_with_data):
    eng, img1_id, img2_id, *_ = engine_with_data
    with eng.begin() as conn:
        _fold_tag_state_data(conn)

    rows = _fetch(eng, "SELECT tag_text, state FROM image_tag WHERE image_id=:i",
                  i=img1_id)
    by_name = {r["tag_text"]: r["state"] for r in rows
               if r["state"] in ("manual", "whitelist", "individually_accepted",
                                  "individually_blocked")}
    assert by_name["cat"] == "manual"
    assert by_name["kitten"] == "manual"

    rows = _fetch(eng, "SELECT tag_text, state FROM image_tag WHERE image_id=:i",
                  i=img2_id)
    by_name = {r["tag_text"]: r["state"] for r in rows
               if r["state"] in ("manual", "whitelist", "individually_accepted",
                                  "individually_blocked")}
    assert by_name["dog"] == "manual"
    # 'cat' was autotag-harmonized → state=whitelist, then downgraded
    # to individually_blocked by the passthrough_block policy.
    assert by_name["cat"] == "individually_blocked"


def test_fold_unmatched_into_image_tag(engine_with_data):
    eng, img1_id, img2_id, *_ = engine_with_data
    with eng.begin() as conn:
        _fold_tag_state_data(conn)

    rows = _fetch(eng,
                  "SELECT image_id, tag_text, state, raw_tag, confidence, origin "
                  "FROM image_tag WHERE state='unmatched' ORDER BY tag_text")
    assert len(rows) == 3
    raws = {(r["image_id"], r["tag_text"]) for r in rows}
    assert (img1_id, "long_hair") in raws
    assert (img2_id, "long_hair") in raws
    assert (img2_id, "black_hair") in raws
    for r in rows:
        assert r["origin"] == "autotag"
        assert r["raw_tag"] == r["tag_text"]
        assert r["confidence"] is not None


def test_fold_blocked_passthrough_into_image_tag(engine_with_data):
    eng, _i1, img2_id, _ct, _dg, navel_id, _m = engine_with_data
    with eng.begin() as conn:
        _fold_tag_state_data(conn)

    rows = _fetch(eng,
                  "SELECT * FROM image_tag "
                  "WHERE state='individually_blocked' AND tag_text='navel'")
    assert len(rows) == 1
    r = rows[0]
    assert r["image_id"] == img2_id
    assert r["origin"] == "autotag"
    assert r["user_tag_id"] == navel_id
    assert r["confidence"] == pytest.approx(0.62)


def test_fold_drops_legacy_tables(engine_with_data):
    """Phase 5 — legacy tables are DROPped after data is folded."""
    eng, *_ = engine_with_data
    with eng.begin() as conn:
        _fold_tag_state_data(conn)
    with eng.connect() as c:
        names = {row[0] for row in c.exec_driver_sql(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
    assert "image_unmatched_autotag" not in names
    assert "image_blocked_passthrough_autotag" not in names
    assert "autotag_passthrough_block" not in names


def test_fold_is_idempotent(engine_with_data):
    eng, *_ = engine_with_data
    with eng.begin() as conn:
        _fold_tag_state_data(conn)
    counts_first = _fetch(eng,
                          "SELECT state, COUNT(*) AS n FROM image_tag "
                          "GROUP BY state ORDER BY state")
    with eng.begin() as conn:
        _fold_tag_state_data(conn)
    counts_second = _fetch(eng,
                           "SELECT state, COUNT(*) AS n FROM image_tag "
                           "GROUP BY state ORDER BY state")
    assert counts_first == counts_second


def test_init_schema_runs_fold_on_existing_db():
    """Existing pre-Phase-5 DBs (no state column, legacy tables present)
    should migrate cleanly via init_schema."""
    eng = _make_engine()
    with eng.begin() as conn:
        # Build the v-old schema by hand: image_record, user_tag, image_tag
        # WITHOUT state column.
        conn.exec_driver_sql("""
            CREATE TABLE image_record (
                id INTEGER PRIMARY KEY,
                image_hash VARCHAR NOT NULL UNIQUE,
                last_path TEXT,
                first_seen_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                last_seen_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                width INTEGER,
                height INTEGER
            )
        """)
        conn.exec_driver_sql("""
            CREATE TABLE user_tag (
                id INTEGER PRIMARY KEY,
                name VARCHAR COLLATE NOCASE NOT NULL UNIQUE,
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.exec_driver_sql("""
            CREATE TABLE image_tag (
                id INTEGER PRIMARY KEY,
                image_id INTEGER NOT NULL REFERENCES image_record(id) ON DELETE CASCADE,
                tag_text VARCHAR NOT NULL,
                position INTEGER NOT NULL,
                origin VARCHAR NOT NULL,
                source_model_id INTEGER,
                user_tag_id INTEGER,
                raw_tag VARCHAR,
                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.exec_driver_sql(
            "INSERT INTO image_record (id, image_hash) VALUES (1, 'h1')"
        )
        conn.exec_driver_sql(
            "INSERT INTO image_tag (image_id, tag_text, position, origin) "
            "VALUES (1, 'cat', 0, 'user')"
        )

    init_schema(eng)

    with eng.connect() as c:
        cols = c.exec_driver_sql("PRAGMA table_info(image_tag)").fetchall()
        col_names = {row[1] for row in cols}
        assert "state" in col_names
        assert "confidence" in col_names

    rows = _fetch(eng, "SELECT tag_text, state FROM image_tag")
    assert rows == [{"tag_text": "cat", "state": "manual"}]


def test_lineage_table_exists_after_init():
    eng = _make_engine()
    init_schema(eng)
    with eng.connect() as c:
        row = c.exec_driver_sql(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='image_tag_lineage'"
        ).fetchone()
        assert row is not None
