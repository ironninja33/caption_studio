"""Engine + sessionmaker. Process-wide singletons.

Repositories take a `Session` as their first argument; they never reach into
a thread-local. Workers open their own session inside `run()` and commit per
batch (see §4.1 of the design doc).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from src.models.settings import AppSettings


_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def _db_path() -> Path:
    override = os.environ.get("IMAGE_PREPROCESSING_DB_PATH")
    if override:
        return Path(override)
    return AppSettings.CONFIG_DIR / "app.db"


def init_engine(url: Optional[str] = None) -> Engine:
    """Create the engine + session factory. Safe to call once at app startup.

    `url` overrides the default; pass `sqlite:///:memory:` in tests.
    Subsequent calls return the existing engine unless `url` is provided AND
    differs from the current engine's URL — in which case the engine is
    rebuilt (handy for test isolation).
    """
    global _engine, _session_factory, _engine_epoch

    if url is None:
        path = _db_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{path}"

    if _engine is not None and str(_engine.url) == url:
        return _engine

    _engine = create_engine(url, future=True)
    _engine_epoch += 1

    @event.listens_for(_engine, "connect")
    def _enable_sqlite_pragmas(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        # Enforce ON DELETE CASCADE / SET NULL on SQLite.
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    _session_factory = sessionmaker(bind=_engine, expire_on_commit=False, future=True)

    # Bootstrap the schema if the DB is empty. Idempotent thanks to
    # `Base.metadata.create_all`.
    from src.db.bootstrap import init_schema
    init_schema(_engine)

    return _engine


def get_engine() -> Engine:
    if _engine is None:
        return init_engine()
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    if _session_factory is None:
        init_engine()
    assert _session_factory is not None
    return _session_factory


_engine_epoch: int = 0


def reset_for_tests():
    """Drop the cached engine/factory. Tests use this between fixtures."""
    global _engine, _session_factory, _engine_epoch
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _session_factory = None
    # Monotonic bump — long-lived callbacks compare against the value
    # captured at scheduling time so cross-test stragglers don't write
    # into the next fixture's database.
    _engine_epoch += 1


def _get_engine_id():
    """Return a monotonic counter identifying the *current* engine. Two
    calls separated by `reset_for_tests` (or `init_engine` swap) return
    different values. Safe against Python id() recycling."""
    return _engine_epoch if _engine is not None else None
