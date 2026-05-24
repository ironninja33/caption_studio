import os
import sys
from pathlib import Path

import pytest

# Make the project root importable as `src.*`.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Run Qt offscreen so tests work without a display.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def db_session():
    """In-memory SQLAlchemy session for unit tests.

    Schema is created fresh per test; the engine is disposed at the end of
    the test so global state doesn't leak between tests.
    """
    from sqlalchemy import create_engine, event
    from sqlalchemy.orm import sessionmaker
    from src.db.schema import Base

    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _on_connect(conn, _):
        conn.cursor().execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    SessionFactory = sessionmaker(bind=engine, expire_on_commit=False)
    session = SessionFactory()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()
