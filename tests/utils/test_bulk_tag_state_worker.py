"""BulkTagStateWorker — FIFO ordering, snapshots, error handling."""
from __future__ import annotations

import threading
import time

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.db.schema import Base, ImageRecord, UserTag
from src.repositories import image_tag_repo
from src.repositories.image_tag_repo import STATE_UNMATCHED, STATE_WHITELIST
from src.utils.bulk_tag_state_worker import (
    BulkOperation, BulkTagStateWorker,
)


@pytest.fixture
def open_session_factory():
    # Shared in-memory SQLite that's safe to use from multiple threads —
    # StaticPool keeps the single connection alive across thread switches.
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(eng, "connect")
    def _fk(c, _):
        c.cursor().execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(eng)
    SessionFactory = sessionmaker(bind=eng, expire_on_commit=False)

    def factory():
        return SessionFactory()

    yield factory
    eng.dispose()


def _seed(open_session_factory):
    s = open_session_factory()
    rec1 = ImageRecord(image_hash="a")
    rec2 = ImageRecord(image_hash="b")
    s.add_all([rec1, rec2])
    s.commit()
    image_tag_repo.set_state(
        s, rec1.id, "longhair", STATE_UNMATCHED,
        raw_tag="longhair", confidence=0.7,
    )
    image_tag_repo.set_state(
        s, rec2.id, "longhair", STATE_UNMATCHED,
        raw_tag="longhair", confidence=0.6,
    )
    s.commit()
    img_ids = [rec1.id, rec2.id]
    s.close()
    return img_ids


def _wait_for(condition, qapp, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if condition():
            return True
        qapp.processEvents()
        time.sleep(0.01)
    return False


def test_promote_whitelist_runs_via_worker(qapp, open_session_factory):
    img_ids = _seed(open_session_factory)
    worker = BulkTagStateWorker(open_session=open_session_factory)
    completed: list[tuple[str, dict]] = []
    worker.operation_completed.connect(
        lambda op_id, summary: completed.append((op_id, summary))
    )
    worker.enqueue(BulkOperation(
        op_id="promote_whitelist",
        target_name="longhair",
        image_ids=img_ids,
    ))
    assert _wait_for(lambda: len(completed) == 1, qapp)
    worker.request_stop()
    worker.wait(2000)

    assert completed[0][0] == "promote_whitelist"
    assert completed[0][1]["affected_images"] == 2

    # Verify DB.
    s = open_session_factory()
    try:
        from src.repositories import user_tag_repo
        assert user_tag_repo.get_by_name(s, "longhair") is not None
        for iid in img_ids:
            row = image_tag_repo.get_row_by_name(s, iid, "longhair")
            assert row.state == STATE_WHITELIST
    finally:
        s.close()


def test_fifo_order(qapp, open_session_factory):
    img_ids = _seed(open_session_factory)
    worker = BulkTagStateWorker(open_session=open_session_factory)
    completed: list[str] = []
    worker.operation_completed.connect(
        lambda op_id, _summary: completed.append(op_id)
    )
    worker.enqueue(BulkOperation(
        op_id="promote_whitelist",
        target_name="longhair",
        image_ids=img_ids,
    ))
    worker.enqueue(BulkOperation(
        op_id="blacklist",
        raw_tag="longhair",
        image_ids=img_ids,
    ))
    assert _wait_for(lambda: len(completed) == 2, qapp)
    worker.request_stop()
    worker.wait(2000)
    # FIFO: promote first, blacklist second.
    assert completed == ["promote_whitelist", "blacklist"]


def test_unknown_op_fails_cleanly(qapp, open_session_factory):
    _seed(open_session_factory)
    worker = BulkTagStateWorker(open_session=open_session_factory)
    failed: list[tuple[str, str]] = []
    worker.operation_failed.connect(
        lambda op_id, msg: failed.append((op_id, msg))
    )
    worker.enqueue(BulkOperation(op_id="nope"))
    assert _wait_for(lambda: len(failed) == 1, qapp)
    worker.request_stop()
    worker.wait(2000)
    assert failed[0][0] == "nope"
