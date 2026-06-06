"""Background worker for cross-image tag-state operations (§7.13.3).

The user-facing manual controller submits `BulkOperation` items here.
The worker processes them FIFO on a single thread with its own SQLA
session, so the main thread stays responsive during large walks
(promote-to-whitelist across 10k images, blacklist a noisy raw across
the dataset, etc.).

Atomicity model (§7.13.5):
  - Optimistic in-memory + on-disk update happens on the *main* thread
    in the controller before `enqueue` is called.
  - The worker writes only DB rows + lineage; the controller already
    rewrote the CaptionItems and `.txt` files.
  - On failure, `operation_failed` carries the snapshot so the
    controller can roll back.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from PyQt6.QtCore import QMutex, QThread, QWaitCondition, pyqtSignal


@dataclass
class BulkOperation:
    """One queued bulk operation. The worker dispatches on `op_id`."""
    op_id: str
    target_name: str = ""
    target_user_tag: str | None = None
    sub_mode: str | None = None
    raw_tag: str | None = None
    image_ids: list[int] = field(default_factory=list)
    snapshots: dict[int, list[Any]] = field(default_factory=dict)
    extra: dict = field(default_factory=dict)


class BulkTagStateWorker(QThread):
    operation_started = pyqtSignal(str)           # op_id
    operation_progress = pyqtSignal(str, int, int)  # op_id, done, total
    operation_completed = pyqtSignal(str, dict)   # op_id, summary
    operation_failed = pyqtSignal(str, str)       # op_id, error_msg

    def __init__(self, open_session, parent=None):
        """`open_session` is a zero-arg callable returning a fresh
        SQLAlchemy session."""
        super().__init__(parent)
        self._open_session = open_session
        self._queue: deque[BulkOperation] = deque()
        self._mutex = QMutex()
        self._cond = QWaitCondition()
        self._stop = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def enqueue(self, op: BulkOperation) -> None:
        self._mutex.lock()
        try:
            self._queue.append(op)
            self._cond.wakeOne()
        finally:
            self._mutex.unlock()
        if not self.isRunning():
            self.start()

    def is_busy(self) -> bool:
        self._mutex.lock()
        try:
            return bool(self._queue)
        finally:
            self._mutex.unlock()

    def request_stop(self) -> None:
        self._mutex.lock()
        try:
            self._stop = True
            self._cond.wakeAll()
        finally:
            self._mutex.unlock()

    # ------------------------------------------------------------------
    # Worker loop
    # ------------------------------------------------------------------

    def run(self):
        while True:
            self._mutex.lock()
            try:
                while not self._queue and not self._stop:
                    self._cond.wait(self._mutex)
                if self._stop:
                    return
                op = self._queue.popleft()
            finally:
                self._mutex.unlock()

            self._run_one(op)

    def _run_one(self, op: BulkOperation):
        self.operation_started.emit(op.op_id)
        session = self._open_session()
        if session is None:
            self.operation_failed.emit(op.op_id, "DB unavailable")
            return
        try:
            from src.services import tag_state_service
            handler = {
                "promote_whitelist": self._promote_whitelist,
                "map_to_whitelist": self._map_to_whitelist,
                "blacklist": self._blacklist,
                "delete_from_whitelist": self._delete_from_whitelist,
            }.get(op.op_id)
            if handler is None:
                self.operation_failed.emit(op.op_id, f"unknown op: {op.op_id}")
                return
            summary = handler(session, op, tag_state_service)
            session.commit()
            self.operation_completed.emit(op.op_id, summary)
        except Exception as e:
            try:
                session.rollback()
            except Exception:
                pass
            self.operation_failed.emit(op.op_id, str(e))
        finally:
            try:
                session.close()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Operation handlers
    # ------------------------------------------------------------------

    def _promote_whitelist(self, session, op, svc):
        result = svc.promote_to_whitelist(
            session, op.target_name, loaded_image_ids=op.image_ids,
        )
        return {
            "affected_images": result.affected_images,
            "name": result.name,
            "user_tag_id": result.user_tag_id,
        }

    def _map_to_whitelist(self, session, op, svc):
        result = svc.map_to_whitelist(
            session, op.raw_tag or op.target_name, op.target_user_tag or op.target_name,
            model_id=op.extra.get("model_id"),
            loaded_image_ids=op.image_ids,
        )
        return {
            "affected_images": result.affected_images,
            "name": result.name,
        }

    def _blacklist(self, session, op, svc):
        result = svc.blacklist_raw(
            session, op.raw_tag or op.target_name,
            loaded_image_ids=op.image_ids,
        )
        return {
            "affected_images": result.affected_images,
            "raw_tag": result.raw_tag,
        }

    def _delete_from_whitelist(self, session, op, svc):
        result = svc.delete_whitelist_globally(
            session, op.target_name,
            loaded_image_ids=op.image_ids,
            sub_mode=op.sub_mode or "demote_others",
        )
        return {
            "affected_images": len({c.image_id for c in result.changes}),
            "name": result.name,
            "user_tag_deleted": result.user_tag_deleted,
        }
