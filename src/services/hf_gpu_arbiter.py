"""Process-wide arbiter so captioner ⇄ tagger never hold the GPU at the same time.

§4.5 of the design plan. Each `HuggingFaceModelService` subclass that
allocates GPU memory should call `arbiter.acquire(self)` before loading; the
arbiter calls `unload_model()` on whichever service currently holds the GPU.
"""
from __future__ import annotations

import threading
from typing import Optional


class HFGpuArbiter:
    _instance: Optional["HFGpuArbiter"] = None
    _instance_lock = threading.Lock()

    def __init__(self):
        self._lock = threading.Lock()
        self._holder = None  # the service object currently holding the GPU

    @classmethod
    def instance(cls) -> "HFGpuArbiter":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def acquire(self, service) -> None:
        """Reserve the GPU for `service`. If another service holds it,
        unload that one first. Safe to call repeatedly on the same service."""
        with self._lock:
            if self._holder is service:
                return
            if self._holder is not None:
                try:
                    self._holder.unload_model()
                except Exception:
                    pass
            self._holder = service

    def release(self, service) -> None:
        with self._lock:
            if self._holder is service:
                self._holder = None

    def current_holder(self):
        with self._lock:
            return self._holder
