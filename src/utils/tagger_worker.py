"""HuggingFace tagger worker.

Loads the requested tagger model (if not already loaded) then runs batched
inference. Emits per-image results back to the main thread as they complete.
"""
from __future__ import annotations

import threading
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal

from src.services.hf_tagger_service import HuggingFaceTaggerService


class HuggingFaceTagWorker(QThread):
    progress = pyqtSignal(int, int)
    # (index_in_selection, list[(raw_tag, confidence)])
    image_completed = pyqtSignal(int, list)
    error = pyqtSignal(int, str)
    model_load_failed = pyqtSignal(str)

    def __init__(
        self,
        service: HuggingFaceTaggerService,
        items: list,
        *,
        batch_size: int,
        model_name: str | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.service = service
        self.items = items
        self.batch_size = max(1, int(batch_size))
        self.model_name = model_name
        self._stop_event = threading.Event()

    def stop(self):
        self._stop_event.set()

    def run(self):
        # Phase 1: load model if needed.
        if self.model_name is not None:
            if self._stop_event.is_set():
                return
            try:
                self.service.load_model(self.model_name)
            except Exception as e:
                self.model_load_failed.emit(str(e))
                return

        # Phase 2: batched inference with PER-IMAGE durability.
        # The service invokes `result_callback(path, tags)` as soon as each
        # image's inference finishes. We emit image_completed from there
        # (queued connection → main thread → controller commits to DB).
        # If the app dies mid-batch, every image that already emitted is
        # safely on disk.
        path_to_index = {item.image_path: i for i, item in enumerate(self.items)}
        paths = [item.image_path for item in self.items]
        total = len(paths)

        def _on_progress(done: int, _total: int):
            self.progress.emit(done, total)

        def _on_result(path, tags):
            idx = path_to_index.get(path, -1)
            self.image_completed.emit(idx, tags)

        try:
            self.service.predict_batch(
                paths,
                batch_size=self.batch_size,
                stop_event=self._stop_event,
                progress_callback=_on_progress,
                result_callback=_on_result,
            )
        except Exception as e:
            self.error.emit(-1, str(e))
            return
