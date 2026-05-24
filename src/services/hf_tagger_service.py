"""HuggingFace tagger service.

Mirrors `HuggingFaceCaptionerService` but for tagger models. The active
backend (`WdEva02Backend`, `PixaiBackend`, ...) is dispatched by model name
via `TaggerBackend.for_model`. The arbiter is consulted on `load_model` to
ensure the captioner is unloaded first if it currently holds the GPU.
"""
from __future__ import annotations

import threading
from pathlib import Path

from src.services.hf_base import HuggingFaceModelService
from src.services.hf_gpu_arbiter import HFGpuArbiter
from src.services.taggers import TaggerBackend


class HuggingFaceTaggerService(HuggingFaceModelService):
    def __init__(self):
        super().__init__()
        self._backend: TaggerBackend | None = None
        self._lock = threading.Lock()

    def is_loaded(self) -> bool:
        return self._backend is not None

    def get_backend(self) -> TaggerBackend | None:
        return self._backend

    def load_model(self, model_name: str):
        with self._lock:
            if (self._current_model_name == model_name
                    and self._backend is not None):
                return
            self.unload_model()

            try:
                # Ensure the captioner (if any) releases the GPU first.
                HFGpuArbiter.instance().acquire(self)
                backend_cls = TaggerBackend.for_model(model_name)
                backend = backend_cls()
                backend.load()
                self._backend = backend
                self._current_model_name = model_name
                self.model_loaded.emit(model_name)
            except Exception as e:
                self._backend = None
                self._current_model_name = None
                HFGpuArbiter.instance().release(self)
                self.load_error.emit(str(e))
                raise

    def unload_model(self):
        if self._backend is not None:
            try:
                self._backend.unload()
            except Exception:
                pass
            self._backend = None
            self._current_model_name = None
            HFGpuArbiter.instance().release(self)
            self.model_unloaded.emit()

    def predict_batch(
        self,
        image_paths: list[Path],
        *,
        batch_size: int = 4,
        stop_event=None,
        progress_callback=None,
        result_callback=None,
    ) -> list[tuple[Path, list[tuple[str, float]]]]:
        """Run the active backend over `image_paths` in chunks of `batch_size`.

        If `result_callback(path, tags)` is provided, it's invoked for every
        finished image as soon as that chunk's inference completes — the
        caller can then commit per-image durability without waiting for the
        whole job. The returned list is still populated (so existing callers
        keep working), but per-image callers can ignore it.
        """
        if self._backend is None:
            raise RuntimeError("No tagger model loaded")

        results: list[tuple[Path, list[tuple[str, float]]]] = []
        total = len(image_paths)
        idx = 0
        while idx < total:
            if stop_event is not None and stop_event.is_set():
                break
            chunk = image_paths[idx: idx + batch_size]
            chunk_results = self._backend.infer_batch(chunk)
            for path, tags in zip(chunk, chunk_results):
                results.append((path, tags))
                if result_callback is not None:
                    result_callback(path, tags)
            idx += len(chunk)
            if progress_callback is not None:
                progress_callback(idx, total)
        return results
