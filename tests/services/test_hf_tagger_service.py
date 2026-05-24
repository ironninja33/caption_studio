"""Phase 2 HuggingFaceTaggerService tests with a mocked backend."""
from pathlib import Path

import pytest

from src.services.hf_tagger_service import HuggingFaceTaggerService
from src.services.hf_gpu_arbiter import HFGpuArbiter
from src.services.taggers.base import TaggerBackend


class _StubBackend(TaggerBackend):
    name_prefix = "stub/"
    card_default_confidence = 0.5

    def __init__(self):
        self.loaded = False

    def load(self):
        self.loaded = True

    def unload(self):
        self.loaded = False

    def infer_batch(self, image_paths):
        return [[(f"tag_for_{p.stem}", 0.9)] for p in image_paths]


@pytest.fixture(autouse=True)
def _reset_arbiter():
    """Each test starts with a fresh arbiter state — otherwise a previous
    test's service ref keeps the arbiter holding it across tests."""
    arb = HFGpuArbiter.instance()
    arb._holder = None
    yield
    arb._holder = None


def test_load_unload_emit_signals(qapp):
    svc = HuggingFaceTaggerService()
    received = []
    svc.model_loaded.connect(lambda n: received.append(("loaded", n)))
    svc.model_unloaded.connect(lambda: received.append(("unloaded",)))

    svc.load_model("stub/foo")
    assert svc.is_loaded() is True
    svc.unload_model()
    assert svc.is_loaded() is False
    assert ("loaded", "stub/foo") in received
    assert ("unloaded",) in received


def test_predict_batch_chunks(qapp, tmp_path):
    svc = HuggingFaceTaggerService()
    try:
        svc.load_model("stub/foo")
        paths = [tmp_path / f"img{i}.png" for i in range(7)]
        for p in paths:
            p.write_bytes(b"")

        progress = []
        results = svc.predict_batch(
            paths, batch_size=3,
            progress_callback=lambda d, t: progress.append((d, t)),
        )
        assert len(results) == 7
        assert progress[-1] == (7, 7)
        assert [d for d, _ in progress] == [3, 6, 7]
    finally:
        svc.unload_model()


def test_predict_batch_respects_stop_event(qapp, tmp_path):
    import threading
    svc = HuggingFaceTaggerService()
    try:
        svc.load_model("stub/foo")
        stop = threading.Event()
        paths = [tmp_path / f"img{i}.png" for i in range(20)]
        for p in paths:
            p.write_bytes(b"")

        def progress_cb(done, total):
            if done >= 6:
                stop.set()

        results = svc.predict_batch(
            paths, batch_size=3, stop_event=stop,
            progress_callback=progress_cb,
        )
        assert len(results) < 20
    finally:
        svc.unload_model()


def test_load_arbiter_acquire(qapp):
    svc = HuggingFaceTaggerService()
    try:
        svc.load_model("stub/x")
        assert HFGpuArbiter.instance().current_holder() is svc
        svc.unload_model()
        assert HFGpuArbiter.instance().current_holder() is None
    finally:
        # Belt-and-suspenders cleanup if a prior assertion fired.
        if svc.is_loaded():
            svc.unload_model()
