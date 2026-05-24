"""Phase 2 HFGpuArbiter tests."""
from unittest.mock import MagicMock

from src.services.hf_gpu_arbiter import HFGpuArbiter


def test_acquire_unloads_prior_holder():
    arb = HFGpuArbiter()
    a = MagicMock(); a.unload_model = MagicMock()
    b = MagicMock(); b.unload_model = MagicMock()
    arb.acquire(a)
    arb.acquire(b)
    a.unload_model.assert_called_once()
    b.unload_model.assert_not_called()
    assert arb.current_holder() is b


def test_acquire_same_is_noop():
    arb = HFGpuArbiter()
    a = MagicMock(); a.unload_model = MagicMock()
    arb.acquire(a)
    arb.acquire(a)
    a.unload_model.assert_not_called()


def test_release_clears_holder():
    arb = HFGpuArbiter()
    a = MagicMock()
    arb.acquire(a)
    assert arb.current_holder() is a
    arb.release(a)
    assert arb.current_holder() is None


def test_release_other_is_noop():
    arb = HFGpuArbiter()
    a = MagicMock(); b = MagicMock()
    arb.acquire(a)
    arb.release(b)
    assert arb.current_holder() is a


def test_singleton():
    assert HFGpuArbiter.instance() is HFGpuArbiter.instance()
