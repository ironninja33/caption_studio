"""HF service refactor tests.

These tests intentionally avoid touching the heavy ML imports (`torch`,
`transformers`). They cover the type hierarchy, default state, and signal
surface — i.e. exactly what the refactor changed.
"""
from src.services.hf_base import HuggingFaceModelService
from src.services.hf_captioner_service import HuggingFaceCaptionerService


def test_captioner_inherits_base(qapp):
    service = HuggingFaceCaptionerService()
    assert isinstance(service, HuggingFaceModelService)


def test_captioner_initial_state(qapp):
    service = HuggingFaceCaptionerService()
    assert service.is_loaded() is False
    assert service.get_loaded_model_name() is None


def test_captioner_unload_is_safe_when_nothing_loaded(qapp):
    # No model loaded -> unload should be a no-op and not raise.
    service = HuggingFaceCaptionerService()
    service.unload_model()
    assert service.is_loaded() is False


def test_captioner_predict_without_loaded_model_raises(qapp, tmp_path):
    service = HuggingFaceCaptionerService()
    # We don't need a real image because the guard runs first.
    bogus = tmp_path / "x.png"
    bogus.write_bytes(b"not really an image")
    try:
        service.predict(bogus, "describe")
    except RuntimeError as e:
        assert "No model loaded" in str(e)
    else:
        raise AssertionError("predict() should raise when no model is loaded")


def test_old_huggingface_service_module_is_gone():
    """The old monolithic module must be deleted, not shimmed."""
    import importlib
    try:
        importlib.import_module("src.services.huggingface_service")
    except ModuleNotFoundError:
        return
    raise AssertionError(
        "src.services.huggingface_service should be removed in favor of "
        "hf_base + hf_captioner_service"
    )
