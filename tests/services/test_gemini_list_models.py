"""Phase 0.5: GeminiService.list_models() filter."""
from unittest.mock import MagicMock, patch

from src.services.gemini_service import GeminiService


class FakeModel:
    def __init__(self, name, actions):
        self.name = name
        self.supported_actions = actions


def _patched_service(models):
    with patch("src.services.gemini_service.genai.Client") as Client:
        client_inst = MagicMock()
        client_inst.models.list.return_value = iter(models)
        Client.return_value = client_inst
        service = GeminiService("dummy")
        return service


def test_filters_to_generate_content():
    service = _patched_service([
        FakeModel("models/gemini-3-pro-preview", ["generateContent"]),
        FakeModel("models/text-embedding-004", ["embedContent"]),
    ])
    out = service.list_models()
    assert out == ["gemini-3-pro-preview"]


def test_strips_models_prefix():
    service = _patched_service([
        FakeModel("models/gemini-2.5-pro", ["generateContent"]),
    ])
    assert service.list_models() == ["gemini-2.5-pro"]


def test_denylist_drops_image_video_audio():
    service = _patched_service([
        FakeModel("models/gemini-3-pro-preview", ["generateContent"]),
        FakeModel("models/imagen-4", ["generateContent"]),
        FakeModel("models/veo-3-preview", ["generateContent"]),
        FakeModel("models/gemini-tts-audio", ["generateContent"]),
    ])
    out = service.list_models()
    assert out == ["gemini-3-pro-preview"]


def test_sorted_and_deduped():
    service = _patched_service([
        FakeModel("models/gemini-z", ["generateContent"]),
        FakeModel("models/gemini-a", ["generateContent"]),
        FakeModel("models/gemini-a", ["generateContent"]),
    ])
    assert service.list_models() == ["gemini-a", "gemini-z"]


def test_drops_models_with_no_actions():
    service = _patched_service([
        FakeModel("models/gemini-mystery", None),
        FakeModel("models/gemini-real", ["generateContent"]),
    ])
    assert service.list_models() == ["gemini-real"]


def _patched_service_for_predict():
    """Build a service whose client's generate_content can be inspected."""
    with patch("src.services.gemini_service.genai.Client") as Client:
        client_inst = MagicMock()
        resp = MagicMock()
        resp.candidates = []
        resp.text = "a caption"
        client_inst.models.generate_content.return_value = resp
        Client.return_value = client_inst
        service = GeminiService("dummy")
        return service, client_inst


def test_predict_normalizes_bare_model_name_to_canonical(tmp_path):
    """The dropdown supplies bare model names ("gemini-2.5-flash"); the
    SDK rejects them with 400 INVALID_ARGUMENT unless prefixed with
    `models/`. Regression for the singleton-caption bug."""
    from PIL import Image
    img = tmp_path / "a.png"
    Image.new("RGB", (4, 4)).save(img)

    service, client = _patched_service_for_predict()
    out = service.predict(img, "gemini-2.5-flash", "describe")

    assert out == "a caption"
    call = client.models.generate_content.call_args
    assert call.kwargs["model"] == "models/gemini-2.5-flash"


def test_predict_strips_star_decorator_from_extras_label(tmp_path):
    """Combo boxes prefix user-added "extras" models with "★ " for
    display. The Gemini-manual path doesn't strip it (the bulk path
    does), so the raw string `"★ gemini-2.5-flash"` makes it all the
    way to the SDK and fails with 400 INVALID_ARGUMENT. The service is
    the canonical normalization point."""
    from PIL import Image
    img = tmp_path / "a.png"
    Image.new("RGB", (4, 4)).save(img)

    service, client = _patched_service_for_predict()
    service.predict(img, "★ gemini-2.5-flash", "describe")

    call = client.models.generate_content.call_args
    assert call.kwargs["model"] == "models/gemini-2.5-flash"


def test_predict_passes_through_already_prefixed_model_name(tmp_path):
    """If the caller hands us a fully qualified name, don't double-prefix
    it to `models/models/...`."""
    from PIL import Image
    img = tmp_path / "a.png"
    Image.new("RGB", (4, 4)).save(img)

    service, client = _patched_service_for_predict()
    service.predict(img, "models/gemini-2.5-flash", "describe")

    call = client.models.generate_content.call_args
    assert call.kwargs["model"] == "models/gemini-2.5-flash"
