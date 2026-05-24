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
