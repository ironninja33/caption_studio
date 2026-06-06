from pathlib import Path

from google import genai
from google.genai import types


_VISION_DENYLIST_KEYWORDS = (
    "embedding",  # text-embedding models
    "tts",        # text-to-speech
    "audio",      # audio-input/output models
    "image-",     # image-generation/edit endpoints (e.g. "imagen-image-…")
    "imagen",     # imagen image generators
    "veo",        # video generators
)


class GeminiService:
    MIME_TYPES = {
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.png': 'image/png',
        '.gif': 'image/gif',
        '.bmp': 'image/bmp',
        '.webp': 'image/webp',
        '.tiff': 'image/tiff',
    }

    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key)

    def list_models(self) -> list[str]:
        """Discover vision-capable generateContent models.

        Returns sorted list of model names (without the `models/` prefix).
        Raises whatever the SDK raises on auth/network failure.
        """
        out: list[str] = []
        for m in self.client.models.list():
            actions = set(getattr(m, "supported_actions", []) or [])
            if "generateContent" not in actions:
                continue
            name = (m.name or "").removeprefix("models/")
            if not name:
                continue
            lower = name.lower()
            if any(kw in lower for kw in _VISION_DENYLIST_KEYWORDS):
                continue
            out.append(name)
        return sorted(set(out))

    def predict(self, image_path: Path, model_name: str, prompt_text: str) -> str:
        with open(image_path, 'rb') as f:
            image_bytes = f.read()

        ext = image_path.suffix.lower()
        mime_type = self.MIME_TYPES.get(ext, 'image/jpeg')

        # Normalize the display-name decorations that combo boxes attach
        # (notably the leading "★ " for user-added "extras") and then add
        # the canonical "models/" prefix the SDK requires — without it
        # `generate_content` returns 400 INVALID_ARGUMENT.
        model_name = model_name.strip()
        if model_name.startswith("★ "):
            model_name = model_name[2:].lstrip()
        if not model_name.startswith("models/"):
            model_name = f"models/{model_name}"

        response = self.client.models.generate_content(
            model=model_name,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                prompt_text,
            ],
        )

        if response.candidates and response.candidates[0].finish_reason == "PROHIBITED_CONTENT":
            finish_message = getattr(
                response.candidates[0], 'finish_message', 'prohibited'
            )
            raise RuntimeError(f"Content blocked: {finish_message}")

        if response.text:
            return response.text.strip()

        reason = (
            response.candidates[0].finish_reason if response.candidates else "Unknown"
        )
        raise RuntimeError(f"No text generated. Reason: {reason}")

    def predict_batch_sequential(
        self,
        items: list,
        model_name: str,
        prompt_text: str,
        progress_callback=None,
    ) -> list[tuple[Path, str | None]]:
        results = []
        total = len(items)
        for i, item in enumerate(items):
            image_path = item.image_path if hasattr(item, 'image_path') else item[0]
            try:
                caption = self.predict(image_path, model_name, prompt_text)
                results.append((image_path, caption))
            except Exception as e:
                print(f"Gemini error for {image_path.name}: {e}")
                results.append((image_path, None))
            if progress_callback:
                progress_callback(i + 1, total)
        return results
