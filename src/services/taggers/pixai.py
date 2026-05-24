"""pixai-labs/pixai-tagger-v0.9 backend.

PixAI v0.9 is a PyTorch model that pairs a timm-loaded WD-EVA02 backbone
with a custom dense `TaggingHead`. Weights: `model_v0.9.pth`. Vocab:
`tags_v0.9_13k.json` (`tag_map` + `tag_split` for general/character splits).
Card-recommended thresholds: 0.30 general, 0.85 character — the character
threshold is applied internally, the user-visible spinner controls the
general threshold via the harmonization service.
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from src.services.taggers.base import TaggerBackend


class PixaiBackend(TaggerBackend):
    name_prefix = "pixai-labs/pixai-tagger"
    repo_id = "pixai-labs/pixai-tagger-v0.9"
    card_default_confidence = 0.30
    character_threshold = 0.85
    card_default_verified = True

    _INPUT_SIZE = 448
    _NUM_CLASSES = 13461
    _BACKBONE_OUT_DIM = 1024

    def __init__(self):
        self._model = None
        self._transform = None
        self._device = "cpu"
        self._dtype = None
        self._index_to_tag: dict[int, str] = {}
        self._gen_tag_count = 0

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        import torch.nn as nn
        import timm
        import torchvision.transforms as transforms
        from huggingface_hub import hf_hub_download

        weights_path = hf_hub_download(self.repo_id, "model_v0.9.pth")
        tags_path = hf_hub_download(self.repo_id, "tags_v0.9_13k.json")

        with open(tags_path, "r", encoding="utf-8") as f:
            tag_info = json.load(f)
        tag_map = tag_info["tag_map"]
        tag_split = tag_info["tag_split"]
        self._gen_tag_count = tag_split["gen_tag_count"]
        # index → tag name (the JSON stores name → index).
        self._index_to_tag = {v: k for k, v in tag_map.items()}

        # Encoder: WD-EVA02 backbone via timm. `reset_classifier(0)` strips
        # the head so we can attach our own.
        encoder = timm.create_model(
            "hf_hub:SmilingWolf/wd-eva02-large-tagger-v3", pretrained=False,
        )
        encoder.reset_classifier(0)

        class _TaggingHead(nn.Module):
            def __init__(self, in_dim: int, num_classes: int):
                super().__init__()
                self.head = nn.Sequential(nn.Linear(in_dim, num_classes))

            def forward(self, x):
                return torch.sigmoid(self.head(x))

        decoder = _TaggingHead(self._BACKBONE_OUT_DIM, self._NUM_CLASSES)
        model = nn.Sequential(encoder, decoder)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        state = torch.load(weights_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        self._model = model
        self._device = device
        self._dtype = torch.float32  # PixAI doesn't ship at fp16; stay safe.

        self._transform = transforms.Compose([
            transforms.Resize((self._INPUT_SIZE, self._INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    def unload(self) -> None:
        if self._model is None:
            return
        try:
            import torch
            del self._model
            self._model = None
            self._transform = None
            self._index_to_tag.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            self._model = None

    def _preprocess(self, image_path: Path):
        with Image.open(image_path) as img:
            img = self._rgb(img)
            return self._transform(img)

    @staticmethod
    def _rgb(image: Image.Image) -> Image.Image:
        if image.mode == "RGBA":
            bg = Image.new("RGB", image.size, (255, 255, 255))
            bg.paste(image, mask=image.split()[3])
            return bg
        if image.mode == "P":
            return PixaiBackend._rgb(image.convert("RGBA"))
        return image.convert("RGB")

    def infer_batch(self, image_paths: list[Path]) -> list[list[tuple[str, float]]]:
        if self._model is None:
            raise RuntimeError("PixaiBackend not loaded")
        if not image_paths:
            return []

        import torch
        batch = torch.stack([self._preprocess(p) for p in image_paths], dim=0)
        batch = batch.to(self._device, non_blocking=True)
        with torch.inference_mode():
            probs = self._model(batch)  # [B, num_classes]

        results: list[list[tuple[str, float]]] = []
        for row in probs:
            tags: list[tuple[str, float]] = []
            # General tags: emit raw scores. The harmonization service
            # filters by the user-visible threshold.
            for idx in range(self._gen_tag_count):
                conf = float(row[idx].item())
                if conf <= 0.0:
                    continue
                tags.append((self._index_to_tag[idx], conf))
            # Character tags: self-apply the card's character threshold.
            for idx in range(self._gen_tag_count, self._NUM_CLASSES):
                conf = float(row[idx].item())
                if conf >= self.character_threshold:
                    tags.append((self._index_to_tag[idx], conf))
            results.append(tags)
        return results
