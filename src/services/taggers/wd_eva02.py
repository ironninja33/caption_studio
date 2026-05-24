"""SmilingWolf/wd-eva02-large-tagger-v3 backend.

WD-style ONNX model + selected_tags.csv. Inference returns sigmoid logits
over a fixed tag vocabulary. We split outputs by category ('general' vs
'character') so the UI can expose a single "general" threshold while the
backend self-applies the character threshold (§8.6).
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.services.taggers.base import TaggerBackend


_GENERAL_CATEGORY = 0
_CHARACTER_CATEGORY = 4


class WdEva02Backend(TaggerBackend):
    name_prefix = "SmilingWolf/wd-eva02"
    card_default_confidence = 0.35  # general
    character_threshold = 0.85       # character
    card_default_verified = True

    repo_id = "SmilingWolf/wd-eva02-large-tagger-v3"

    def __init__(self, repo_id: str | None = None):
        if repo_id:
            self.repo_id = repo_id
        self._session: Any = None
        self._labels: list[tuple[str, int]] = []  # (tag_name, category)
        self._input_name: str = ""
        self._input_size: int = 448

    # ------------------------------------------------------------------
    # Load / unload
    # ------------------------------------------------------------------
    def load(self) -> None:
        if self._session is not None:
            return
        # Lazy imports so unit tests don't pull onnxruntime + hub.
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        model_path = hf_hub_download(repo_id=self.repo_id, filename="model.onnx")
        labels_path = hf_hub_download(repo_id=self.repo_id, filename="selected_tags.csv")

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in ort.get_available_providers()
            else ["CPUExecutionProvider"]
        )
        self._session = ort.InferenceSession(model_path, providers=providers)

        meta = self._session.get_inputs()[0]
        self._input_name = meta.name
        # Shape is typically [N, H, W, 3] for WD-EVA02 — pick the spatial dim.
        for dim in meta.shape:
            if isinstance(dim, int) and dim > 1:
                self._input_size = dim
                break

        with open(labels_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            self._labels = [(row["name"], int(row.get("category", _GENERAL_CATEGORY)))
                            for row in reader]

    def unload(self) -> None:
        self._session = None
        self._labels = []

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def _preprocess(self, image_path: Path) -> np.ndarray:
        with Image.open(image_path) as img:
            img = img.convert("RGBA")
            # White background composite (matches WD inference reference).
            bg = Image.new("RGBA", img.size, "WHITE")
            bg.paste(img, mask=img)
            img = bg.convert("RGB")
            # Square-pad with white, then resize.
            w, h = img.size
            side = max(w, h)
            square = Image.new("RGB", (side, side), (255, 255, 255))
            square.paste(img, ((side - w) // 2, (side - h) // 2))
            square = square.resize(
                (self._input_size, self._input_size),
                Image.Resampling.BICUBIC,
            )
            arr = np.asarray(square, dtype=np.float32)
            # WD-EVA02 expects BGR (it was trained on TF SavedModels).
            arr = arr[:, :, ::-1]
            return arr

    def infer_batch(self, image_paths: list[Path]) -> list[list[tuple[str, float]]]:
        if self._session is None or not self._labels:
            raise RuntimeError("WdEva02Backend not loaded")
        if not image_paths:
            return []
        batch = np.stack([self._preprocess(p) for p in image_paths], axis=0)
        outputs = self._session.run(None, {self._input_name: batch})[0]
        # outputs: [B, T] sigmoid logits.
        results: list[list[tuple[str, float]]] = []
        for row in outputs:
            tags: list[tuple[str, float]] = []
            for (name, category), score in zip(self._labels, row):
                conf = float(score)
                # Backend self-applies the character threshold; general tags
                # get filtered by the user-visible threshold elsewhere.
                if category == _CHARACTER_CATEGORY:
                    if conf >= self.character_threshold:
                        tags.append((name, conf))
                elif category == _GENERAL_CATEGORY:
                    tags.append((name, conf))
            results.append(tags)
        return results
