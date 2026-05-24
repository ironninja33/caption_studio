"""lodestones/taggerine backend.

Taggerine is a custom DINOv3 ViT-H/16+ tagger; weights live in
``tagger_proto.safetensors`` and the vocab in ``tagger_vocab.json``. The
architecture itself is defined in the repo's
``inference_tagger_standalone.py`` (self-contained, ~700 lines). We pull
that file via huggingface_hub on first load and import it dynamically so
the repo stays the source of truth for the architecture.

This backend does NOT inherit from WdEva02Backend — the file layout and
inference pipeline are different.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from PIL import Image

from src.services.taggers.base import TaggerBackend


class TaggerineBackend(TaggerBackend):
    name_prefix = "lodestones/taggerine"
    repo_id = "lodestones/taggerine"
    card_default_confidence = 0.35
    card_default_verified = False  # threshold isn't pinned by the model card

    # Confidence floor below which we never bother returning tags from the
    # model. The user's UI threshold floats on top of this.
    _MODEL_FLOOR = 0.05

    def __init__(self):
        self._tagger = None  # `Tagger` instance from upstream script
        self._inference_module = None  # the dynamically-imported module

    def load(self) -> None:
        if self._tagger is not None:
            return
        from huggingface_hub import hf_hub_download
        import torch

        # Pull artifacts. The dtype is bf16 on CUDA (the model card's
        # recommendation), float32 on CPU.
        script_path = hf_hub_download(self.repo_id, "inference_tagger_standalone.py")
        ckpt_path = hf_hub_download(self.repo_id, "tagger_proto.safetensors")
        # Prefer the version with categories so we could split general vs
        # character thresholds later. For v1 the categories aren't used —
        # we treat all tags equally and let the user's threshold filter.
        try:
            vocab_path = hf_hub_download(
                self.repo_id, "tagger_vocab_with_categories.json"
            )
        except Exception:
            vocab_path = hf_hub_download(self.repo_id, "tagger_vocab.json")

        # Dynamic import of the upstream module so we don't vendor 700 lines.
        if self._inference_module is None:
            spec = importlib.util.spec_from_file_location(
                "_taggerine_upstream", script_path,
            )
            if spec is None or spec.loader is None:
                raise RuntimeError(
                    f"Failed to load taggerine inference script: {script_path}"
                )
            mod = importlib.util.module_from_spec(spec)
            sys.modules["_taggerine_upstream"] = mod
            spec.loader.exec_module(mod)
            self._inference_module = mod

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self._tagger = self._inference_module.Tagger(
            checkpoint_path=ckpt_path,
            vocab_path=vocab_path,
            device=device,
            dtype=dtype,
        )

    def unload(self) -> None:
        if self._tagger is None:
            return
        # Move the model off the GPU, drop refs, free cache.
        try:
            import torch
            del self._tagger
            self._tagger = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            self._tagger = None

    def infer_batch(self, image_paths: list[Path]) -> list[list[tuple[str, float]]]:
        """Single-image inference loop. Taggerine preserves each input's
        aspect ratio (different image shapes can't share a tensor batch), so
        the upstream library's own predict_batch is also a Python loop.
        """
        if self._tagger is None:
            raise RuntimeError("TaggerineBackend not loaded")
        results: list[list[tuple[str, float]]] = []
        for path in image_paths:
            tags = self._tagger.predict(
                path,
                topk=None,
                threshold=self._MODEL_FLOOR,
            )
            results.append(list(tags))
        return results
