"""Tagger backend protocol + dispatch."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class TaggerBackend(ABC):
    """Concrete tagger backends inherit this.

    The CONFIDENCE thresholds returned by `card_default_*` come from each
    model's HuggingFace card; they're recorded in the `model` table on first
    load so the user can tune them per-model (§8.6).
    """

    #: Model id this backend handles (used by `for_model`'s substring match).
    name_prefix: str = ""

    #: Card-recommended general-purpose threshold.
    card_default_confidence: float = 0.35

    #: Whether the card_default_confidence is verified (False ships a UI
    #: warning so the user knows the number is a guess).
    card_default_verified: bool = True

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def unload(self) -> None: ...

    @abstractmethod
    def infer_batch(self, image_paths: list[Path]) -> list[list[tuple[str, float]]]:
        """Returns one list of (tag, confidence) per image."""

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------
    _registry: list[type["TaggerBackend"]] = []

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.name_prefix:
            TaggerBackend._registry.append(cls)

    @classmethod
    def for_model(cls, model_name: str) -> type["TaggerBackend"]:
        for backend_cls in TaggerBackend._registry:
            if backend_cls.name_prefix and model_name.startswith(backend_cls.name_prefix):
                return backend_cls
            # Looser match for sub-versions: substring on lowercase.
            if backend_cls.name_prefix and backend_cls.name_prefix.lower() in model_name.lower():
                return backend_cls
        raise ValueError(f"No tagger backend registered for model: {model_name!r}")
