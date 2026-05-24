"""Phase 2 TaggerBackend dispatch tests."""
import pytest

from src.services.taggers.base import TaggerBackend
from src.services.taggers.wd_eva02 import WdEva02Backend
from src.services.taggers.pixai import PixaiBackend
from src.services.taggers.taggerine import TaggerineBackend


def test_dispatch_wd():
    cls = TaggerBackend.for_model("SmilingWolf/wd-eva02-large-tagger-v3")
    assert cls is WdEva02Backend


def test_dispatch_pixai():
    cls = TaggerBackend.for_model("pixai-labs/pixai-tagger-v0.9")
    assert cls is PixaiBackend


def test_dispatch_taggerine():
    cls = TaggerBackend.for_model("lodestones/taggerine")
    assert cls is TaggerineBackend


def test_dispatch_unknown_raises():
    with pytest.raises(ValueError):
        TaggerBackend.for_model("some/other-model")


def test_card_defaults():
    assert WdEva02Backend.card_default_confidence == 0.35
    assert WdEva02Backend.card_default_verified is True
    assert PixaiBackend.card_default_confidence == 0.30
    assert PixaiBackend.card_default_verified is True
    assert TaggerineBackend.card_default_verified is False


def test_backends_instantiable_without_loading(tmp_path):
    """The three concrete backend classes must be instantiable without
    touching the network. `load()` is what does the downloads. `infer_batch`
    before `load` raises a clean RuntimeError rather than crashing or
    silently returning garbage."""
    wd = WdEva02Backend()
    pixai = PixaiBackend()
    tag = TaggerineBackend()
    bogus = tmp_path / "bogus.png"
    bogus.write_bytes(b"")
    import pytest as _pt
    for backend in (wd, pixai, tag):
        with _pt.raises(RuntimeError):
            backend.infer_batch([bogus])
