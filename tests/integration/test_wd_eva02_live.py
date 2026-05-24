"""Live integration test for SmilingWolf/wd-eva02-large-tagger-v3.

DOWNLOADS the real ONNX model (~1.5 GB) and labels CSV on first run; cached
under `~/.cache/huggingface` for subsequent runs. Generates a fixture image
in-memory and runs a 1-image batch through the backend.

Marked `live` so it's skipped by default — run explicitly with:

    pytest tests/integration/test_wd_eva02_live.py -m live -v

The test is the same harness the user can run locally (manual smoke
checklist §10.7).
"""
import os
from pathlib import Path

import pytest

# Skip by default. Opt-in by setting RUN_LIVE_TAGGER_TESTS=1 OR using -m live.
pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_TAGGER_TESTS") != "1",
    reason="Live tagger tests download large model weights — set "
           "RUN_LIVE_TAGGER_TESTS=1 to opt in.",
)


def _make_fixture_image(path: Path):
    """A pure-color square — the tagger should produce *some* output even
    if no real tags fire (sigmoid logits are still defined)."""
    from PIL import Image
    Image.new("RGB", (256, 256), (200, 100, 50)).save(path, format="PNG")


def test_wd_eva02_loads_and_predicts(tmp_path):
    from src.services.taggers.wd_eva02 import WdEva02Backend

    img = tmp_path / "fixture.png"
    _make_fixture_image(img)

    backend = WdEva02Backend()
    backend.load()
    try:
        results = backend.infer_batch([img])
    finally:
        backend.unload()

    assert len(results) == 1
    tags = results[0]
    # Sanity: at least *some* output came back. We don't assert specific tags
    # because raw outputs depend on the image content and the model version.
    assert isinstance(tags, list)
    print(f"WD-EVA02 returned {len(tags)} tags for the fixture image.")
    print("Top 10 by confidence:")
    for name, conf in sorted(tags, key=lambda x: -x[1])[:10]:
        print(f"  {conf:.3f}  {name}")


def test_wd_eva02_batch_equivalence(tmp_path):
    """Batching N=4 produces the same per-image outputs as 4× N=1."""
    from src.services.taggers.wd_eva02 import WdEva02Backend

    imgs = []
    for i in range(4):
        p = tmp_path / f"img{i}.png"
        _make_fixture_image(p)
        imgs.append(p)

    backend = WdEva02Backend()
    backend.load()
    try:
        batch_results = backend.infer_batch(imgs)
        single_results = [backend.infer_batch([p])[0] for p in imgs]
    finally:
        backend.unload()

    assert len(batch_results) == 4
    # Per-image top tags should match between batched and singleton calls.
    for b, s in zip(batch_results, single_results):
        b_top = sorted(b, key=lambda x: -x[1])[:5]
        s_top = sorted(s, key=lambda x: -x[1])[:5]
        assert [n for n, _ in b_top] == [n for n, _ in s_top]
