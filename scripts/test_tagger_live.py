#!/usr/bin/env python
"""Live end-to-end harness for the autotagger backends.

Usage:
    conda run -n image_preprocessing python scripts/test_tagger_live.py \\
        --model SmilingWolf/wd-eva02-large-tagger-v3 \\
        --image path/to/test_image.png [--batch 1 --threshold 0.35]

Downloads the model on first run (~1.5 GB for WD-EVA02), prints the top-N
tags by confidence, and reports inference latency.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Make `src` importable when invoked directly.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="SmilingWolf/wd-eva02-large-tagger-v3",
        help="HuggingFace tagger model id.",
    )
    parser.add_argument(
        "--image", required=True, type=Path,
        help="Path to a test image.",
    )
    parser.add_argument(
        "--batch", type=int, default=1,
        help="Batch size (the image is repeated `batch` times).",
    )
    parser.add_argument(
        "--threshold", type=float, default=None,
        help="Confidence threshold for general tags (default: model card).",
    )
    parser.add_argument(
        "--top", type=int, default=20,
        help="Print the N highest-confidence tags.",
    )
    args = parser.parse_args()

    if not args.image.exists():
        sys.exit(f"image not found: {args.image}")

    from src.services.taggers.base import TaggerBackend
    backend_cls = TaggerBackend.for_model(args.model)
    backend = backend_cls()

    print(f"Loading {args.model} via {backend_cls.__name__}...")
    t0 = time.time()
    backend.load()
    print(f"Loaded in {time.time() - t0:.2f}s")

    threshold = args.threshold
    if threshold is None:
        threshold = backend.card_default_confidence

    paths = [args.image] * args.batch
    print(f"\nRunning inference on batch of {len(paths)}...")
    t0 = time.time()
    results = backend.infer_batch(paths)
    elapsed = time.time() - t0
    print(f"Inference: {elapsed:.3f}s "
          f"({elapsed / len(paths) * 1000:.1f} ms/image)")

    tags = results[0]
    print(f"\nBackend returned {len(tags)} tags total. "
          f"Top {args.top} (general threshold {threshold}):")
    above = [t for t in tags if t[1] >= threshold]
    above.sort(key=lambda x: -x[1])
    for name, conf in above[: args.top]:
        print(f"  {conf:.3f}  {name}")

    backend.unload()
    print("\nDone.")


if __name__ == "__main__":
    main()
