"""Phase 3 UserTagScanWorker tests."""
from pathlib import Path

import pytest

from src.utils.user_tag_scan_worker import _extract_tags


def test_extract_tags_pure_tag_list():
    # All lowercase, no sentence-end punctuation → every token is a tag.
    # (The previous behavior treated the last token as a caption — see
    # the parse_caption_text refactor that fixed that misclassification.)
    assert _extract_tags("a, b, c") == ["a", "b", "c"]
    assert _extract_tags("only_one_tag") == ["only_one_tag"]


def test_extract_tags_with_caption_prefix():
    assert _extract_tags("dog, cat, A description.") == ["dog", "cat"]


def test_extract_tags_empty_or_caption_only():
    assert _extract_tags("") == []
    assert _extract_tags("A pure caption.") == []


def test_extract_tags_widened_chars():
    """Widened §4.6 regex accepts underscores, hyphens, parens, apostrophes."""
    out = _extract_tags("cat_ears, 1girl, looking_at_viewer, A caption.")
    assert out == ["cat_ears", "1girl", "looking_at_viewer"]


def test_scan_worker_runs_against_fixture(qapp, tmp_path, monkeypatch):
    """End-to-end: worker writes new user_tag rows from a fixture dir."""
    from src.models.settings import AppSettings
    from src.db import engine as db_engine

    config = tmp_path / "config"
    monkeypatch.setattr(AppSettings, "CONFIG_DIR", config)
    monkeypatch.setattr(AppSettings, "SETTINGS_FILE", config / "settings.json")
    monkeypatch.setattr(AppSettings, "GEMINI_PROMPTS_DIR", config / "g")
    monkeypatch.setattr(AppSettings, "HF_PROMPTS_DIR", config / "h")
    AppSettings._instance = None
    db_engine.reset_for_tests()

    # Build a tiny fixture: subdir/foo.txt with two tags.
    sub = tmp_path / "data"
    sub.mkdir()
    (sub / "img1.txt").write_text("alpha, beta, A caption.", encoding="utf-8")
    (sub / "img2.txt").write_text("alpha, gamma, A caption.", encoding="utf-8")

    from src.utils.user_tag_scan_worker import UserTagScanWorker
    worker = UserTagScanWorker(sub)

    done = []
    err = []
    worker.done.connect(lambda new, known: done.append((new, known)))
    worker.error.connect(err.append)
    worker.start()
    worker.wait()
    qapp.processEvents()

    assert not err
    assert done == [(3, 1)]  # alpha, beta, gamma new; second alpha "already known"

    # Re-run is idempotent.
    worker2 = UserTagScanWorker(sub)
    done2 = []
    worker2.done.connect(lambda new, known: done2.append((new, known)))
    worker2.start()
    worker2.wait()
    qapp.processEvents()
    assert done2 == [(0, 4)]  # nothing new

    AppSettings._instance = None
    db_engine.reset_for_tests()
