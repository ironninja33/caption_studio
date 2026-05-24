"""AppSettings split-and-migrate tests.

Phase 0 split `hf_models` into `hf_caption_models` + `hf_tag_models`. Old
settings.json files must be migrated transparently on load.
"""
import json
from pathlib import Path

import pytest

from src.models.settings import AppSettings


@pytest.fixture
def settings_in_tmp(tmp_path, monkeypatch):
    """Redirect AppSettings to a temp dir so tests don't touch the user's real
    config. Each test gets a fresh singleton."""
    AppSettings._instance = None

    config_dir = tmp_path / "config"
    monkeypatch.setattr(AppSettings, "CONFIG_DIR", config_dir)
    monkeypatch.setattr(AppSettings, "SETTINGS_FILE", config_dir / "settings.json")
    monkeypatch.setattr(AppSettings, "GEMINI_PROMPTS_DIR", config_dir / "prompts" / "gemini")
    monkeypatch.setattr(AppSettings, "HF_PROMPTS_DIR", config_dir / "prompts" / "huggingface")

    yield AppSettings

    AppSettings._instance = None


def _write_legacy(config_dir: Path, payload: dict):
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "settings.json").write_text(json.dumps(payload), encoding="utf-8")


def test_legacy_hf_models_migrates_to_caption_models(settings_in_tmp):
    _write_legacy(settings_in_tmp.CONFIG_DIR, {
        "hf_models": ["org/legacy-captioner-1", "org/legacy-captioner-2"],
    })

    s = settings_in_tmp.instance()

    assert s.hf_caption_models == ["org/legacy-captioner-1", "org/legacy-captioner-2"]
    # Legacy key must not survive — we don't want both names diverging.
    assert "hf_models" not in s._data


def test_legacy_hf_models_preserved_across_save_roundtrip(settings_in_tmp):
    _write_legacy(settings_in_tmp.CONFIG_DIR, {
        "hf_models": ["org/legacy-captioner"],
    })
    s = settings_in_tmp.instance()
    s.save()

    on_disk = json.loads(settings_in_tmp.SETTINGS_FILE.read_text())
    assert on_disk["hf_caption_models"] == ["org/legacy-captioner"]
    assert "hf_models" not in on_disk


def test_no_migration_when_caption_models_already_present(settings_in_tmp):
    _write_legacy(settings_in_tmp.CONFIG_DIR, {
        "hf_models": ["org/old"],
        "hf_caption_models": ["org/new"],
    })

    s = settings_in_tmp.instance()
    # The new key wins; the legacy key is dropped.
    assert s.hf_caption_models == ["org/new"]
    assert "hf_models" not in s._data


def test_new_install_has_default_tag_and_caption_models(settings_in_tmp):
    s = settings_in_tmp.instance()
    assert isinstance(s.hf_caption_models, list)
    assert isinstance(s.hf_tag_models, list)
    # All three taggers from the request file are wired into defaults.
    assert any("wd-eva02" in m for m in s.hf_tag_models)
    assert any("pixai-tagger" in m for m in s.hf_tag_models)
    assert any("taggerine" in m for m in s.hf_tag_models)


def test_tagger_settings_defaults(settings_in_tmp):
    s = settings_in_tmp.instance()
    assert s.tagger_batch_size == 4
    assert s.harmonize_autotags is True
    assert s.hide_unmatched_autotags is False


def test_setters_persist(settings_in_tmp):
    s = settings_in_tmp.instance()
    s.hf_caption_models = ["a", "b"]
    s.hf_tag_models = ["t1"]
    s.tagger_batch_size = 8
    s.harmonize_autotags = False
    s.hide_unmatched_autotags = True
    s.save()

    on_disk = json.loads(settings_in_tmp.SETTINGS_FILE.read_text())
    assert on_disk["hf_caption_models"] == ["a", "b"]
    assert on_disk["hf_tag_models"] == ["t1"]
    assert on_disk["tagger_batch_size"] == 8
    assert on_disk["harmonize_autotags"] is False
    assert on_disk["hide_unmatched_autotags"] is True


def test_legacy_hf_models_attribute_removed(settings_in_tmp):
    """The old `hf_models` property should be gone — callers must use the
    new names."""
    s = settings_in_tmp.instance()
    assert not hasattr(s, "hf_models")


def test_existing_hf_tag_models_get_new_defaults_appended(settings_in_tmp):
    """Existing users upgrading should inherit newly-added default taggers."""
    _write_legacy(settings_in_tmp.CONFIG_DIR, {
        "hf_tag_models": [
            "SmilingWolf/wd-eva02-large-tagger-v3",
            "pixai-labs/pixai-tagger-v0.9",
        ],
    })
    s = settings_in_tmp.instance()
    assert any("taggerine" in m for m in s.hf_tag_models)
    # User's existing entries preserved.
    assert "SmilingWolf/wd-eva02-large-tagger-v3" in s.hf_tag_models


def test_migration_does_not_duplicate(settings_in_tmp):
    _write_legacy(settings_in_tmp.CONFIG_DIR, {
        "hf_tag_models": ["lodestones/taggerine"],
    })
    s = settings_in_tmp.instance()
    assert s.hf_tag_models.count("lodestones/taggerine") == 1
