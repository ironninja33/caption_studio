"""Phase 0.5: Gemini cache + extras + migration."""
import json
from pathlib import Path

import pytest

from src.models.settings import AppSettings


@pytest.fixture
def settings_in_tmp(tmp_path, monkeypatch):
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


def test_legacy_gemini_models_migrates_to_extras(settings_in_tmp):
    _write_legacy(settings_in_tmp.CONFIG_DIR, {
        "gemini_models": ["gemini-3-pro-preview", "gemini-2.5-pro"],
    })
    s = settings_in_tmp.instance()
    assert s.gemini_extra_models == ["gemini-3-pro-preview", "gemini-2.5-pro"]
    assert "gemini_models" not in s._data


def test_legacy_gemini_models_does_not_clobber_extras(settings_in_tmp):
    _write_legacy(settings_in_tmp.CONFIG_DIR, {
        "gemini_models": ["legacy-model"],
        "gemini_extra_models": ["modern-extra"],
    })
    s = settings_in_tmp.instance()
    assert s.gemini_extra_models == ["modern-extra"]
    assert "gemini_models" not in s._data


def test_legacy_last_bulk_model_migrates(settings_in_tmp):
    _write_legacy(settings_in_tmp.CONFIG_DIR, {
        "last_bulk_model": "gemini-2.5-pro",
    })
    s = settings_in_tmp.instance()
    assert s.last_bulk_gemini_model == "gemini-2.5-pro"
    assert "last_bulk_model" not in s._data


def test_gemini_cache_roundtrip(settings_in_tmp):
    s = settings_in_tmp.instance()
    s.gemini_models_cache = ["m1", "m2"]
    s.gemini_models_cache_fetched_at = "2026-01-01T00:00:00+00:00"
    s.save()

    AppSettings._instance = None  # force reload
    s2 = settings_in_tmp.instance()
    assert s2.gemini_models_cache == ["m1", "m2"]
    assert s2.gemini_models_cache_fetched_at == "2026-01-01T00:00:00+00:00"


def test_last_manual_gemini_model_roundtrip(settings_in_tmp):
    s = settings_in_tmp.instance()
    s.last_manual_gemini_model = "gemini-3.1-pro-preview"
    s.save()
    AppSettings._instance = None
    s2 = settings_in_tmp.instance()
    assert s2.last_manual_gemini_model == "gemini-3.1-pro-preview"


def test_highlight_and_onboarding_defaults(settings_in_tmp):
    s = settings_in_tmp.instance()
    assert s.highlight_unknown_user_tags is False
    assert s.user_tag_onboarding_dismissed is False


def test_old_gemini_models_property_gone(settings_in_tmp):
    s = settings_in_tmp.instance()
    assert not hasattr(s, "gemini_models")
    assert not hasattr(s, "last_bulk_model")
