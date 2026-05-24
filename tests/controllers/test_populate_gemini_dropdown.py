"""Phase 0.5: SettingsController.populate_gemini_dropdown."""
from unittest.mock import patch

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QComboBox

from src.models.settings import AppSettings
from src.controllers.settings_controller import SettingsController


@pytest.fixture
def settings_in_tmp(tmp_path, monkeypatch):
    AppSettings._instance = None
    config = tmp_path / "config"
    monkeypatch.setattr(AppSettings, "CONFIG_DIR", config)
    monkeypatch.setattr(AppSettings, "SETTINGS_FILE", config / "settings.json")
    monkeypatch.setattr(AppSettings, "GEMINI_PROMPTS_DIR", config / "prompts" / "gemini")
    monkeypatch.setattr(AppSettings, "HF_PROMPTS_DIR", config / "prompts" / "huggingface")
    yield AppSettings.instance()
    AppSettings._instance = None


def _names(combo: QComboBox) -> list[str]:
    out = []
    for i in range(combo.count()):
        data = combo.itemData(i, role=Qt.ItemDataRole.UserRole)
        if isinstance(data, dict) and data.get("name"):
            out.append(data["name"])
        else:
            out.append(combo.itemText(i))
    return out


def test_union_of_cache_and_extras(qapp, settings_in_tmp):
    settings_in_tmp.gemini_models_cache = ["b", "a"]
    settings_in_tmp.gemini_extra_models = ["c", "a"]
    sc = SettingsController(settings_in_tmp)
    combo = QComboBox()
    sc.populate_gemini_dropdown(combo, "manual")
    # Sorted, deduped.
    assert _names(combo) == ["a", "b", "c"]


def test_extras_get_star_prefix(qapp, settings_in_tmp):
    settings_in_tmp.gemini_models_cache = ["api-only"]
    settings_in_tmp.gemini_extra_models = ["extra-only"]
    sc = SettingsController(settings_in_tmp)
    combo = QComboBox()
    sc.populate_gemini_dropdown(combo, "manual")
    extras_data = [combo.itemData(i, role=Qt.ItemDataRole.UserRole)
                   for i in range(combo.count())]
    is_extra = {d["name"]: d.get("is_extra", False) for d in extras_data}
    assert is_extra["extra-only"] is True
    assert is_extra["api-only"] is False
    # Label carries the star for the extra.
    labels = {combo.itemText(i) for i in range(combo.count())}
    assert "★ extra-only" in labels
    assert "api-only" in labels


def test_persisted_selection_restored(qapp, settings_in_tmp):
    settings_in_tmp.gemini_models_cache = ["m1", "m2", "m3"]
    settings_in_tmp.last_manual_gemini_model = "m2"
    sc = SettingsController(settings_in_tmp)
    combo = QComboBox()
    sc.populate_gemini_dropdown(combo, "manual")
    assert combo.currentText() == "m2"


def test_persisted_only_in_extras_is_selectable(qapp, settings_in_tmp):
    settings_in_tmp.gemini_models_cache = []
    settings_in_tmp.gemini_extra_models = ["preview-model"]
    settings_in_tmp.last_manual_gemini_model = "preview-model"
    sc = SettingsController(settings_in_tmp)
    combo = QComboBox()
    sc.populate_gemini_dropdown(combo, "manual")
    # No "(unavailable)" placeholder because it's in extras.
    labels = [combo.itemText(i) for i in range(combo.count())]
    assert not any("unavailable" in lbl for lbl in labels)
    assert combo.currentText() == "★ preview-model"


def test_persisted_missing_shows_placeholder(qapp, settings_in_tmp):
    settings_in_tmp.gemini_models_cache = ["alive"]
    settings_in_tmp.gemini_extra_models = []
    settings_in_tmp.last_manual_gemini_model = "retired"
    sc = SettingsController(settings_in_tmp)
    combo = QComboBox()
    sc.populate_gemini_dropdown(combo, "manual")
    assert combo.itemText(0) == "retired (unavailable)"
    # First item is disabled (the placeholder).
    item = combo.model().item(0)
    assert item.isEnabled() is False


def test_first_item_default_when_no_persisted(qapp, settings_in_tmp):
    settings_in_tmp.gemini_models_cache = ["a", "b"]
    settings_in_tmp.last_manual_gemini_model = None
    sc = SettingsController(settings_in_tmp)
    combo = QComboBox()
    sc.populate_gemini_dropdown(combo, "manual")
    assert combo.currentText() == "a"


def test_selection_change_persists(qapp, settings_in_tmp):
    settings_in_tmp.gemini_models_cache = ["a", "b"]
    sc = SettingsController(settings_in_tmp)
    combo = QComboBox()
    sc.populate_gemini_dropdown(combo, "bulk")
    combo.setCurrentText("b")
    qapp.processEvents()
    assert settings_in_tmp.last_bulk_gemini_model == "b"


def test_placeholder_not_persisted_on_setcurrent(qapp, settings_in_tmp):
    settings_in_tmp.gemini_models_cache = ["alive"]
    settings_in_tmp.last_manual_gemini_model = "retired"
    sc = SettingsController(settings_in_tmp)
    combo = QComboBox()
    sc.populate_gemini_dropdown(combo, "manual")
    # The combo starts on the placeholder; persisted value still "retired".
    assert settings_in_tmp.last_manual_gemini_model == "retired"
    # Change to the real model.
    combo.setCurrentText("alive")
    qapp.processEvents()
    assert settings_in_tmp.last_manual_gemini_model == "alive"


def test_refresh_guard(qapp, settings_in_tmp):
    """Two rapid refresh_gemini_models() calls produce one worker start."""
    settings_in_tmp.gemini_api_key = "dummy"
    sc = SettingsController(settings_in_tmp)
    with patch("src.controllers.settings_controller.GeminiListWorker") as Worker:
        worker_inst = Worker.return_value
        worker_inst.start = lambda: None
        # Don't immediately fire `finished` — leave the in-flight flag set.
        sc.refresh_gemini_models(force=True)
        sc.refresh_gemini_models(force=True)
        assert Worker.call_count == 1


def test_refresh_no_api_key_emits_status(qapp, settings_in_tmp):
    sc = SettingsController(settings_in_tmp)
    received = []
    sc.gemini_models_status.connect(received.append)
    sc.refresh_gemini_models(force=True)
    assert any("API key" in s for s in received)


def test_on_api_key_changed_clears_timestamp_and_refreshes(qapp, settings_in_tmp):
    settings_in_tmp.gemini_api_key = "k"
    settings_in_tmp.gemini_models_cache_fetched_at = "2026-01-01T00:00:00+00:00"
    sc = SettingsController(settings_in_tmp)
    with patch.object(sc, "refresh_gemini_models") as refresh:
        sc.on_api_key_changed()
        assert settings_in_tmp.gemini_models_cache_fetched_at is None
        refresh.assert_called_once_with(force=True)
