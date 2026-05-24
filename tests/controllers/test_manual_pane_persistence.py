"""Phase 6.x: every right-pane selection in the manual captioner persists
across an app restart (gemini model + prompt, HF caption model + prompt, HF
tag model, batch size, threshold, harmonize/hide checkboxes).
"""
import pytest

from src.models.settings import AppSettings
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.tag_vocabulary import TagVocabulary
from src.views.manual.manual_view import ManualCaptionerView
from src.controllers.manual_controller import ManualCaptionerController


@pytest.fixture
def fresh_settings(qapp, tmp_path, monkeypatch):
    from src.db import engine as db_engine
    config = tmp_path / "config"
    monkeypatch.setattr(AppSettings, "CONFIG_DIR", config)
    monkeypatch.setattr(AppSettings, "SETTINGS_FILE", config / "settings.json")
    monkeypatch.setattr(AppSettings, "GEMINI_PROMPTS_DIR", config / "g")
    monkeypatch.setattr(AppSettings, "HF_PROMPTS_DIR", config / "h")
    AppSettings._instance = None
    db_engine.reset_for_tests()
    # Seed both prompt directories so the dropdowns have items to restore to.
    (config / "g").mkdir(parents=True, exist_ok=True)
    (config / "h").mkdir(parents=True, exist_ok=True)
    (config / "g" / "describe.txt").write_text("...", encoding="utf-8")
    (config / "g" / "tag.txt").write_text("...", encoding="utf-8")
    (config / "h" / "fancy.txt").write_text("...", encoding="utf-8")
    (config / "h" / "plain.txt").write_text("...", encoding="utf-8")
    yield AppSettings.instance()
    AppSettings._instance = None
    db_engine.reset_for_tests()


def _make_controller(settings, *, with_settings_controller=False):
    dm = DirectoryModel()
    cm = ImageCollectionModel()
    tv = TagVocabulary()
    view = ManualCaptionerView()
    sc = None
    if with_settings_controller:
        from src.controllers.settings_controller import SettingsController
        sc = SettingsController(settings, collection_model=cm)
    return ManualCaptionerController(
        view, cm, tv, dm, settings, settings_controller=sc,
    ), view


def test_combo_change_writes_setting(fresh_settings, qapp):
    settings = fresh_settings
    settings.hf_caption_models = ["org/cap-a", "org/cap-b"]
    settings.hf_tag_models = ["SmilingWolf/wd-eva02", "lodestones/taggerine"]
    ctrl, view = _make_controller(settings)

    # User picks the second HF caption model and a different prompt.
    view.model_pane.hf_section.model_combo.setCurrentText("org/cap-b")
    view.model_pane.hf_section.prompt_combo.setCurrentText("plain")
    view.model_pane.gemini_section.prompt_combo.setCurrentText("tag")
    view.model_pane.tagger_section.model_combo.setCurrentText(
        "lodestones/taggerine"
    )
    qapp.processEvents()

    assert settings.last_manual_hf_caption_model == "org/cap-b"
    assert settings.last_manual_hf_caption_prompt == "plain"
    assert settings.last_manual_gemini_prompt == "tag"
    assert settings.last_manual_hf_tag_model == "lodestones/taggerine"


def test_settings_restored_on_new_controller(fresh_settings, qapp):
    settings = fresh_settings
    settings.hf_caption_models = ["org/cap-a", "org/cap-b"]
    settings.hf_tag_models = ["SmilingWolf/wd-eva02", "lodestones/taggerine"]

    # Pre-seed every persisted field as if the user had previously chosen them.
    settings.last_manual_hf_caption_model = "org/cap-b"
    settings.last_manual_hf_caption_prompt = "plain"
    settings.last_manual_gemini_prompt = "tag"
    settings.last_manual_hf_tag_model = "lodestones/taggerine"
    settings.tagger_batch_size = 8
    settings.harmonize_autotags = False
    settings.hide_unmatched_autotags = True
    settings.save()

    # "Restart" — build a brand-new controller against the same settings file.
    ctrl, view = _make_controller(settings)

    assert view.model_pane.hf_section.model_combo.currentText() == "org/cap-b"
    assert view.model_pane.hf_section.prompt_combo.currentText() == "plain"
    assert view.model_pane.gemini_section.prompt_combo.currentText() == "tag"
    assert view.model_pane.tagger_section.model_combo.currentText() == (
        "lodestones/taggerine"
    )
    assert view.model_pane.tagger_section.batch_size_spin.value() == 8
    assert view.model_pane.tagger_section.harmonize_chk.isChecked() is False
    assert view.model_pane.tagger_section.hide_unmatched_chk.isChecked() is True


def test_persisted_value_no_longer_in_list_is_skipped(fresh_settings, qapp):
    """If the previously-selected model has been removed from settings, the
    combo falls back to the first available entry — not the stale value."""
    settings = fresh_settings
    settings.hf_tag_models = ["SmilingWolf/wd-eva02"]
    settings.last_manual_hf_tag_model = "removed/model"
    settings.save()

    ctrl, view = _make_controller(settings)
    assert view.model_pane.tagger_section.model_combo.currentText() == (
        "SmilingWolf/wd-eva02"
    )


def test_batch_size_changes_persist(fresh_settings, qapp):
    settings = fresh_settings
    ctrl, view = _make_controller(settings)
    view.model_pane.tagger_section.batch_size_spin.setValue(12)
    qapp.processEvents()
    assert settings.tagger_batch_size == 12


def test_checkbox_changes_persist(fresh_settings, qapp):
    settings = fresh_settings
    ctrl, view = _make_controller(settings)
    view.model_pane.tagger_section.harmonize_chk.setChecked(False)
    view.model_pane.tagger_section.hide_unmatched_chk.setChecked(True)
    qapp.processEvents()
    assert settings.harmonize_autotags is False
    assert settings.hide_unmatched_autotags is True
