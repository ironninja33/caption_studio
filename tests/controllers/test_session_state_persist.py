"""Manual-captioner session state: subdir selection + active thumbnail
persisted on close + restored on next launch.
"""
import pytest
from PIL import Image

from src.models.settings import AppSettings
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.tag_vocabulary import TagVocabulary
from src.views.manual.manual_view import ManualCaptionerView
from src.controllers.manual_controller import ManualCaptionerController


def _build_dataset(tmp_path):
    """Two subdirs ('alpha', 'beta'), each with two .png + .txt files."""
    data = tmp_path / "data"
    for sub_name in ("alpha", "beta"):
        sub = data / sub_name
        sub.mkdir(parents=True)
        for i in range(2):
            Image.new("RGB", (8, 8), (50 + i * 40, 100, 200)).save(
                sub / f"{sub_name}_{i}.png",
            )
            (sub / f"{sub_name}_{i}.txt").write_text(
                "x", encoding="utf-8",
            )
    return data


def _bootstrap(qapp, tmp_path, monkeypatch):
    from src.db import engine as db_engine
    config = tmp_path / "config"
    monkeypatch.setattr(AppSettings, "CONFIG_DIR", config)
    monkeypatch.setattr(AppSettings, "SETTINGS_FILE", config / "settings.json")
    monkeypatch.setattr(AppSettings, "GEMINI_PROMPTS_DIR", config / "g")
    monkeypatch.setattr(AppSettings, "HF_PROMPTS_DIR", config / "h")
    AppSettings._instance = None
    db_engine.reset_for_tests()
    settings = AppSettings.instance()
    settings.user_tag_onboarding_dismissed = True
    settings.save()
    return settings


def _make_ctrl(settings, data):
    dm = DirectoryModel()
    cm = ImageCollectionModel()
    tv = TagVocabulary()
    view = ManualCaptionerView()
    ctrl = ManualCaptionerController(view, cm, tv, dm, settings)
    dm.load_root(str(data))
    return ctrl, cm, view


def _await_load(ctrl, qapp):
    ctrl.on_directory_loaded()
    if ctrl._dir_load_worker is not None:
        ctrl._dir_load_worker.wait()
    qapp.processEvents()


def test_save_state_captures_subdirs_and_active(qapp, tmp_path, monkeypatch):
    settings = _bootstrap(qapp, tmp_path, monkeypatch)
    data = _build_dataset(tmp_path)
    ctrl, cm, view = _make_ctrl(settings, data)
    _await_load(ctrl, qapp)

    # Multi-select alpha + beta, pick the second item.
    view.subdirectory_pane.select(["alpha", "beta"])
    qapp.processEvents()
    ctrl.on_selection_changed([1])
    qapp.processEvents()

    active = cm.get_item(1)
    expected_rel = f"{active.subdirectory}/{active.image_path.name}"

    ctrl.save_session_state()
    assert settings.last_manual_selected_subdirs == ["alpha", "beta"]
    assert settings.last_manual_active_image == expected_rel


def test_restore_multi_subdir_selection_on_next_launch(qapp, tmp_path, monkeypatch):
    settings = _bootstrap(qapp, tmp_path, monkeypatch)
    data = _build_dataset(tmp_path)
    # Seed settings AS IF the previous session saved this state.
    settings.last_manual_selected_subdirs = ["alpha", "beta"]
    settings.save()

    ctrl, cm, view = _make_ctrl(settings, data)
    _await_load(ctrl, qapp)

    # Both subdirs should be selected; displayed list is the union (4 items).
    assert set(view.subdirectory_pane.get_all_selected()) == {"alpha", "beta"}
    assert len(cm.get_displayed_items()) == 4


def test_restore_active_image_by_relative_path(qapp, tmp_path, monkeypatch):
    settings = _bootstrap(qapp, tmp_path, monkeypatch)
    data = _build_dataset(tmp_path)
    settings.last_manual_selected_subdirs = ["beta"]
    settings.last_manual_active_image = "beta/beta_1.png"
    settings.save()

    ctrl, cm, view = _make_ctrl(settings, data)
    _await_load(ctrl, qapp)

    # The restored active item is beta_1.png.
    item = cm.get_item(ctrl._primary_index)
    assert item is not None
    assert item.image_path.name == "beta_1.png"


def test_restore_skips_missing_subdirs_silently(qapp, tmp_path, monkeypatch):
    """If the dataset no longer contains a previously-saved subdir, the
    restore drops it and proceeds with what remains."""
    settings = _bootstrap(qapp, tmp_path, monkeypatch)
    data = _build_dataset(tmp_path)
    settings.last_manual_selected_subdirs = ["alpha", "gone_subdir"]
    settings.save()

    ctrl, cm, view = _make_ctrl(settings, data)
    _await_load(ctrl, qapp)

    assert view.subdirectory_pane.get_all_selected() == ["alpha"]


def test_restore_skips_missing_active_image(qapp, tmp_path, monkeypatch):
    """If the saved active image no longer exists, no item is forced
    active — the default first-thumbnail selection from the load path
    stands."""
    settings = _bootstrap(qapp, tmp_path, monkeypatch)
    data = _build_dataset(tmp_path)
    settings.last_manual_selected_subdirs = ["alpha"]
    settings.last_manual_active_image = "alpha/deleted_file.png"
    settings.save()

    ctrl, cm, view = _make_ctrl(settings, data)
    _await_load(ctrl, qapp)

    # The default first-thumbnail behavior leaves _primary_index either
    # -1 or 0 depending on auto-select; either is acceptable as long as
    # we didn't crash trying to select a non-existent index.
    assert ctrl._primary_index in (-1, 0)
