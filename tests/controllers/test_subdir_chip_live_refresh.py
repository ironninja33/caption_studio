"""When per-image state changes mid-session, the subdir aggregate
`[MAC]` chip must update immediately — not stay stuck on whatever it
read at directory load time. Covers manual tag add, caption set, and
caption clear; relies on `_refresh_indicators_for` doing the targeted
single-subdir chip update."""
from pathlib import Path

import pytest
from PIL import Image

from src.controllers.manual_controller import ManualCaptionerController
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.settings import AppSettings
from src.models.tag_vocabulary import TagVocabulary
from src.utils.state_chip import ABSENT
from src.views.manual.manual_view import ManualCaptionerView


@pytest.fixture
def controller(qapp, tmp_path, monkeypatch):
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

    data = tmp_path / "data"
    sub = data / "sub"
    sub.mkdir(parents=True)
    for i in range(2):
        Image.new("RGB", (8, 8), (i * 80, 100, 200)).save(sub / f"img{i}.png")
        (sub / f"img{i}.txt").write_text("", encoding="utf-8")

    dm = DirectoryModel()
    cm = ImageCollectionModel()
    tv = TagVocabulary()
    view = ManualCaptionerView()
    ctrl = ManualCaptionerController(view, cm, tv, dm, settings)
    dm.load_root(str(data))
    ctrl.on_directory_loaded()
    if ctrl._dir_load_worker is not None:
        ctrl._dir_load_worker.wait()
    qapp.processEvents()
    ctrl._primary_index = 0
    ctrl._selected_indices = [0]
    yield ctrl, cm, view
    AppSettings._instance = None
    db_engine.reset_for_tests()


def _subdir_row_text(view, name="sub") -> str:
    pane = view.subdirectory_pane
    for i in range(pane.dir_list.count()):
        if pane._name_of(pane.dir_list.item(i)) == name:
            return pane.dir_list.item(i).text()
    return ""


def test_typing_a_manual_tag_flips_subdir_chip_M_slot(controller, qapp):
    ctrl, cm, view = controller
    # Two untouched images → chip's M slot is dash.
    assert f"{ABSENT}{ABSENT}{ABSENT}" in _subdir_row_text(view)

    ctrl.on_tag_added("freckles")
    qapp.processEvents()

    # 1 of 2 images now has a manual tag → lowercase 'm'.
    row = _subdir_row_text(view)
    assert "[m" in row, f"expected lowercase 'm' in chip, got: {row}"


def test_setting_a_caption_flips_subdir_chip_C_slot(controller, qapp):
    ctrl, cm, view = controller
    row = _subdir_row_text(view)
    # Chip's C slot starts at dash.
    assert row.rstrip().endswith(f"{ABSENT}]")

    ctrl.on_caption_changed("A descriptive caption.")
    qapp.processEvents()

    row = _subdir_row_text(view)
    # 1 of 2 → lowercase 'c'.
    assert row.rstrip().endswith("c]"), \
        f"expected chip's C slot to flip to 'c', got: {row}"


def test_clearing_a_caption_flips_subdir_chip_C_back_to_dash(controller, qapp):
    ctrl, cm, view = controller
    ctrl.on_caption_changed("Something")
    qapp.processEvents()
    assert _subdir_row_text(view).rstrip().endswith("c]")

    ctrl.on_caption_changed("")  # clear it
    qapp.processEvents()
    assert _subdir_row_text(view).rstrip().endswith(f"{ABSENT}]"), (
        "subdir chip didn't reset when the caption was cleared"
    )


def test_typing_a_tag_on_every_image_promotes_subdir_M_slot_to_uppercase(
    controller, qapp,
):
    """Two images, two manual-tag adds → M slot is uppercase ('all')."""
    ctrl, cm, view = controller
    # Tag image 0.
    ctrl._primary_index = 0
    ctrl._selected_indices = [0]
    ctrl.on_tag_added("alpha")
    qapp.processEvents()
    # Tag image 1.
    ctrl._primary_index = 1
    ctrl._selected_indices = [1]
    ctrl.on_tag_added("beta")
    qapp.processEvents()

    row = _subdir_row_text(view)
    assert "[M" in row, (
        f"expected M slot to be uppercase ('all images manually tagged'), "
        f"got: {row}"
    )
