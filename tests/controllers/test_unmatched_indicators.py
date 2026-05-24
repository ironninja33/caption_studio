"""Visual indicators for unmatched autotag tags:
- Red asterisk on thumbnails whose CaptionItem has unmatched rows.
- Red foreground on subdir-list items that contain such images.
- A single user-configurable color drives both indicators plus the caption
  pane's unmatched rendering (`AppSettings.unmatched_highlight_color`).
"""
from pathlib import Path

import pytest
from PIL import Image
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QBrush, QColor

from src.models.caption_item import CaptionItem
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.settings import AppSettings
from src.models.tag_vocabulary import TagVocabulary
from src.views.manual.manual_view import ManualCaptionerView
from src.views.manual.thumbnail_delegate import HasUnmatchedRole
from src.controllers.manual_controller import ManualCaptionerController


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
    data.mkdir()
    for sub_i, sub_name in enumerate(("sub_a", "sub_b")):
        sub = data / sub_name
        sub.mkdir()
        for img_i in range(2):
            color = (40 + sub_i * 80, 100, 150 + img_i * 30)
            Image.new("RGB", (8, 8), color).save(sub / f"{sub_name}_{img_i}.png")
            (sub / f"{sub_name}_{img_i}.txt").write_text(
                "seed, A caption.", encoding="utf-8",
            )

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

    yield ctrl, view, cm, settings

    AppSettings._instance = None
    db_engine.reset_for_tests()


def _thumbnail_unmatched_flags(view) -> list[bool]:
    model = view.thumbnail_pane._model
    return [
        bool(model.data(model.index(i, 0), HasUnmatchedRole))
        for i in range(model.rowCount())
    ]


def _subdir_brushes(view) -> dict[str, QBrush]:
    pane = view.subdirectory_pane
    out = {}
    for i in range(pane.dir_list.count()):
        item = pane.dir_list.item(i)
        out[pane._name_of(item)] = item.foreground()
    return out


# ---- setting persistence ------------------------------------------------

def test_default_unmatched_color(controller):
    _, _, _, settings = controller
    assert settings.unmatched_highlight_color == "#B71C1C"


def test_setting_change_persists(controller, qapp):
    _, _, _, settings = controller
    settings.unmatched_highlight_color = "#1565C0"
    settings.save()
    AppSettings._instance = None
    s2 = AppSettings.instance()
    assert s2.unmatched_highlight_color == "#1565C0"


# ---- thumbnail asterisk -------------------------------------------------

def test_thumbnail_asterisk_flag_set_after_tagger_run(controller, qapp):
    ctrl, view, cm, _ = controller
    # Select first image (single-select).
    ctrl.on_subdirectory_selected("sub_a")
    qapp.processEvents()
    ctrl.on_selection_changed([0])
    qapp.processEvents()

    item = cm.get_item(0)
    ctrl._tagger_pending_items = [item]
    ctrl._on_tag_result(0, [("alien_thing", 0.9)])
    qapp.processEvents()

    flags = _thumbnail_unmatched_flags(view)
    # First row should now carry the unmatched flag; the other row from
    # this subdir should not.
    assert flags[0] is True
    assert flags[1] is False


def test_thumbnail_asterisk_cleared_when_unmatched_promoted(controller, qapp):
    ctrl, view, cm, _ = controller
    ctrl.on_subdirectory_selected("sub_a")
    qapp.processEvents()
    ctrl.on_selection_changed([0])
    qapp.processEvents()

    item = cm.get_item(0)
    ctrl._tagger_pending_items = [item]
    ctrl._on_tag_result(0, [("alien_thing", 0.9)])
    qapp.processEvents()
    assert _thumbnail_unmatched_flags(view)[0] is True

    # Promote the only unmatched → flag clears.
    ctrl.on_unmatched_deleted("alien_thing")
    qapp.processEvents()
    assert _thumbnail_unmatched_flags(view)[0] is False


# ---- subdirectory highlight ---------------------------------------------

def test_subdir_highlight_after_tagger_run_only_for_affected(controller, qapp):
    ctrl, view, cm, settings = controller
    # Multi-select both subdirs so the tagger snapshot spans them.
    ctrl.on_subdirectories_selected(["sub_a", "sub_b"])
    qapp.processEvents()

    items = cm.get_displayed_items()
    # Apply unmatched to one item in sub_a only (the first item).
    target = items[0]
    ctrl.on_selection_changed([0])
    qapp.processEvents()
    ctrl._tagger_pending_items = [target]
    ctrl._on_tag_result(0, [("alien_thing", 0.9)])
    qapp.processEvents()

    brushes = _subdir_brushes(view)
    # sub_a (which now contains an image with unmatched) gets the highlight
    # color; sub_b is untouched (default brush).
    hl = QColor(settings.unmatched_highlight_color)
    assert brushes[target.subdirectory].color() == hl
    other_sub = "sub_b" if target.subdirectory == "sub_a" else "sub_a"
    # `setData(ForegroundRole, None)` produces an invalid brush — i.e. the
    # palette default — so a non-highlighted subdir's brush is NOT == hl.
    assert brushes[other_sub].color() != hl


# ---- color setting propagation ------------------------------------------

def test_color_change_repaints_caption_pane(controller, qapp):
    ctrl, view, cm, settings = controller
    # Trigger a single-image unmatched render so we can sample the brush.
    ctrl.on_subdirectory_selected("sub_a")
    qapp.processEvents()
    ctrl.on_selection_changed([0])
    qapp.processEvents()
    item = cm.get_item(0)
    ctrl._tagger_pending_items = [item]
    ctrl._on_tag_result(0, [("aliencolor", 0.9)])
    qapp.processEvents()

    # Find the unmatched tag's QListWidgetItem and read its foreground.
    from src.views.manual.caption_pane import ROLE_IS_UNMATCHED
    lst = view.caption_pane.tag_list
    raws = [lst.item(i) for i in range(lst.count())
            if lst.item(i).data(ROLE_IS_UNMATCHED)]
    assert raws, "expected at least one unmatched row"
    initial_color = raws[0].foreground().color()
    assert initial_color == QColor("#B71C1C")

    # Change the color and rerender.
    settings.unmatched_highlight_color = "#1565C0"
    ctrl._apply_highlight_color()
    qapp.processEvents()
    raws = [lst.item(i) for i in range(lst.count())
            if lst.item(i).data(ROLE_IS_UNMATCHED)]
    assert raws[0].foreground().color() == QColor("#1565C0")
