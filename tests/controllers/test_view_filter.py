"""View menu filter (Manually tagged / Autotagged / Captioned).

Each checkbox is "show images with this attribute". All-checked is the
default and shows everything. Unchecking a box hides images that have
the attribute; with multiple boxes unchecked, the filter is the AND of
the absences (so e.g. unchecking *Captioned* + *Manually tagged*
leaves only images that are *neither*).

Subdir counts switch to `(visible / total)` whenever any box is
unchecked, and back to plain `(total)` when all three are restored.
"""
from pathlib import Path

import pytest
from PIL import Image

from src.controllers.manual_controller import ManualCaptionerController
from src.models.caption_item import STATE_MANUAL, TagInstance
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.settings import AppSettings
from src.models.tag_vocabulary import TagVocabulary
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
    # 4 images: each set of flags is different so we can pick them
    # apart cleanly with the filter combinations below.
    for i in range(4):
        Image.new("RGB", (8, 8), (i * 30, 100, 200)).save(sub / f"img{i}.png")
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

    # Stamp each item's in-memory state directly so we can exercise the
    # filter without going through tagger/captioner workers.
    items = cm.get_all_items_flat()
    items[0]._tags = [TagInstance(tag_text="m", state=STATE_MANUAL)]  # M
    items[1]._unmatched_autotags = [("noise", 0.4)]                    # A
    items[2]._caption = "captioned"                                    # C
    items[3]._tags = [TagInstance(tag_text="m", state=STATE_MANUAL)]   # M+A+C
    items[3]._unmatched_autotags = [("n", 0.4)]
    items[3]._caption = "all three"

    # Push the displayed list into the pane so the filter has something
    # to operate on.
    cm.select_subdirectories(["sub"])
    view.thumbnail_pane.set_items(cm.get_displayed_items())
    qapp.processEvents()

    yield ctrl, cm, view
    AppSettings._instance = None
    db_engine.reset_for_tests()


def _visible_names(view) -> list[str]:
    model = view.thumbnail_pane._model
    out = []
    for vrow in range(model.rowCount()):
        src = model.visible_to_source(vrow)
        out.append(model._items[src]["_image_path"].rsplit("/", 1)[-1])
    return out


def _subdir_text(view, name="sub") -> str:
    pane = view.subdirectory_pane
    for i in range(pane.dir_list.count()):
        if pane._name_of(pane.dir_list.item(i)) == name:
            return pane.dir_list.item(i).text()
    return ""


def test_all_checked_shows_every_image(controller, qapp):
    ctrl, _, view = controller
    ctrl.on_view_filter_changed(True, True, True)
    qapp.processEvents()
    assert sorted(_visible_names(view)) == [
        "img0.png", "img1.png", "img2.png", "img3.png",
    ]
    # No filter narrowing → subdir count stays plain.
    assert "/" not in _subdir_text(view)


def test_uncheck_captioned_hides_captioned_images(controller, qapp):
    ctrl, _, view = controller
    ctrl.on_view_filter_changed(True, True, False)
    qapp.processEvents()
    # img2 (C-only) and img3 (M+A+C) are hidden.
    assert sorted(_visible_names(view)) == ["img0.png", "img1.png"]
    # Subdir count switches to visible / total.
    text = _subdir_text(view)
    assert "(2 / 4)" in text


def test_uncheck_manual_and_captioned_leaves_only_pure_autotagged(
    controller, qapp,
):
    """AND across axes: uncheck M + C → hide images that are M, or C,
    or both. Only img1 (autotag-only) survives."""
    ctrl, _, view = controller
    ctrl.on_view_filter_changed(False, True, False)
    qapp.processEvents()
    assert _visible_names(view) == ["img1.png"]
    assert "(1 / 4)" in _subdir_text(view)


def test_uncheck_all_three_leaves_only_untouched_images(controller, qapp):
    """With every box unchecked, only images with NONE of the three
    attributes survive. The fixture has none, so the list is empty."""
    ctrl, _, view = controller
    ctrl.on_view_filter_changed(False, False, False)
    qapp.processEvents()
    assert _visible_names(view) == []
    assert "(0 / 4)" in _subdir_text(view)


def test_restoring_all_three_clears_visible_total_format(controller, qapp):
    ctrl, _, view = controller
    ctrl.on_view_filter_changed(False, True, True)
    qapp.processEvents()
    assert "/" in _subdir_text(view)
    ctrl.on_view_filter_changed(True, True, True)
    qapp.processEvents()
    assert "/" not in _subdir_text(view)


def test_selection_is_source_indexed_under_filter(controller, qapp):
    """`get_selected_indices` and `selection_changed` must return source
    indices into `_displayed_items` even when the filter hides rows —
    the controller relies on this for everything from caption display
    to delete-image flows."""
    ctrl, _, view = controller
    ctrl.on_view_filter_changed(True, True, False)
    qapp.processEvents()
    # Select the first VISIBLE row, which is source row 0 (img0 — M).
    model = view.thumbnail_pane._model
    sm = view.thumbnail_pane.list_view.selectionModel()
    sm.select(model.index(0, 0), sm.SelectionFlag.ClearAndSelect)
    qapp.processEvents()
    indices = view.thumbnail_pane.get_selected_indices()
    assert indices == [0]
