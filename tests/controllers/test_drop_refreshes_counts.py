"""Regression test for the drag-and-drop move flow's count refresh.

After `on_thumbnails_dropped_on_subdir` runs:
    1. The thumbnail pane no longer contains the moved items (when the
       target subdir is not also selected).
    2. The subdir pane's per-subdir counts reflect the new bucket sizes.
    3. The status bar's totals (Total, Displayed) reflect the move.
"""
from pathlib import Path

import pytest
from PIL import Image
from PyQt6.QtWidgets import QMessageBox

from src.models.settings import AppSettings
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.tag_vocabulary import TagVocabulary
from src.views.manual.manual_view import ManualCaptionerView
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
        for img_i in range(3 if sub_name == "sub_a" else 1):
            color = (50 + sub_i * 80, 100, 150 + img_i * 30)
            Image.new("RGB", (8, 8), color).save(sub / f"{sub_name}_{img_i}.png")
            (sub / f"{sub_name}_{img_i}.txt").write_text(
                f"seed_{sub_name}_{img_i}, A caption.", encoding="utf-8",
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


def _subdir_count_in_pane(view, name: str) -> int | None:
    """Read the count parenthesized in the displayed text. After the
    state-indicators change the row reads `"name  (N)  [MAC]"` (or
    `"name  (visible / total)  [MAC]"` under an active filter); the
    count parens are no longer at the very end, so parse the first
    `(...)` group instead."""
    import re
    pane = view.subdirectory_pane
    for i in range(pane.dir_list.count()):
        item = pane.dir_list.item(i)
        if pane._name_of(item) == name:
            m = re.search(r"\((\d+)(?:\s*/\s*\d+)?\)", item.text())
            if m:
                return int(m.group(1))
    return None


def test_drop_refreshes_thumbnail_list_and_counts(controller, qapp, monkeypatch):
    ctrl, view, cm, _ = controller
    # Start in sub_a (3 images displayed). sub_b has 1 image.
    ctrl.on_subdirectory_selected("sub_a")
    qapp.processEvents()
    view.subdirectory_pane.select(["sub_a"], quiet=True)
    qapp.processEvents()

    assert len(cm.get_displayed_items()) == 3
    assert _subdir_count_in_pane(view, "sub_a") == 3
    assert _subdir_count_in_pane(view, "sub_b") == 1

    # Auto-confirm the QMessageBox.
    monkeypatch.setattr(
        QMessageBox, "question",
        lambda *a, **k: QMessageBox.StandardButton.Yes,
    )

    # Move the first two thumbnails from sub_a → sub_b.
    ctrl.on_thumbnails_dropped_on_subdir("sub_b", [0, 1])
    qapp.processEvents()

    # Thumbnails: sub_a (the currently-visible subdir) now has 1 displayed
    # item (the one that wasn't moved). sub_b is not selected, so the
    # moved items don't appear in the thumbnail pane.
    assert len(cm.get_displayed_items()) == 1
    thumbnail_model_rowcount = view.thumbnail_pane._model.rowCount()
    assert thumbnail_model_rowcount == 1

    # Per-subdir counts reflect the move: sub_a 1, sub_b 3.
    assert _subdir_count_in_pane(view, "sub_a") == 1
    assert _subdir_count_in_pane(view, "sub_b") == 3

    # Status bar: 4 total (unchanged), 1 displayed.
    assert cm.get_total_image_count() == 4


def test_drop_when_target_is_also_selected_keeps_moved_items_displayed(
    controller, qapp, monkeypatch,
):
    """If both source and target subdirs are selected, moving an item
    from one to the other shouldn't make it disappear from view — both
    buckets are visible, so it's still displayed."""
    ctrl, view, cm, _ = controller
    view.subdirectory_pane.select(["sub_a", "sub_b"])
    qapp.processEvents()

    assert len(cm.get_displayed_items()) == 4

    monkeypatch.setattr(
        QMessageBox, "question",
        lambda *a, **k: QMessageBox.StandardButton.Yes,
    )

    # Find the source-subdir item to move (one of the sub_a items).
    sub_a_indices = [
        i for i, it in enumerate(cm.get_displayed_items())
        if it.subdirectory == "sub_a"
    ]
    ctrl.on_thumbnails_dropped_on_subdir("sub_b", sub_a_indices[:1])
    qapp.processEvents()

    # Still 4 displayed: the item just moved buckets.
    assert len(cm.get_displayed_items()) == 4
    assert _subdir_count_in_pane(view, "sub_a") == 2
    assert _subdir_count_in_pane(view, "sub_b") == 2
