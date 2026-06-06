"""When the user hits the delete keybind (D / Delete) on a tag, the
keyboard cursor lands on the tag that was below the deleted one — so
the keyboard nav stays usable without reaching for the mouse. Drives
the real controller + caption pane so the regression is held at the
user-facing path (not just `_select_after_delete` in isolation)."""
from pathlib import Path

import pytest
from PIL import Image
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QKeyEvent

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
    Image.new("RGB", (8, 8)).save(sub / "img.png")
    # Three manual tags so we can pick a middle one and verify the
    # cursor lands on the one originally below it.
    (sub / "img.txt").write_text("alpha, bravo, charlie", encoding="utf-8")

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
    ctrl._render_active_item()
    qapp.processEvents()
    yield ctrl, cm, view
    AppSettings._instance = None
    db_engine.reset_for_tests()


def _press_d_on_tag_list(view, qapp):
    """Fire the D keypress through the same event-filter pipeline the
    real user hits — this exercises the controller round trip and the
    post-emit `_select_after_delete` call together."""
    pane = view.caption_pane
    ev = QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_D,
        Qt.KeyboardModifier.NoModifier, "d",
    )
    pane.eventFilter(pane.tag_list, ev)
    qapp.processEvents()


def _tag_at(view, row: int) -> str | None:
    item = view.caption_pane.tag_list.item(row)
    if item is None:
        return None
    from src.views.manual.caption_pane import ROLE_TAG_TEXT
    return item.data(ROLE_TAG_TEXT) or item.text()


def test_delete_keybind_on_middle_tag_lands_on_next_row(controller, qapp):
    ctrl, cm, view = controller
    pane = view.caption_pane
    # tag_list rows: 0=alpha, 1=bravo, 2=charlie. Select the middle.
    pane.tag_list.setCurrentRow(1)
    pane.tag_list.item(1).setSelected(True)
    assert _tag_at(view, 1) == "bravo"

    _press_d_on_tag_list(view, qapp)

    # 'bravo' is gone; the row that was below it ('charlie') has slid
    # up to index 1, and the cursor should now be on it.
    assert pane.tag_list.count() == 2
    assert _tag_at(view, pane.tag_list.currentRow()) == "charlie"


def test_delete_keybind_on_last_tag_lands_on_previous_row(controller, qapp):
    ctrl, cm, view = controller
    pane = view.caption_pane
    last_row = pane.tag_list.count() - 1
    pane.tag_list.setCurrentRow(last_row)
    pane.tag_list.item(last_row).setSelected(True)
    deleted_name = _tag_at(view, last_row)
    expected_neighbour = _tag_at(view, last_row - 1)

    _press_d_on_tag_list(view, qapp)

    # Last row deleted → the cursor walks back to the row that was
    # immediately above it (the new last row).
    current = _tag_at(view, pane.tag_list.currentRow())
    assert current == expected_neighbour
    assert current != deleted_name


def test_delete_keybind_when_only_unmatched_remain_leaves_no_selection(
    qapp, tmp_path, monkeypatch,
):
    """Edge: a single writeable tag is deleted while an unmatched row
    is still present. The cursor must NOT land on the unmatched row;
    instead the selection is cleared so D/A/W don't act on an
    unmatched candidate the user didn't ask about."""
    # Build a minimal CaptionPane with one writeable + one unmatched
    # row and call _select_after_delete directly — this is the
    # cleanest way to verify the unmatched-skip rule at the cursor
    # path. (The same rule is already exercised by
    # `tests/views/test_post_delete_cursor.py` but reasserting here
    # ties it to the keybind regression suite.)
    from src.views.manual.caption_pane import CaptionPane
    pane = CaptionPane()
    pane.set_tags(["soleil"], unmatched=[("noise_raw", 0.3)])
    pane.set_tags([], unmatched=[("noise_raw", 0.3)])
    pane._select_after_delete(0)
    qapp.processEvents()
    assert pane.tag_list.currentRow() == -1
