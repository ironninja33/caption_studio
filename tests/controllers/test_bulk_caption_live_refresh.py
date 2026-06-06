"""When the bulk captioner finishes writing captions to disk, the
manual side must pick them up live — without requiring an app
restart. Covers `CaptionItem.reload_caption_from_disk` (the per-item
primitive) and `ManualCaptionerController.reload_captions_from_disk`
(the slot wired to `bulk_controller.caption_reconcile_done`)."""
from pathlib import Path

import pytest
from PIL import Image

from src.controllers.manual_controller import ManualCaptionerController
from src.models.caption_item import (
    CaptionItem, STATE_INDIV_ACCEPTED, STATE_WHITELIST, TagInstance,
)
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.settings import AppSettings
from src.models.tag_vocabulary import TagVocabulary
from src.utils.state_chip import ABSENT
from src.views.manual.manual_view import ManualCaptionerView


# ---------------------------------------------------------------------------
# CaptionItem level: reload_caption_from_disk
# ---------------------------------------------------------------------------

def test_reload_caption_from_disk_picks_up_external_write(tmp_path):
    """Simulate the bulk captioner's on-disk write and confirm a
    subsequent reload updates the in-memory caption."""
    img = tmp_path / "img.jpg"
    Image.new("RGB", (8, 8)).save(img, format="JPEG")
    txt = tmp_path / "img.txt"
    txt.write_text("alpha, bravo", encoding="utf-8")

    ci = CaptionItem(img, "sub")
    assert ci.caption == ""

    # External writer (bulk captioner) appends a caption to the .txt.
    txt.write_text("alpha, bravo, A photo of two dogs.", encoding="utf-8")

    changed = ci.reload_caption_from_disk()
    assert changed is True
    assert ci.caption == "A photo of two dogs."


def test_reload_caption_from_disk_returns_false_when_unchanged(tmp_path):
    img = tmp_path / "img.jpg"
    Image.new("RGB", (8, 8)).save(img, format="JPEG")
    (tmp_path / "img.txt").write_text(
        "tag1, A caption.", encoding="utf-8",
    )
    ci = CaptionItem(img, "sub")
    assert ci.caption == "A caption."
    # No-op reload.
    assert ci.reload_caption_from_disk() is False
    assert ci.caption == "A caption."


def test_reload_caption_does_not_clobber_db_backed_tag_state(tmp_path):
    """Regression guard: a naive `_load()` re-run would reset every
    tag row back to `state='manual'`, wiping the whitelist / accepted
    state that `sync_from_db` populated. `reload_caption_from_disk`
    must leave `_tags` alone."""
    img = tmp_path / "img.jpg"
    Image.new("RGB", (8, 8)).save(img, format="JPEG")
    (tmp_path / "img.txt").write_text("asian, freckles", encoding="utf-8")
    ci = CaptionItem(img, "sub")
    # Pretend sync_from_db ran and gave these proper states.
    ci._tags = [
        TagInstance(tag_text="asian", state=STATE_WHITELIST),
        TagInstance(tag_text="freckles", state=STATE_INDIV_ACCEPTED),
    ]

    # Bulk captioner appends a caption.
    (tmp_path / "img.txt").write_text(
        "asian, freckles, A descriptive caption.", encoding="utf-8",
    )
    ci.reload_caption_from_disk()

    # Tag states preserved.
    states = [t.state for t in ci._tags]
    assert states == [STATE_WHITELIST, STATE_INDIV_ACCEPTED]
    # Caption picked up.
    assert ci.caption == "A descriptive caption."


def test_reload_caption_missing_file_is_safe(tmp_path):
    img = tmp_path / "img.jpg"
    Image.new("RGB", (8, 8)).save(img, format="JPEG")
    ci = CaptionItem(img, "sub")
    # No .txt on disk → no change, no exception.
    assert ci.reload_caption_from_disk() is False


# ---------------------------------------------------------------------------
# Controller level: reload_captions_from_disk
# ---------------------------------------------------------------------------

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
        (sub / f"img{i}.txt").write_text("seedtag", encoding="utf-8")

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
    yield ctrl, cm, view, sub
    AppSettings._instance = None
    db_engine.reset_for_tests()


def _subdir_row_text(view, name="sub") -> str:
    pane = view.subdirectory_pane
    for i in range(pane.dir_list.count()):
        if pane._name_of(pane.dir_list.item(i)) == name:
            return pane.dir_list.item(i).text()
    return ""


def test_reload_captions_from_disk_picks_up_external_writes(controller, qapp):
    """End-to-end: simulate a bulk captioner finishing by writing
    captions to disk for both images, then fire the controller slot
    that `caption_reconcile_done` is wired to. The in-memory
    CaptionItems and the caption pane must reflect the new content
    without any restart."""
    ctrl, cm, view, sub = controller
    item0, item1 = cm.get_all_items_flat()
    assert item0.caption == "" and item1.caption == ""

    # Pretend the bulk worker just finished and wrote both .txt files.
    (sub / "img0.txt").write_text(
        "seedtag, A red apple.", encoding="utf-8",
    )
    (sub / "img1.txt").write_text(
        "seedtag, A green pear.", encoding="utf-8",
    )

    ctrl.reload_captions_from_disk()
    qapp.processEvents()

    assert item0.caption == "A red apple."
    assert item1.caption == "A green pear."


def test_reload_captions_refreshes_subdir_chip_C_slot(controller, qapp):
    """The aggregate chip's C slot must flip from dash → uppercase
    when every image in the subdir is now captioned, because the
    `is_captioned` derivation reads from the in-memory `_caption`
    and that's exactly what the reload just updated."""
    ctrl, cm, view, sub = controller
    # Pre-condition: chip's C slot is dash (no captions yet).
    row = _subdir_row_text(view)
    assert row.rstrip().endswith(f"{ABSENT}]")

    (sub / "img0.txt").write_text("seedtag, A.", encoding="utf-8")
    (sub / "img1.txt").write_text("seedtag, B.", encoding="utf-8")

    ctrl.reload_captions_from_disk()
    qapp.processEvents()

    row = _subdir_row_text(view)
    # All images now captioned → uppercase C.
    assert row.rstrip().endswith("C]"), (
        f"expected subdir chip C slot to flip to uppercase, got: {row}"
    )


def test_reload_captions_is_no_op_when_disk_matches_memory(controller, qapp):
    """If nothing has changed on disk, the reload is harmless — no
    spurious thumbnail / chip refreshes and no extra UI churn."""
    ctrl, cm, view, sub = controller
    # The fixture's seed .txt files have no caption; in-memory
    # captions are empty too. A reload should be a no-op.
    item0 = cm.get_all_items_flat()[0]
    before_caption = item0.caption
    ctrl.reload_captions_from_disk()
    qapp.processEvents()
    assert item0.caption == before_caption


def test_reload_captions_refreshes_caption_pane_for_active_item(
    controller, qapp,
):
    ctrl, cm, view, sub = controller
    item0 = cm.get_all_items_flat()[0]
    # Active item.
    assert ctrl._primary_index == 0
    # Caption pane shows empty.
    assert view.caption_pane.caption_edit.toPlainText() == ""

    (sub / "img0.txt").write_text(
        "seedtag, This is the bulk caption.", encoding="utf-8",
    )
    ctrl.reload_captions_from_disk()
    qapp.processEvents()

    assert view.caption_pane.caption_edit.toPlainText() == \
        "This is the bulk caption."
