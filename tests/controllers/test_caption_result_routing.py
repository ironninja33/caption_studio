"""Regression: when a caption worker finishes after the user has
clicked a different image, the result must still land on the image
that was *captioned*, not on whatever's currently selected. The
controller binds an items snapshot to the worker's result/error
signals at job start; without that, `_on_caption_result` would
re-derive the items from `_get_selected_items()` and route the
caption to the wrong image."""
from pathlib import Path

import pytest
from PIL import Image

from src.controllers.manual_controller import ManualCaptionerController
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
    for i in range(3):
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
    yield ctrl, cm
    AppSettings._instance = None
    db_engine.reset_for_tests()


def test_caption_result_lands_on_captioned_item_after_selection_change(
    controller, qapp,
):
    """The user selects image 0, kicks off a caption, then clicks image 2
    while it's in flight. The result must hit image 0."""
    ctrl, cm = controller
    item0 = cm.get_item(0)
    item2 = cm.get_item(2)
    assert item0.caption == ""
    assert item2.caption == ""

    # Simulate the job-start sequence: select image 0, bind the items
    # snapshot the same way `on_gemini_run` / `on_hf_run` do.
    ctrl._primary_index = 0
    ctrl._selected_indices = [0]
    job_items = list(ctrl._get_selected_items())
    assert job_items == [item0]

    # User clicks image 2 while the job is in flight.
    ctrl._primary_index = 2
    ctrl._selected_indices = [2]
    qapp.processEvents()

    # The worker finishes and the result slot fires for index 0 in the
    # job snapshot. The fix passes `job_items` through so the lookup
    # doesn't go via `_get_selected_items()`.
    ctrl._on_caption_result(job_items, 0, "a caption for image 0")
    qapp.processEvents()

    assert item0.caption == "a caption for image 0", (
        f"image 0 caption was '{item0.caption}' — the result was "
        "routed to the wrong image"
    )
    assert item2.caption == "", (
        f"image 2 caption was '{item2.caption}' — the result leaked to "
        "the currently-selected image"
    )


def test_caption_error_names_the_captioned_image_not_the_selected_one(
    controller, qapp, monkeypatch,
):
    """Same hazard for the error path: the failure message must name
    the image the worker was processing, not whatever the user
    happens to be looking at when the error comes back."""
    ctrl, cm = controller
    item0 = cm.get_item(0)
    job_items = [item0]

    # User has clicked to image 2 by the time the error fires.
    ctrl._primary_index = 2
    ctrl._selected_indices = [2]

    seen_messages: list[str] = []
    monkeypatch.setattr(
        ctrl.view.model_pane, "set_caption_error",
        lambda provider, msg: seen_messages.append(msg),
    )

    ctrl._on_caption_error("gemini", job_items, 0, "boom")
    qapp.processEvents()

    assert len(seen_messages) == 1
    msg = seen_messages[0]
    assert item0.image_path.name in msg, (
        f"error message was {msg!r} — expected it to name image 0 "
        f"({item0.image_path.name})"
    )
    assert "img2" not in msg, (
        f"error message was {msg!r} — leaked the currently-selected "
        "image name into a failure that was about image 0"
    )
