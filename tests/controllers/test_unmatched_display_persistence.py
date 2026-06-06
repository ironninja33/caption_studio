"""Unmatched-tag display must survive navigation.

Bug scenario (single-image): select one image → run tagger → unmatched tags
appear in red on the active item → click another image → click back to the
first → unmatched tags MUST still be visible. (Previously the navigation
went through `set_tags(item.tags)` which dropped the unmatched list from
the display even though they were still on the CaptionItem in memory and
in the `image_unmatched_autotag` DB table.)

Multi-image variant: ctrl-A → run tagger → each completed image gets
unmatched persisted. Clicking through every image must reveal its
unmatched tags.
"""
from pathlib import Path

import pytest
from PIL import Image
from PyQt6.QtCore import Qt

from src.models.caption_item import CaptionItem
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.settings import AppSettings
from src.models.tag_vocabulary import TagVocabulary
from src.views.manual.manual_view import ManualCaptionerView
from src.views.manual.caption_pane import ROLE_STATE, ROLE_RAW_TAG

# Back-compat aliases for tests written against the old role constants.
ROLE_IS_UNMATCHED = ROLE_STATE  # tests that checked .data(ROLE_IS_UNMATCHED) for truthiness still work because state='unmatched' is truthy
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
    settings.harmonize_autotags = True  # the buggy default
    settings.save()

    data = tmp_path / "data"
    data.mkdir()
    for i in range(3):
        Image.new("RGB", (8, 8), (40 + i * 60, 80, 120)).save(data / f"img{i}.png")
        # NB: no .txt file — fresh images, empty user_tag table.

    dm = DirectoryModel()
    cm = ImageCollectionModel()
    tv = TagVocabulary()
    view = ManualCaptionerView()
    ctrl = ManualCaptionerController(view, cm, tv, dm, settings)

    dm.load_root(str(data))
    ctrl.on_directory_loaded()

    yield ctrl, view, cm

    AppSettings._instance = None
    db_engine.reset_for_tests()


def _unmatched_rows(view) -> set[str]:
    """Pull the set of unmatched raw_tag values currently displayed in the
    caption pane's tag list."""
    out: set[str] = set()
    lst = view.caption_pane.tag_list
    for i in range(lst.count()):
        item = lst.item(i)
        # ROLE_IS_UNMATCHED is now an alias for ROLE_STATE — filter to
        # only rows whose state is literally 'unmatched'.
        if item.data(ROLE_IS_UNMATCHED) == "unmatched":
            out.add(item.data(ROLE_RAW_TAG) or "")
    return out


# ---- Single-image scenario ----------------------------------------------

def test_single_image_unmatched_survives_navigation(controller, qapp):
    ctrl, view, cm = controller
    items = cm.get_all_items_flat()
    assert len(items) == 3

    # Select just img0 (single-image tagging).
    ctrl.on_selection_changed([0])
    qapp.processEvents()
    assert ctrl._primary_index == 0

    # Drive a tagger result for it. No mappings exist → all go to unmatched.
    ctrl._tagger_pending_items = [items[0]]
    ctrl._on_tag_result(0, [("alien_thing", 0.9), ("blue_ball", 0.8)])
    qapp.processEvents()

    # After tagger run, unmatched are visible.
    assert _unmatched_rows(view) == {"alien_thing", "blue_ball"}

    # Click another image. Its tag list should NOT have these unmatched.
    ctrl.on_selection_changed([1])
    qapp.processEvents()
    assert _unmatched_rows(view) == set()

    # Click back. Unmatched must reappear — this is what was broken.
    ctrl.on_selection_changed([0])
    qapp.processEvents()
    assert _unmatched_rows(view) == {"alien_thing", "blue_ball"}


def test_single_image_unmatched_persisted_to_db(controller, qapp):
    """Phase 5 — unmatched persists in image_tag.state='unmatched'."""
    from src.db.engine import get_session_factory
    from src.db.schema import ImageTag

    ctrl, view, cm = controller
    item = cm.get_all_items_flat()[0]
    ctrl.on_selection_changed([0])
    qapp.processEvents()
    ctrl._tagger_pending_items = [item]
    ctrl._on_tag_result(0, [("foo", 0.9), ("bar", 0.8)])
    qapp.processEvents()

    session = get_session_factory()()
    try:
        raws = {
            (r.raw_tag or r.tag_text)
            for r in session.query(ImageTag).filter_by(
                image_id=item.record_id, state="unmatched",
            ).all()
        }
        assert raws == {"foo", "bar"}
    finally:
        session.close()


# ---- Multi-image scenario -----------------------------------------------

def test_multi_image_unmatched_each_image_visible_on_click(controller, qapp):
    """Ctrl-A all 3 images, run tagger with distinct outputs per image,
    then click through them — each image must show its OWN unmatched set."""
    ctrl, view, cm = controller
    items = cm.get_all_items_flat()
    assert len(items) == 3

    ctrl.on_selection_changed([0, 1, 2])  # ctrl-A equivalent
    qapp.processEvents()
    ctrl._tagger_pending_items = list(items)

    # Per-image distinct unmatched outputs.
    ctrl._on_tag_result(0, [("img0_only", 0.9)])
    qapp.processEvents()
    ctrl._on_tag_result(1, [("img1_only", 0.9)])
    qapp.processEvents()
    ctrl._on_tag_result(2, [("img2_only", 0.9)])
    qapp.processEvents()

    # Click each image in turn — each must show its specific unmatched.
    ctrl.on_selection_changed([0])
    qapp.processEvents()
    assert _unmatched_rows(view) == {"img0_only"}

    ctrl.on_selection_changed([1])
    qapp.processEvents()
    assert _unmatched_rows(view) == {"img1_only"}

    ctrl.on_selection_changed([2])
    qapp.processEvents()
    assert _unmatched_rows(view) == {"img2_only"}

    # And back to image 0 — still there.
    ctrl.on_selection_changed([0])
    qapp.processEvents()
    assert _unmatched_rows(view) == {"img0_only"}


def test_remove_tag_does_not_clobber_unmatched_display(controller, qapp):
    """Removing a canonical tag must keep unmatched rows visible."""
    ctrl, view, cm = controller
    item = cm.get_all_items_flat()[0]
    ctrl.on_selection_changed([0])
    qapp.processEvents()
    # Add one canonical tag manually + drive an unmatched-only tagger result.
    item.add_tag("canonical_tag")
    ctrl._tagger_pending_items = [item]
    ctrl._on_tag_result(0, [("unmatched_raw", 0.9)])
    qapp.processEvents()

    assert "canonical_tag" in item.tags
    assert _unmatched_rows(view) == {"unmatched_raw"}

    # Remove the canonical tag via the public on_tag_removed slot (row 0).
    ctrl.on_tag_removed(0)
    qapp.processEvents()

    # Unmatched still visible after the rerender.
    assert _unmatched_rows(view) == {"unmatched_raw"}


def test_hide_unmatched_toggle_hides_them_in_display(controller, qapp):
    """The 'Hide unmatched' setting should remove them from the rendered list."""
    ctrl, view, cm = controller
    item = cm.get_all_items_flat()[0]
    ctrl.on_selection_changed([0])
    qapp.processEvents()
    ctrl._tagger_pending_items = [item]
    ctrl._on_tag_result(0, [("hide_me", 0.9)])
    qapp.processEvents()
    assert _unmatched_rows(view) == {"hide_me"}

    # Toggle hide on, refresh — unmatched gone from display but still on item.
    ctrl.settings.hide_unmatched_autotags = True
    ctrl._render_active_item()
    qapp.processEvents()
    assert _unmatched_rows(view) == set()
    assert {r for r, _ in item.unmatched_autotags} == {"hide_me"}
