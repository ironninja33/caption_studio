"""Right-click "Delete all unmatched tags" on the thumbnail pane wipes
unmatched rows for every selected image (in memory + image_unmatched_autotag
DB rows). Indicators (thumbnail asterisk, subdir highlight) update.
"""
from pathlib import Path

import pytest
from PIL import Image

from src.db.schema import ImageUnmatchedAutotag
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
    settings.harmonize_autotags = True
    settings.save()

    data = tmp_path / "data"
    data.mkdir()
    # Three distinct-content images so they get separate image_record rows.
    for i in range(3):
        Image.new("RGB", (8, 8), (30 + i * 60, 80, 120)).save(data / f"img{i}.png")
        (data / f"img{i}.txt").write_text(
            f"seed{i}, A caption.", encoding="utf-8",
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


def _open_session():
    from src.db.engine import get_session_factory
    return get_session_factory()()


def _set_unmatched(ctrl, view, qapp, indices: list[int], by_image_raws: dict[int, list[tuple[str, float]]]):
    """Helper: drive _on_tag_result on each image so unmatched rows land in
    both the in-memory list and the image_unmatched_autotag table."""
    items = ctrl.collection.get_displayed_items()
    selected = [items[i] for i in indices]
    ctrl.on_selection_changed(indices)
    ctrl._tagger_pending_items = selected
    for j, idx in enumerate(indices):
        raws = by_image_raws.get(idx, [])
        ctrl._on_tag_result(j, raws)
        qapp.processEvents()


def _thumbnail_unmatched_flags(view) -> list[bool]:
    model = view.thumbnail_pane._model
    return [
        bool(model.data(model.index(i, 0), HasUnmatchedRole))
        for i in range(model.rowCount())
    ]


def test_bulk_delete_unmatched_clears_memory_and_db(controller, qapp):
    ctrl, view, cm, _ = controller
    items = cm.get_displayed_items()
    _set_unmatched(ctrl, view, qapp, [0, 1, 2], {
        0: [("a0", 0.9), ("b0", 0.8)],
        1: [("a1", 0.9)],
        2: [("a2", 0.9), ("b2", 0.7), ("c2", 0.5)],
    })

    # Sanity: all three items have unmatched in memory + DB.
    sess = _open_session()
    try:
        all_rows = sess.query(ImageUnmatchedAutotag).all()
        assert {(r.image_id is not None) for r in all_rows} == {True}
        assert len(all_rows) == 2 + 1 + 3
    finally:
        sess.close()
    assert _thumbnail_unmatched_flags(view) == [True, True, True]

    # Bulk-clear unmatched on all 3 via the new right-click action.
    ctrl.on_delete_unmatched_for_images([0, 1, 2])
    qapp.processEvents()

    # In-memory lists empty for every targeted item.
    for item in items:
        assert item.unmatched_autotags == []

    # DB rows wiped.
    sess = _open_session()
    try:
        assert sess.query(ImageUnmatchedAutotag).count() == 0
    finally:
        sess.close()

    # Indicators cleared on every row.
    assert _thumbnail_unmatched_flags(view) == [False, False, False]


def test_bulk_delete_unmatched_only_affects_selected(controller, qapp):
    ctrl, view, cm, _ = controller
    items = cm.get_displayed_items()
    _set_unmatched(ctrl, view, qapp, [0, 1, 2], {
        0: [("a", 0.9)],
        1: [("b", 0.9)],
        2: [("c", 0.9)],
    })

    # Clear only images 0 and 1; image 2 keeps its unmatched.
    ctrl.on_delete_unmatched_for_images([0, 1])
    qapp.processEvents()

    assert items[0].unmatched_autotags == []
    assert items[1].unmatched_autotags == []
    assert [r for r, _ in items[2].unmatched_autotags] == ["c"]

    sess = _open_session()
    try:
        rows = sess.query(ImageUnmatchedAutotag).all()
        # Only image 2's row survives.
        assert len(rows) == 1
        assert rows[0].raw_tag == "c"
        assert rows[0].image_id == items[2].record_id
    finally:
        sess.close()

    flags = _thumbnail_unmatched_flags(view)
    assert flags == [False, False, True]


def test_thumbnail_menu_hides_action_when_no_unmatched(controller, qapp):
    """The pane only exposes the action when at least one of the selected
    images carries unmatched tags."""
    ctrl, view, cm, _ = controller
    pane = view.thumbnail_pane
    # No tagger has run; no image has unmatched.
    assert pane._model.any_unmatched_among([0, 1, 2]) is False

    # Now give image 1 some unmatched rows.
    _set_unmatched(ctrl, view, qapp, [1], {1: [("x", 0.5)]})
    assert pane._model.any_unmatched_among([0]) is False  # image 0: still none
    assert pane._model.any_unmatched_among([1, 2]) is True


def test_bulk_delete_does_not_touch_txt(controller, qapp, tmp_path):
    """Unmatched are never on disk → deleting them must not change .txt."""
    ctrl, view, cm, _ = controller
    items = cm.get_displayed_items()
    before = items[0].caption_path.read_text(encoding="utf-8")
    _set_unmatched(ctrl, view, qapp, [0], {0: [("rare", 0.5)]})
    assert items[0].caption_path.read_text(encoding="utf-8") == before
    ctrl.on_delete_unmatched_for_images([0])
    qapp.processEvents()
    assert items[0].caption_path.read_text(encoding="utf-8") == before


def test_bulk_delete_refreshes_caption_pane_for_active_item(controller, qapp):
    """When the active item gets its unmatched cleared, the tag list in the
    caption pane drops the red rows."""
    from src.views.manual.caption_pane import ROLE_IS_UNMATCHED

    ctrl, view, cm, _ = controller
    _set_unmatched(ctrl, view, qapp, [0], {0: [("flagged", 0.7)]})
    ctrl.on_selection_changed([0])
    qapp.processEvents()
    # Sanity: tag list contains one unmatched row.
    lst = view.caption_pane.tag_list
    assert any(lst.item(i).data(ROLE_IS_UNMATCHED) for i in range(lst.count()))

    ctrl.on_delete_unmatched_for_images([0])
    qapp.processEvents()
    assert not any(
        lst.item(i).data(ROLE_IS_UNMATCHED) for i in range(lst.count())
    )
