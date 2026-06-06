"""UnmatchedDashboardController action flows: promote, map-suggested,
ignore, delete-all — each updates DB + in-memory + dashboard rows.
"""
import pytest
from PIL import Image

from src.models.settings import AppSettings
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.tag_vocabulary import TagVocabulary
from src.views.manual.manual_view import ManualCaptionerView
from src.controllers.manual_controller import ManualCaptionerController
from src.views.dialogs.unmatched_dashboard import UnmatchedDashboardDialog
from src.controllers.unmatched_dashboard_controller import (
    UnmatchedDashboardController,
)


@pytest.fixture
def manual_with_unmatched(qapp, tmp_path, monkeypatch):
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
        Image.new("RGB", (8, 8), (50 + i * 40, 100, 150)).save(sub / f"img{i}.png")
        (sub / f"img{i}.txt").write_text("seed, A caption.", encoding="utf-8")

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

    # Plant 'long_hair' as unmatched on every item; 'score_9_up' on one
    # (Phase 5 — state='unmatched' is the canonical home).
    items = cm.get_all_items_flat()
    from src.db.engine import get_session_factory
    from src.repositories import image_tag_repo
    from src.repositories.image_tag_repo import STATE_UNMATCHED
    s = get_session_factory()()
    for it in items:
        it.set_unmatched_autotags([("long_hair", 0.9)])
        if it.record_id is not None:
            image_tag_repo.set_state(
                s, it.record_id, "long_hair", STATE_UNMATCHED,
                origin="autotag", raw_tag="long_hair", confidence=0.9,
            )
    items[0].set_unmatched_autotags(
        list(items[0].unmatched_autotags) + [("score_9_up", 0.99)]
    )
    if items[0].record_id is not None:
        image_tag_repo.set_state(
            s, items[0].record_id, "score_9_up", STATE_UNMATCHED,
            origin="autotag", raw_tag="score_9_up", confidence=0.99,
        )
    s.commit()
    s.close()

    yield ctrl, cm
    AppSettings._instance = None
    db_engine.reset_for_tests()


def _open_dashboard(ctrl):
    dlg = UnmatchedDashboardDialog()
    ctrl_d = UnmatchedDashboardController(
        dlg, ctrl, open_session=ctrl._open_db_session,
    )
    return dlg, ctrl_d


def test_initial_refresh_shows_two_raws(manual_with_unmatched, qapp):
    ctrl, _ = manual_with_unmatched
    dlg, _ = _open_dashboard(ctrl)
    qapp.processEvents()
    assert dlg.table.rowCount() == 2


def test_add_to_whitelist_drops_row(manual_with_unmatched, qapp, monkeypatch):
    """§7.12: primary "Add to whitelist" promotes the raw and refreshes
    the dashboard so the row disappears."""
    from PyQt6.QtWidgets import QMessageBox
    monkeypatch.setattr(
        QMessageBox, "question",
        lambda *a, **k: QMessageBox.StandardButton.Yes,
    )
    ctrl, cm = manual_with_unmatched
    dlg, dctrl = _open_dashboard(ctrl)
    qapp.processEvents()

    dctrl.on_add_to_whitelist("long_hair")
    qapp.processEvents()

    raws = {dlg.table.item(r, 0).text() for r in range(dlg.table.rowCount())}
    assert "long_hair" not in raws

    from src.db.engine import get_session_factory
    from src.repositories import user_tag_repo
    s = get_session_factory()()
    try:
        # 'long_hair' (the raw name as-is) is now on the whitelist.
        assert user_tag_repo.get_by_name(s, "long_hair") is not None
    finally:
        s.close()


def test_blacklist_drops_row_and_blocks_future_runs(manual_with_unmatched, qapp, monkeypatch):
    """§7.12: blacklist menu replaces the old 'Ignore raw tag forever'."""
    from PyQt6.QtWidgets import QMessageBox
    monkeypatch.setattr(
        QMessageBox, "question",
        lambda *a, **k: QMessageBox.StandardButton.Yes,
    )
    ctrl, cm = manual_with_unmatched
    dlg, dctrl = _open_dashboard(ctrl)
    qapp.processEvents()

    dctrl.on_blacklist("score_9_up")
    qapp.processEvents()

    raws = {dlg.table.item(r, 0).text() for r in range(dlg.table.rowCount())}
    assert "score_9_up" not in raws

    from src.db.engine import get_session_factory
    from src.repositories import autotag_ignore_repo
    s = get_session_factory()()
    try:
        assert autotag_ignore_repo.is_ignored(s, "score_9_up")
    finally:
        s.close()


def test_delete_all_drops_row_no_ignore(manual_with_unmatched, qapp):
    ctrl, cm = manual_with_unmatched
    dlg, dctrl = _open_dashboard(ctrl)
    qapp.processEvents()

    dctrl.on_delete_all("long_hair")
    qapp.processEvents()

    raws = {dlg.table.item(r, 0).text() for r in range(dlg.table.rowCount())}
    assert "long_hair" not in raws

    # NOT in autotag_ignore — a future tagger run can re-introduce it.
    from src.db.engine import get_session_factory
    from src.repositories import autotag_ignore_repo
    s = get_session_factory()()
    try:
        assert not autotag_ignore_repo.is_ignored(s, "long_hair")
    finally:
        s.close()
