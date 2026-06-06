"""Delete-key fast path (`ACTION_DELETE_KEY` → `_action_delete_key`).

Spec:
- `manual`               → row removed (no prompt, even if name is on whitelist)
- `whitelist`            → row transitions to `individually_blocked` on this image
- `individually_accepted`→ row transitions to `unmatched`
- `individually_blocked` → row removed
- `unmatched`            → row removed + `image_unmatched_dismissed` row written

The right-click `_action_delete` dialog path is untouched by these tests.
"""
from pathlib import Path

import pytest
from PIL import Image
from PyQt6.QtWidgets import QMessageBox

from src.controllers.manual_controller import ManualCaptionerController
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.settings import AppSettings
from src.models.tag_vocabulary import TagVocabulary
from src.repositories import (
    image_tag_repo, image_unmatched_dismissed_repo, user_tag_repo,
)
from src.repositories.image_tag_repo import (
    STATE_INDIV_ACCEPTED, STATE_INDIV_BLOCKED, STATE_MANUAL, STATE_UNMATCHED,
    STATE_WHITELIST,
)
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

    # Make item 0 the active item for on_tag_action dispatch.
    ctrl._primary_index = 0

    yield ctrl, cm, view
    AppSettings._instance = None
    db_engine.reset_for_tests()


def _seed_row(session, image_id, tag_text, state, *, user_tag_id=None,
              raw_tag=None):
    """Write a single tag row in `state`. Uses image_tag_repo.set_state so
    rank/origin defaults stay consistent with the production code path."""
    origin = "user" if state == STATE_MANUAL else "autotag"
    image_tag_repo.set_state(
        session, image_id, tag_text, state,
        origin=origin, raw_tag=raw_tag or tag_text,
        user_tag_id=user_tag_id,
    )


def _no_dialog(monkeypatch):
    """Hard-fail if the controller would show any QMessageBox / QDialog."""
    def _boom(*a, **kw):
        raise AssertionError("delete-key path must not show a dialog")
    monkeypatch.setattr(QMessageBox, "question", _boom)
    monkeypatch.setattr(QMessageBox, "exec", _boom)
    from PyQt6.QtWidgets import QDialog
    monkeypatch.setattr(QDialog, "exec", _boom)


def test_manual_tag_hard_deleted(controller, qapp, monkeypatch):
    """A manually entered tag is deleted with no prompt, even when the same
    name is on the whitelist (which would otherwise trigger the 2-button
    dialog from `_delete_manual`)."""
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    s = get_session_factory()()
    item = cm.get_item(0)
    ut = user_tag_repo.upsert(s, "redhead")
    # Seed a whitelist row on a *different* image so _delete_manual's
    # conditional would fire if this path ever fell through to it.
    other = cm.get_item(1)
    _seed_row(s, other.record_id, "redhead", STATE_WHITELIST,
              user_tag_id=ut.id)
    _seed_row(s, item.record_id, "redhead", STATE_MANUAL,
              user_tag_id=ut.id)
    s.commit()
    s.close()

    _no_dialog(monkeypatch)
    ctrl.on_tag_action("redhead", "delete_key")
    qapp.processEvents()

    s = get_session_factory()()
    assert image_tag_repo.get_row_by_name(s, item.record_id, "redhead") is None
    # Other image's whitelist row is untouched.
    other_row = image_tag_repo.get_row_by_name(s, other.record_id, "redhead")
    assert other_row is not None and other_row.state == STATE_WHITELIST
    s.close()


def test_whitelist_demotes_to_individually_blocked(controller, qapp,
                                                   monkeypatch):
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    s = get_session_factory()()
    item = cm.get_item(0)
    other = cm.get_item(1)
    ut = user_tag_repo.upsert(s, "asian")
    _seed_row(s, item.record_id, "asian", STATE_WHITELIST, user_tag_id=ut.id)
    _seed_row(s, other.record_id, "asian", STATE_WHITELIST, user_tag_id=ut.id)
    s.commit()
    s.close()

    _no_dialog(monkeypatch)
    ctrl.on_tag_action("asian", "delete_key")
    qapp.processEvents()

    s = get_session_factory()()
    here = image_tag_repo.get_row_by_name(s, item.record_id, "asian")
    there = image_tag_repo.get_row_by_name(s, other.record_id, "asian")
    assert here is not None and here.state == STATE_INDIV_BLOCKED
    # Per-image only: other image stays on the whitelist.
    assert there is not None and there.state == STATE_WHITELIST
    s.close()


def test_individually_accepted_demotes_to_unmatched(controller, qapp,
                                                    monkeypatch):
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    s = get_session_factory()()
    item = cm.get_item(0)
    ut = user_tag_repo.upsert(s, "freckles")
    _seed_row(s, item.record_id, "freckles", STATE_INDIV_ACCEPTED,
              user_tag_id=ut.id)
    s.commit()
    s.close()

    _no_dialog(monkeypatch)
    ctrl.on_tag_action("freckles", "delete_key")
    qapp.processEvents()

    s = get_session_factory()()
    row = image_tag_repo.get_row_by_name(s, item.record_id, "freckles")
    assert row is not None and row.state == STATE_UNMATCHED
    s.close()


def test_individually_blocked_hard_deleted(controller, qapp, monkeypatch):
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    s = get_session_factory()()
    item = cm.get_item(0)
    _seed_row(s, item.record_id, "bad_tag", STATE_INDIV_BLOCKED)
    s.commit()
    s.close()

    _no_dialog(monkeypatch)
    ctrl.on_tag_action("bad_tag", "delete_key")
    qapp.processEvents()

    s = get_session_factory()()
    assert image_tag_repo.get_row_by_name(s, item.record_id, "bad_tag") is None
    s.close()


def test_unmatched_hard_deleted_and_dismissed(controller, qapp, monkeypatch):
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    s = get_session_factory()()
    item = cm.get_item(0)
    _seed_row(s, item.record_id, "weird_autotag", STATE_UNMATCHED,
              raw_tag="weird_autotag_raw")
    s.commit()
    s.close()

    _no_dialog(monkeypatch)
    ctrl.on_tag_action("weird_autotag", "delete_key")
    qapp.processEvents()

    s = get_session_factory()()
    assert image_tag_repo.get_row_by_name(
        s, item.record_id, "weird_autotag",
    ) is None
    dismissed = image_unmatched_dismissed_repo.list_lower_for_image(
        s, item.record_id,
    )
    assert "weird_autotag_raw" in dismissed
    s.close()


def test_multi_select_delete_key_per_state(controller, qapp, monkeypatch):
    """Mixed-state multi-select: each tag is demoted per the matrix in one
    transaction, with no confirmation dialog."""
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    s = get_session_factory()()
    item = cm.get_item(0)
    ut_a = user_tag_repo.upsert(s, "wl_tag")
    ut_b = user_tag_repo.upsert(s, "acc_tag")
    _seed_row(s, item.record_id, "wl_tag", STATE_WHITELIST,
              user_tag_id=ut_a.id)
    _seed_row(s, item.record_id, "acc_tag", STATE_INDIV_ACCEPTED,
              user_tag_id=ut_b.id)
    _seed_row(s, item.record_id, "blocked_tag", STATE_INDIV_BLOCKED)
    _seed_row(s, item.record_id, "um_tag", STATE_UNMATCHED, raw_tag="um_raw")
    _seed_row(s, item.record_id, "manual_tag", STATE_MANUAL)
    s.commit()
    s.close()

    _no_dialog(monkeypatch)
    ctrl.on_tag_multi_action(
        ["wl_tag", "acc_tag", "blocked_tag", "um_tag", "manual_tag"],
        "delete_key",
    )
    qapp.processEvents()

    s = get_session_factory()()
    wl = image_tag_repo.get_row_by_name(s, item.record_id, "wl_tag")
    acc = image_tag_repo.get_row_by_name(s, item.record_id, "acc_tag")
    assert wl is not None and wl.state == STATE_INDIV_BLOCKED
    assert acc is not None and acc.state == STATE_UNMATCHED
    assert image_tag_repo.get_row_by_name(
        s, item.record_id, "blocked_tag",
    ) is None
    assert image_tag_repo.get_row_by_name(
        s, item.record_id, "um_tag",
    ) is None
    assert image_tag_repo.get_row_by_name(
        s, item.record_id, "manual_tag",
    ) is None
    dismissed = image_unmatched_dismissed_repo.list_lower_for_image(
        s, item.record_id,
    )
    assert "um_raw" in dismissed
    s.close()
