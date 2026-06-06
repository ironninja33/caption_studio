"""Bulk DB actions (`Delete from whitelist`, `Add to whitelist`, etc.)
must not trigger the `.changed → reconcile_unmatched_and_blocked`
cascade on every loaded item.

Two regressions this guards against:

1. **UI lockup.** The pre-fix loop iterated every loaded item on the
   main thread, calling `sync_from_db` + `_serialize_and_save` per item.
   For ~9k loaded images that was tens of thousands of DB ops plus a
   file write each, freezing the UI.
2. **Unmatched wipe.** `_serialize_and_save` emits `.changed`, which
   fires `_sync_item_to_db` → `on_item_changed` → `_reconcile_tags` →
   `_reconcile_unmatched_and_blocked`. That last step wipes every
   `state='unmatched'` row for the image and reinserts from the
   item's in-memory `_unmatched_autotags`. The cascade is redundant
   (the bulk action already wrote correct state) and dangerous if
   anything in the cascade misbehaves for any item.
"""
from pathlib import Path

import pytest
from PIL import Image

from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.settings import AppSettings
from src.models.tag_vocabulary import TagVocabulary
from src.controllers.manual_controller import ManualCaptionerController
from src.db.schema import ImageTag
from src.repositories import image_tag_repo, user_tag_repo
from src.repositories.image_tag_repo import (
    STATE_INDIV_ACCEPTED, STATE_UNMATCHED, STATE_WHITELIST,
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
    for i in range(3):
        Image.new("RGB", (8, 8), (i * 80, 100, 200)).save(sub / f"img{i}.png")
        (sub / f"img{i}.txt").write_text(f"common_a, asian", encoding="utf-8")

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

    # Now turn the 'asian' rows into whitelist (simulating a tagger run
    # that matched the whitelist entry).
    from src.db.engine import get_session_factory
    s = get_session_factory()()
    ut = user_tag_repo.upsert(s, "asian")
    for item in cm.get_all_items_flat():
        row = image_tag_repo.get_row_by_name(s, item.record_id, "asian")
        row.state = STATE_WHITELIST
        row.user_tag_id = ut.id
        row.confidence = 0.85
        row.raw_tag = "asian"
        # Seed two unmatched rows per image — these are what we test the
        # cascade does NOT wipe.
        image_tag_repo.set_state(
            s, item.record_id, f"junk_{item.record_id}_a", STATE_UNMATCHED,
            raw_tag=f"junk_{item.record_id}_a", confidence=0.3,
        )
        image_tag_repo.set_state(
            s, item.record_id, f"junk_{item.record_id}_b", STATE_UNMATCHED,
            raw_tag=f"junk_{item.record_id}_b", confidence=0.4,
        )
    s.commit()
    # Re-sync items so in-memory matches the post-seed DB.
    for item in cm.get_all_items_flat():
        item.sync_from_db(s)
    s.close()

    yield ctrl, cm, view
    AppSettings._instance = None
    db_engine.reset_for_tests()


def test_delete_from_whitelist_demote_preserves_unmatched(controller, qapp):
    ctrl, cm, view = controller
    from src.db.engine import get_session_factory

    # Pre-condition: every image has 2 unmatched rows.
    s = get_session_factory()()
    for item in cm.get_all_items_flat():
        n_um = s.query(ImageTag).filter(
            ImageTag.image_id == item.record_id,
            ImageTag.state == STATE_UNMATCHED,
        ).count()
        assert n_um == 2, f"img {item.record_id}: pre-state unmatched count {n_um}"
    s.close()

    # Force the dialog's "demote_others" branch by monkey-patching it
    # (the dialog's exec() returns a result the controller maps).
    from PyQt6.QtWidgets import QDialog
    monkey_called = {"n": 0}
    original_exec = QDialog.exec

    def fake_exec(self):
        monkey_called["n"] += 1
        # Find the demote-others radio and check it.
        from PyQt6.QtWidgets import QRadioButton
        radios = self.findChildren(QRadioButton)
        for r in radios:
            if "demote" in r.text().lower():
                r.setChecked(True)
                break
        return QDialog.DialogCode.Accepted

    QDialog.exec = fake_exec
    try:
        ctrl._action_delete_from_whitelist(cm.get_item(0), "asian")
    finally:
        QDialog.exec = original_exec
    qapp.processEvents()
    assert monkey_called["n"] == 1, "dialog was not invoked"

    # Post-condition 1: every image's `asian` is now individually_accepted.
    # Post-condition 2: every image still has BOTH unmatched rows.
    s = get_session_factory()()
    for item in cm.get_all_items_flat():
        row = image_tag_repo.get_row_by_name(s, item.record_id, "asian")
        assert row is not None
        assert row.state == STATE_INDIV_ACCEPTED, \
            f"img {item.record_id}: state={row.state}"
        n_um = s.query(ImageTag).filter(
            ImageTag.image_id == item.record_id,
            ImageTag.state == STATE_UNMATCHED,
        ).count()
        assert n_um == 2, f"img {item.record_id}: post-state unmatched count {n_um}"
    s.close()


def test_delete_from_whitelist_hard_delete_preserves_unmatched(controller, qapp):
    ctrl, cm, view = controller
    from src.db.engine import get_session_factory

    s = get_session_factory()()
    for item in cm.get_all_items_flat():
        assert s.query(ImageTag).filter(
            ImageTag.image_id == item.record_id,
            ImageTag.state == STATE_UNMATCHED,
        ).count() == 2
    s.close()

    from PyQt6.QtWidgets import QDialog, QRadioButton
    original_exec = QDialog.exec

    def fake_exec(self):
        radios = self.findChildren(QRadioButton)
        for r in radios:
            if "hard-delete" in r.text().lower():
                r.setChecked(True)
                break
        return QDialog.DialogCode.Accepted

    QDialog.exec = fake_exec
    try:
        ctrl._action_delete_from_whitelist(cm.get_item(0), "asian")
    finally:
        QDialog.exec = original_exec
    qapp.processEvents()

    s = get_session_factory()()
    for item in cm.get_all_items_flat():
        # asian gone from every image
        assert image_tag_repo.get_row_by_name(s, item.record_id, "asian") is None
        # but the unmatched rows survive
        n_um = s.query(ImageTag).filter(
            ImageTag.image_id == item.record_id,
            ImageTag.state == STATE_UNMATCHED,
        ).count()
        assert n_um == 2, f"img {item.record_id}: unmatched count {n_um}"
    s.close()


def test_bulk_loop_only_touches_affected_items(controller, qapp):
    """Performance regression: the bulk loop must not iterate items
    that aren't in the action's summary. We verify by patching
    `_resync_affected_items` to capture the IDs it touches."""
    ctrl, cm, view = controller
    captured: dict = {}
    original = ctrl._resync_affected_items

    def spy(session, affected_ids):
        captured["ids"] = set(affected_ids)
        return original(session, affected_ids)

    ctrl._resync_affected_items = spy

    from PyQt6.QtWidgets import QDialog, QRadioButton
    original_exec = QDialog.exec

    def fake_exec(self):
        radios = self.findChildren(QRadioButton)
        for r in radios:
            if "demote" in r.text().lower():
                r.setChecked(True)
                break
        return QDialog.DialogCode.Accepted

    QDialog.exec = fake_exec
    try:
        ctrl._action_delete_from_whitelist(cm.get_item(0), "asian")
    finally:
        QDialog.exec = original_exec
    qapp.processEvents()

    # All 3 images had `asian` as whitelist — all 3 should be touched.
    expected_ids = {it.record_id for it in cm.get_all_items_flat()}
    assert captured["ids"] == expected_ids


def test_delete_from_whitelist_demote_to_unmatched_keeps_manual_intact(
    controller, qapp,
):
    """The new 'Demote all autotagged instances to unmatched' radio:
    autotag-origin rows (whitelist / accepted / blocked) for the name
    transition to `unmatched`; `state='manual'` rows are left alone.
    Image #2 in the fixture is converted to have a manual `asian` row
    pre-action so we can verify it survives."""
    from src.repositories.image_tag_repo import STATE_MANUAL
    ctrl, cm, view = controller
    from src.db.engine import get_session_factory

    # Convert image #2's `asian` row to manual.
    s = get_session_factory()()
    item2 = cm.get_all_items_flat()[2]
    row = image_tag_repo.get_row_by_name(s, item2.record_id, "asian")
    row.state = STATE_MANUAL
    row.user_tag_id = None
    s.commit()
    s.close()

    from PyQt6.QtWidgets import QDialog, QRadioButton
    original_exec = QDialog.exec

    def fake_exec(self):
        # Match the new radio by its distinctive 'unmatched' keyword;
        # the other 'demote' radio is the existing accepted-demote one.
        radios = self.findChildren(QRadioButton)
        for r in radios:
            if "unmatched" in r.text().lower():
                r.setChecked(True)
                break
        return QDialog.DialogCode.Accepted

    QDialog.exec = fake_exec
    try:
        ctrl._action_delete_from_whitelist(cm.get_item(0), "asian")
    finally:
        QDialog.exec = original_exec
    qapp.processEvents()

    s = get_session_factory()()
    items = cm.get_all_items_flat()
    # Images 0 + 1 had `asian` as whitelist → now unmatched.
    for it in items[:2]:
        row = image_tag_repo.get_row_by_name(s, it.record_id, "asian")
        assert row is not None and row.state == STATE_UNMATCHED, (
            f"img {it.record_id}: expected unmatched, got "
            f"{row.state if row else None}"
        )
    # Image 2's manual row must be left intact.
    row2 = image_tag_repo.get_row_by_name(s, items[2].record_id, "asian")
    assert row2 is not None and row2.state == STATE_MANUAL, (
        "manual instance was clobbered by demote-to-unmatched"
    )
    # And the user_tag row should be deleted (same as the other modes).
    assert user_tag_repo.get_by_name(s, "asian") is None
    s.close()
