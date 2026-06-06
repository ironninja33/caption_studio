"""`_action_add_to_whitelist` and `_action_map_to_whitelist` prompt only
when the cross-image promotion will affect rows on *other* loaded
images. The count is of `unmatched` + `individually_accepted` rows
matching the tag (or raw_tag for the mapping flow); `individually_blocked`
rows are never auto-promoted and must not be counted.

If the active image is the only one carrying the tag, no dialog appears
and the promotion runs silently.
"""
from PIL import Image
import pytest

from src.controllers.manual_controller import ManualCaptionerController
from src.db.schema import AutotagMapping, ImageTag
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.settings import AppSettings
from src.models.tag_vocabulary import TagVocabulary
from src.repositories import image_tag_repo, user_tag_repo
from src.repositories.image_tag_repo import (
    STATE_INDIV_ACCEPTED, STATE_INDIV_BLOCKED, STATE_UNMATCHED,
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
    for i in range(5):
        Image.new("RGB", (8, 8), (i * 40, 100, 200)).save(sub / f"img{i}.png")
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

    ctrl._primary_index = 0  # image 0 is the active row's image

    yield ctrl, cm, view
    AppSettings._instance = None
    db_engine.reset_for_tests()


def _no_dialog(monkeypatch):
    """Fail the test if any QMessageBox / QDialog tries to display."""
    from PyQt6.QtWidgets import QMessageBox, QDialog

    def _boom(*a, **kw):
        raise AssertionError("no dialog was expected on this path")
    monkeypatch.setattr(QMessageBox, "question", _boom)
    monkeypatch.setattr(QDialog, "exec", _boom)


def _capture_question(monkeypatch, *, reply):
    """Intercept QMessageBox.question; capture (title, text) and return
    the configured `reply` button. Returns the list that will be appended
    to."""
    from PyQt6.QtWidgets import QMessageBox
    seen: list[tuple[str, str]] = []

    def fake_question(parent, title, text, *args, **kwargs):
        seen.append((title, text))
        return reply
    monkeypatch.setattr(QMessageBox, "question", fake_question)
    return seen


# ---------------------------------------------------------------------------
# Add to whitelist — verbatim path
# ---------------------------------------------------------------------------

def test_add_no_dialog_when_only_active_image_has_tag(controller, qapp,
                                                     monkeypatch):
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    s = get_session_factory()()
    active = cm.get_item(0)
    image_tag_repo.set_state(
        s, active.record_id, "freckles", STATE_UNMATCHED,
        raw_tag="freckles", confidence=0.5,
    )
    s.commit()
    s.close()

    _no_dialog(monkeypatch)
    ctrl._action_add_to_whitelist(active, "freckles")
    qapp.processEvents()

    s = get_session_factory()()
    here = image_tag_repo.get_row_by_name(s, active.record_id, "freckles")
    assert here is not None and here.state == STATE_WHITELIST
    # No other image should have grown a row.
    for i in range(1, 5):
        other = cm.get_item(i)
        assert image_tag_repo.get_row_by_name(
            s, other.record_id, "freckles",
        ) is None
    s.close()


def test_add_dialog_counts_only_unmatched_and_accepted_on_others(
    controller, qapp, monkeypatch,
):
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    from PyQt6.QtWidgets import QMessageBox
    s = get_session_factory()()
    active = cm.get_item(0)
    img2, img3, img4, img5 = (cm.get_item(i) for i in range(1, 5))
    image_tag_repo.set_state(
        s, active.record_id, "freckles", STATE_UNMATCHED,
        raw_tag="freckles",
    )
    image_tag_repo.set_state(
        s, img2.record_id, "freckles", STATE_UNMATCHED, raw_tag="freckles",
    )
    image_tag_repo.set_state(
        s, img3.record_id, "freckles", STATE_INDIV_ACCEPTED,
        raw_tag="freckles",
    )
    image_tag_repo.set_state(
        s, img4.record_id, "freckles", STATE_INDIV_BLOCKED,
        raw_tag="freckles",
    )
    # img5 has no row.
    s.commit()
    s.close()

    seen = _capture_question(
        monkeypatch, reply=QMessageBox.StandardButton.Yes,
    )
    ctrl._action_add_to_whitelist(active, "freckles")
    qapp.processEvents()

    # Dialog was shown with count == 2 (img2 + img3; img4 blocked is
    # excluded; img5 has no row; active is excluded).
    assert len(seen) == 1
    title, text = seen[0]
    assert title == "Add to whitelist"
    assert "2 matching" in text

    s = get_session_factory()()
    assert image_tag_repo.get_row_by_name(
        s, active.record_id, "freckles",
    ).state == STATE_WHITELIST
    assert image_tag_repo.get_row_by_name(
        s, img2.record_id, "freckles",
    ).state == STATE_WHITELIST
    assert image_tag_repo.get_row_by_name(
        s, img3.record_id, "freckles",
    ).state == STATE_WHITELIST
    # individually_blocked must NOT be auto-promoted.
    assert image_tag_repo.get_row_by_name(
        s, img4.record_id, "freckles",
    ).state == STATE_INDIV_BLOCKED
    assert image_tag_repo.get_row_by_name(
        s, img5.record_id, "freckles",
    ) is None
    s.close()


def test_add_dialog_cancel_aborts_no_changes(controller, qapp, monkeypatch):
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    from PyQt6.QtWidgets import QMessageBox
    s = get_session_factory()()
    active = cm.get_item(0)
    img2 = cm.get_item(1)
    image_tag_repo.set_state(
        s, active.record_id, "freckles", STATE_UNMATCHED,
        raw_tag="freckles",
    )
    image_tag_repo.set_state(
        s, img2.record_id, "freckles", STATE_UNMATCHED, raw_tag="freckles",
    )
    s.commit()
    s.close()

    _capture_question(monkeypatch, reply=QMessageBox.StandardButton.No)
    ctrl._action_add_to_whitelist(active, "freckles")
    qapp.processEvents()

    s = get_session_factory()()
    assert image_tag_repo.get_row_by_name(
        s, active.record_id, "freckles",
    ).state == STATE_UNMATCHED
    assert image_tag_repo.get_row_by_name(
        s, img2.record_id, "freckles",
    ).state == STATE_UNMATCHED
    # The user_tag row must not have been created either.
    assert user_tag_repo.get_by_name(s, "freckles") is None
    s.close()


# ---------------------------------------------------------------------------
# Map to whitelist — by raw_tag
# ---------------------------------------------------------------------------

def _stub_target_name_dialog(monkeypatch, chosen: str):
    """The map flow opens a QDialog with a QLineEdit; replace exec with
    one that types `chosen` into the line edit and accepts."""
    from PyQt6.QtWidgets import QDialog, QLineEdit

    def fake_exec(self):
        edits = self.findChildren(QLineEdit)
        if edits:
            edits[0].setText(chosen)
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(QDialog, "exec", fake_exec)


def test_map_no_dialog_when_only_active_image_has_raw(controller, qapp,
                                                     monkeypatch):
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    from PyQt6.QtWidgets import QMessageBox
    s = get_session_factory()()
    active = cm.get_item(0)
    image_tag_repo.set_state(
        s, active.record_id, "long_hair", STATE_UNMATCHED,
        raw_tag="long_hair",
    )
    s.commit()
    s.close()

    _stub_target_name_dialog(monkeypatch, "long hair")
    # No QMessageBox.question expected.
    def _boom(*a, **kw):
        raise AssertionError("no confirmation dialog expected")
    monkeypatch.setattr(QMessageBox, "question", _boom)

    ctrl._action_map_to_whitelist(active, "long_hair")
    qapp.processEvents()

    s = get_session_factory()()
    row = image_tag_repo.get_row_by_name(s, active.record_id, "long hair")
    assert row is not None and row.state == STATE_WHITELIST
    # Mapping row was written (raw_tag → user_tag).
    mappings = s.query(AutotagMapping).filter(
        AutotagMapping.raw_tag == "long_hair",
    ).all()
    assert len(mappings) == 1
    s.close()


def test_map_dialog_counts_only_other_images(controller, qapp, monkeypatch):
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    from PyQt6.QtWidgets import QMessageBox
    s = get_session_factory()()
    active = cm.get_item(0)
    img2, img3, img4 = (cm.get_item(i) for i in range(1, 4))
    image_tag_repo.set_state(
        s, active.record_id, "long_hair", STATE_UNMATCHED,
        raw_tag="long_hair",
    )
    image_tag_repo.set_state(
        s, img2.record_id, "long_hair", STATE_UNMATCHED,
        raw_tag="long_hair",
    )
    image_tag_repo.set_state(
        s, img3.record_id, "long_hair", STATE_INDIV_ACCEPTED,
        raw_tag="long_hair",
    )
    image_tag_repo.set_state(
        s, img4.record_id, "long_hair", STATE_INDIV_BLOCKED,
        raw_tag="long_hair",
    )
    s.commit()
    s.close()

    _stub_target_name_dialog(monkeypatch, "long hair")
    seen = _capture_question(
        monkeypatch, reply=QMessageBox.StandardButton.Yes,
    )

    ctrl._action_map_to_whitelist(active, "long_hair")
    qapp.processEvents()

    # Count == 2 (img2 + img3; img4 blocked excluded; active excluded).
    assert len(seen) == 1
    title, text = seen[0]
    assert title == "Map to whitelist"
    assert "2 matching" in text
    assert "long_hair" in text and "long hair" in text

    s = get_session_factory()()
    for img in (active, img2, img3):
        row = image_tag_repo.get_row_by_name(s, img.record_id, "long hair")
        assert row is not None and row.state == STATE_WHITELIST
    # img4 still individually_blocked under its raw name.
    blocked = image_tag_repo.get_row_by_name(
        s, img4.record_id, "long_hair",
    )
    assert blocked is not None and blocked.state == STATE_INDIV_BLOCKED
    s.close()


def test_map_dialog_cancel_writes_no_mapping(controller, qapp, monkeypatch):
    """Cancelling the post-target-name confirmation must abort *before*
    `autotag_mapping` and any per-image transitions are written."""
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    from PyQt6.QtWidgets import QMessageBox
    s = get_session_factory()()
    active = cm.get_item(0)
    img2 = cm.get_item(1)
    image_tag_repo.set_state(
        s, active.record_id, "long_hair", STATE_UNMATCHED,
        raw_tag="long_hair",
    )
    image_tag_repo.set_state(
        s, img2.record_id, "long_hair", STATE_UNMATCHED,
        raw_tag="long_hair",
    )
    s.commit()
    s.close()

    _stub_target_name_dialog(monkeypatch, "long hair")
    _capture_question(monkeypatch, reply=QMessageBox.StandardButton.No)

    ctrl._action_map_to_whitelist(active, "long_hair")
    qapp.processEvents()

    s = get_session_factory()()
    # Original rows unchanged.
    for img in (active, img2):
        row = image_tag_repo.get_row_by_name(
            s, img.record_id, "long_hair",
        )
        assert row is not None and row.state == STATE_UNMATCHED
    # No mapping row written.
    assert s.query(AutotagMapping).filter(
        AutotagMapping.raw_tag == "long_hair",
    ).count() == 0
    s.close()
