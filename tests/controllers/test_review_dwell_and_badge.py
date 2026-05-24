"""Manual controller review-state flow: dwell timer marks reviewed only
when active long enough; mark gated by eligibility; new autotag run
invalidates the badge."""
import pytest
from PIL import Image
from PyQt6.QtCore import QTimer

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
    sub = data / "sub"
    sub.mkdir(parents=True)
    for i in range(2):
        Image.new("RGB", (8, 8), (i * 30, 100, 200)).save(sub / f"img{i}.png")
        # No .txt — these are pristine, must be auto-event'd before review.

    dm = DirectoryModel()
    cm = ImageCollectionModel()
    tv = TagVocabulary()
    view = ManualCaptionerView()
    # Speed the dwell so tests run in well under a second.
    ManualCaptionerController.REVIEW_DWELL_MS = 50
    ctrl = ManualCaptionerController(view, cm, tv, dm, settings)

    dm.load_root(str(data))
    ctrl.on_directory_loaded()
    if ctrl._dir_load_worker is not None:
        ctrl._dir_load_worker.wait()
    qapp.processEvents()

    yield ctrl, cm
    AppSettings._instance = None
    db_engine.reset_for_tests()


def _wait_ms(qapp, ms):
    """Spin the event loop for ms milliseconds."""
    done = [False]
    QTimer.singleShot(ms, lambda: done.__setitem__(0, True))
    while not done[0]:
        qapp.processEvents()


def test_pristine_image_is_not_marked_reviewed_on_dwell(controller, qapp):
    """An image with no autotag / autocaption event is not eligible —
    even staring at it for the full dwell does nothing."""
    ctrl, cm = controller
    ctrl.on_selection_changed([0])
    qapp.processEvents()
    _wait_ms(qapp, 80)
    item = cm.get_item(0)
    from src.db.engine import get_session_factory
    from src.repositories import image_state_repo
    s = get_session_factory()()
    try:
        assert not image_state_repo.is_reviewed_current(s, item.record_id)
    finally:
        s.close()


def test_dwell_marks_reviewed_after_autotag(controller, qapp):
    ctrl, cm = controller
    item = cm.get_item(0)
    # Simulate an autotag event.
    from src.db.engine import get_session_factory
    from src.repositories import image_state_repo
    s = get_session_factory()()
    image_state_repo.mark_tagged(s, item.record_id, origin="autotag")
    s.commit()
    s.close()

    ctrl.on_selection_changed([0])
    qapp.processEvents()
    _wait_ms(qapp, 80)

    s = get_session_factory()()
    try:
        assert image_state_repo.is_reviewed_current(s, item.record_id)
    finally:
        s.close()


def test_moving_off_image_before_dwell_does_not_mark(controller, qapp):
    ctrl, cm = controller
    item = cm.get_item(0)
    # Make eligible.
    from src.db.engine import get_session_factory
    from src.repositories import image_state_repo
    s = get_session_factory()()
    image_state_repo.mark_tagged(s, item.record_id, origin="autotag")
    s.commit()
    s.close()
    ctrl.on_selection_changed([0])
    qapp.processEvents()
    # Move away well before the 50ms dwell.
    ctrl.on_selection_changed([1])
    qapp.processEvents()
    _wait_ms(qapp, 80)
    s = get_session_factory()()
    try:
        assert not image_state_repo.is_reviewed_current(s, item.record_id)
    finally:
        s.close()


def test_manual_mark_unreviewed_clears(controller, qapp):
    ctrl, cm = controller
    item = cm.get_item(0)
    from src.db.engine import get_session_factory
    from src.repositories import image_state_repo
    s = get_session_factory()()
    image_state_repo.mark_tagged(s, item.record_id, origin="autotag")
    image_state_repo.mark_reviewed(s, item.record_id)
    s.commit()
    s.close()
    ctrl.on_mark_unreviewed_for_images([0])
    qapp.processEvents()
    s = get_session_factory()()
    try:
        assert not image_state_repo.is_reviewed_current(s, item.record_id)
    finally:
        s.close()


def test_reset_all_reviews_clears_every_loaded_image(controller, qapp):
    ctrl, cm = controller
    from src.db.engine import get_session_factory
    from src.repositories import image_state_repo
    s = get_session_factory()()
    for it in cm.get_all_items_flat():
        image_state_repo.mark_tagged(s, it.record_id, origin="autotag")
        image_state_repo.mark_reviewed(s, it.record_id)
    s.commit()
    s.close()
    ctrl.on_reset_all_reviews()
    qapp.processEvents()
    s = get_session_factory()()
    try:
        for it in cm.get_all_items_flat():
            assert not image_state_repo.is_reviewed_current(s, it.record_id)
    finally:
        s.close()
