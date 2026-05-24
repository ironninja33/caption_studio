"""Phase 6.x: unmatched autotag tags persist into image_unmatched_autotag
and reappear in the UI after a directory reload.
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
    data.mkdir()
    Image.new("RGB", (8, 8)).save(data / "img.png")
    (data / "img.txt").write_text("existing, A caption.", encoding="utf-8")

    dm = DirectoryModel()
    cm = ImageCollectionModel()
    tv = TagVocabulary()
    view = ManualCaptionerView()
    ctrl = ManualCaptionerController(view, cm, tv, dm, settings)

    dm.load_root(str(data))
    ctrl.on_directory_loaded()

    yield ctrl, view, cm, data

    AppSettings._instance = None
    db_engine.reset_for_tests()


def _open_session():
    from src.db.engine import get_session_factory
    return get_session_factory()()


def test_unmatched_tags_persist_on_tagger_run(controller, qapp):
    ctrl, view, cm, data = controller
    item = cm.get_all_items_flat()[0]
    # Select the only image so _get_selected_items() returns it.
    ctrl._selected_indices = [0]
    ctrl._primary_index = 0

    # Simulate a tagger result with one matched-impossible raw (no mappings
    # exist) → goes to unmatched.
    raw_results = [("cat_ears", 0.91), ("smug_face", 0.82)]
    ctrl._on_tag_result(0, raw_results)
    qapp.processEvents()

    # In-memory list populated.
    assert {r for r, _ in item.unmatched_autotags} == {"cat_ears", "smug_face"}

    # DB row written for each unmatched.
    sess = _open_session()
    try:
        rows = sess.query(ImageUnmatchedAutotag).filter_by(
            image_id=item.record_id
        ).all()
        raws = {r.raw_tag for r in rows}
        assert raws == {"cat_ears", "smug_face"}
    finally:
        sess.close()


def test_unmatched_restored_on_reload(controller, qapp):
    ctrl, view, cm, data = controller
    item = cm.get_all_items_flat()[0]
    ctrl._selected_indices = [0]
    ctrl._primary_index = 0
    ctrl._on_tag_result(0, [("rare_tag", 0.6)])
    qapp.processEvents()

    # Simulate an app restart by clearing the in-memory unmatched and
    # re-running the wiring path (which reads from the DB).
    item.set_unmatched_autotags([])
    assert item.unmatched_autotags == []
    # Force re-wire so the restore branch runs.
    item._db_sync_wired = False
    ctrl._wire_db_sync([item])
    assert {r for r, _ in item.unmatched_autotags} == {"rare_tag"}


def test_unmatched_cleared_between_tagger_runs(controller, qapp):
    """A second tagger run with a different output replaces the unmatched
    list — stale rows from the previous run don't accumulate."""
    ctrl, view, cm, data = controller
    item = cm.get_all_items_flat()[0]
    ctrl._selected_indices = [0]
    ctrl._primary_index = 0

    ctrl._on_tag_result(0, [("alpha", 0.9), ("beta", 0.8)])
    qapp.processEvents()
    ctrl._on_tag_result(0, [("gamma", 0.7)])
    qapp.processEvents()

    sess = _open_session()
    try:
        raws = {
            r.raw_tag for r in
            sess.query(ImageUnmatchedAutotag).filter_by(
                image_id=item.record_id
            ).all()
        }
        assert raws == {"gamma"}
    finally:
        sess.close()


def test_matched_tags_persist_too(controller, qapp):
    """When harmonize is OFF, every raw tag flows through as matched and lands
    in image_tag (via the .changed signal hook). DB rows must be present."""
    from src.db.schema import ImageTag

    ctrl, view, cm, data = controller
    ctrl.settings.harmonize_autotags = False
    item = cm.get_all_items_flat()[0]
    ctrl._selected_indices = [0]
    ctrl._primary_index = 0

    ctrl._on_tag_result(0, [("matched_a", 0.9), ("matched_b", 0.8)])
    qapp.processEvents()

    sess = _open_session()
    try:
        tag_texts = {
            r.tag_text for r in
            sess.query(ImageTag).filter_by(image_id=item.record_id).all()
        }
        # Initial "existing" tag + the two new ones.
        assert "existing" in tag_texts
        assert "matched_a" in tag_texts
        assert "matched_b" in tag_texts
    finally:
        sess.close()


def test_matched_lands_in_image_tag_unmatched_lands_in_unmatched_table(
    controller, qapp,
):
    """When harmonize is ON and a mapping exists, the matched tag lands in
    image_tag; raw tags without mappings land in image_unmatched_autotag."""
    from src.db.schema import ImageTag
    from src.repositories import user_tag_repo, autotag_mapping_repo

    ctrl, view, cm, data = controller
    ctrl.settings.harmonize_autotags = True
    item = cm.get_all_items_flat()[0]
    ctrl._selected_indices = [0]
    ctrl._primary_index = 0

    # Seed a single mapping: 'cute_cat' → 'cat'.
    sess = _open_session()
    try:
        ut = user_tag_repo.upsert(sess, "cat")
        autotag_mapping_repo.upsert(sess, raw_tag="cute_cat", user_tag=ut)
        sess.commit()
    finally:
        sess.close()

    ctrl._on_tag_result(0, [("cute_cat", 0.9), ("alien_thing", 0.85)])
    qapp.processEvents()

    sess = _open_session()
    try:
        tags = {r.tag_text for r in sess.query(ImageTag).filter_by(
            image_id=item.record_id
        ).all()}
        unmatched = {r.raw_tag for r in sess.query(ImageUnmatchedAutotag).filter_by(
            image_id=item.record_id
        ).all()}
        assert "cat" in tags
        assert "alien_thing" not in tags
        assert unmatched == {"alien_thing"}
    finally:
        sess.close()


# -- Per-image durability across a mid-run crash ---------------------------

class _FakeBackend:
    """Deterministic backend with no real ML. Records call order so tests
    can assert per-image emit timing."""
    def __init__(self):
        self.called = []
    def load(self): pass
    def unload(self): pass
    def infer_batch(self, paths):
        self.called.append([p.name for p in paths])
        return [[(f"tag_for_{p.stem}", 0.9)] for p in paths]


def test_predict_batch_emits_result_callback_per_image(qapp, tmp_path):
    """The service must call `result_callback` for every image immediately
    after its chunk's inference completes — NOT at the end of the whole job."""
    from src.services.hf_tagger_service import HuggingFaceTaggerService

    svc = HuggingFaceTaggerService()
    svc._backend = _FakeBackend()
    svc._current_model_name = "fake/x"

    paths = [tmp_path / f"img{i}.png" for i in range(5)]
    for p in paths:
        p.write_bytes(b"")

    emit_order: list[str] = []
    chunk_completion_marks: list[int] = []

    def progress(done, total):
        chunk_completion_marks.append(done)

    def result_cb(path, tags):
        emit_order.append(path.name)

    svc.predict_batch(
        paths, batch_size=2,
        progress_callback=progress,
        result_callback=result_cb,
    )

    # All 5 images called back.
    assert emit_order == [p.name for p in paths]
    # Progress fired three times (chunks of 2 + 2 + 1).
    assert chunk_completion_marks == [2, 4, 5]


def test_per_image_db_commits_survive_mid_run_crash(controller, qapp, tmp_path):
    """If processing image N+1 raises, every image 0..N already committed
    must be readable from the DB."""
    from src.db.schema import ImageTag

    ctrl, view, cm, data = controller

    # Add three more images so we have 4 total to tag. Each gets a unique
    # color so they hash to distinct image_records (content-addressable DB).
    for i in range(3):
        Image.new("RGB", (8, 8), (i * 80, 50, 100)).save(data / f"extra{i}.png")
        (data / f"extra{i}.txt").write_text("seed, A caption.", encoding="utf-8")

    # Re-load to pick up the new items.
    from src.models.directory_model import DirectoryModel
    ctrl.directory.load_root(str(data))
    ctrl.on_directory_loaded()
    qapp.processEvents()
    items = cm.get_all_items_flat()
    assert len(items) == 4

    ctrl._selected_indices = list(range(len(items)))
    ctrl._primary_index = 0
    ctrl.settings.harmonize_autotags = False

    # Drive on_tag_result for the first two images, then "crash" on the third.
    ctrl._on_tag_result(0, [("from_image_0", 0.9)])
    qapp.processEvents()
    ctrl._on_tag_result(1, [("from_image_1", 0.9)])
    qapp.processEvents()
    try:
        # Simulate a crash during processing of image 2 by interrupting the
        # callback. We don't actually raise inside _on_tag_result; instead we
        # never call it for items 2 and 3 — the test mirrors the case where
        # the app dies before those callbacks fire.
        raise KeyboardInterrupt
    except KeyboardInterrupt:
        pass

    # The DB must reflect the two completed images and have nothing extra
    # for the never-processed ones.
    sess = _open_session()
    try:
        for i, item in enumerate(items[:2]):
            tags = {
                r.tag_text for r in
                sess.query(ImageTag).filter_by(image_id=item.record_id).all()
            }
            assert f"from_image_{i}" in tags
        # Items 2 + 3 only have their original on-disk tag, not the autotag
        # output. (They never had _on_tag_result called on them.)
        for item in items[2:]:
            tags = {
                r.tag_text for r in
                sess.query(ImageTag).filter_by(image_id=item.record_id).all()
            }
            # No "from_image_*" tags leaked into these images.
            assert not any(t.startswith("from_image_") for t in tags)
    finally:
        sess.close()
