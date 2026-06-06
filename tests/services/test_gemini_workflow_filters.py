"""`GeminiBatchWorkflow._find_uncaptioned_images` and the
`uncaptioned_only` / `fallback_only` filter composition. Both filters
are independent set membership tests; when both are on, the
`file_whitelist` passed to the BatchHandler is their intersection."""
from unittest.mock import patch

import pytest
from PIL import Image

from src.models.settings import AppSettings
from src.repositories import image_record_repo, image_state_repo
from src.services.gemini_workflow import GeminiBatchWorkflow
from src.utils.image_hash import image_hash


@pytest.fixture(autouse=True)
def _isolated_db(tmp_path, monkeypatch):
    """Point the DB at a fresh per-test directory so DB state doesn't
    leak between tests in this file (and doesn't pollute the user's
    real config)."""
    from src.db import engine as db_engine
    monkeypatch.setattr(AppSettings, "CONFIG_DIR", tmp_path / "config")
    db_engine.reset_for_tests()
    yield
    db_engine.reset_for_tests()


def _seed_db(paths_with_captioned_flag):
    from src.db.engine import get_session_factory
    s = get_session_factory()()
    try:
        for p, captioned in paths_with_captioned_flag:
            h = image_hash(p)
            rec = image_record_repo.upsert(s, image_hash=h, path=str(p))
            if captioned:
                image_state_repo.mark_captioned(s, rec.id, origin="auto")
        s.commit()
    finally:
        s.close()


def _workflow():
    # Construct without touching the SDK: __init__ creates a BatchHandler
    # which holds an API client; we never call API methods in these tests.
    with patch("src.services.gemini_workflow.BatchHandler"):
        return GeminiBatchWorkflow(api_key="dummy", model_name="m")


def test_find_uncaptioned_images_returns_only_db_uncaptioned(tmp_path):
    sub = tmp_path / "alpha"
    sub.mkdir()
    paths = []
    for i in range(4):
        p = sub / f"a{i}.png"
        Image.new("RGB", (4 + i, 4 + i), (i * 50, 0, 0)).save(p)
        paths.append(p)
    # Captioned: indices 0 and 2.  Uncaptioned: 1 and 3.
    _seed_db([(paths[0], True), (paths[1], False),
              (paths[2], True), (paths[3], False)])

    out = _workflow()._find_uncaptioned_images([str(sub)])
    assert out == {str(paths[1]), str(paths[3])}


def test_find_uncaptioned_images_no_db_record_treats_as_uncaptioned(tmp_path):
    sub = tmp_path / "beta"
    sub.mkdir()
    p = sub / "fresh.png"
    Image.new("RGB", (4, 4)).save(p)
    # No DB row at all — should still be reported as uncaptioned.

    out = _workflow()._find_uncaptioned_images([str(sub)])
    assert out == {str(p)}


def test_run_intersects_fallback_and_uncaptioned_filters(tmp_path):
    """When both `fallback_only` and `uncaptioned_only` are set, the
    file_whitelist handed to BatchHandler is the set intersection. We
    short-circuit `_find_*` and the handler so we only verify the
    intersection logic — no API, no real image processing."""
    sub = tmp_path / "gamma"
    sub.mkdir()
    # Create 3 fake input files; their absolute paths are the set members.
    for i in range(3):
        (sub / f"g{i}.png").write_bytes(b"x")

    wf = _workflow()
    fallback_set = {"a", "b", "c"}
    uncaptioned_set = {"b", "c", "d"}
    wf._find_fallback_images = lambda input_dirs, output_root: fallback_set
    wf._find_uncaptioned_images = lambda input_dirs: uncaptioned_set

    captured: dict = {}
    def fake_upload(directories, output_root, *, progress_callback=None,
                    file_whitelist=None, **_):
        captured["file_whitelist"] = file_whitelist
        return []
    wf.handler.upload_files_from_directories = fake_upload

    # Set callbacks to no-ops so logging works.
    wf.log_callback = lambda *_a, **_kw: None
    wf.progress_callback = None
    wf.status_callback = None

    wf.run(
        [str(sub)], str(tmp_path / "out"), [{"name": "p", "content": "hi"}],
        fallback_only=True, uncaptioned_only=True,
    )

    # b and c are in both sets.
    assert captured["file_whitelist"] == {"b", "c"}


def test_run_no_filters_passes_none_whitelist(tmp_path):
    sub = tmp_path / "delta"
    sub.mkdir()
    (sub / "x.png").write_bytes(b"x")

    wf = _workflow()
    captured: dict = {}
    def fake_upload(directories, output_root, *, progress_callback=None,
                    file_whitelist=None, **_):
        captured["file_whitelist"] = file_whitelist
        return []
    wf.handler.upload_files_from_directories = fake_upload
    wf.log_callback = lambda *_a, **_kw: None
    wf.progress_callback = None

    wf.run(
        [str(sub)], str(tmp_path / "out"), [{"name": "p", "content": "hi"}],
    )

    assert captured["file_whitelist"] is None
