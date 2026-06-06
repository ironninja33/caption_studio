"""`_refresh_completer_from_user_tags` builds the autocomplete list as
the union of whitelist names + distinct manual tag names across the
dataset (whitelist casing wins on case-insensitive overlap). It must
be re-run whenever a new manual tag is typed via `on_tag_added`, not
only when the whitelist itself changes."""
from pathlib import Path

import pytest
from PIL import Image

from src.controllers.manual_controller import ManualCaptionerController
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.settings import AppSettings
from src.models.tag_vocabulary import TagVocabulary
from src.repositories import image_tag_repo, user_tag_repo
from src.repositories.image_tag_repo import STATE_MANUAL, STATE_UNMATCHED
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
    ctrl._primary_index = 0

    yield ctrl, cm, view
    AppSettings._instance = None
    db_engine.reset_for_tests()


def _completer_strings(view) -> list[str]:
    model = view.caption_pane._completer.model()
    return [model.data(model.index(i, 0)) for i in range(model.rowCount())]


def test_refresh_includes_whitelist_and_manual_dedupes_case(controller,
                                                            qapp):
    ctrl, cm, view = controller
    from src.db.engine import get_session_factory
    s = get_session_factory()()
    # Whitelist: "asian", "freckles".
    user_tag_repo.upsert(s, "asian")
    user_tag_repo.upsert(s, "freckles")
    # Manual tags on the active image: a unique one + a case-overlap
    # with the whitelist (must collapse to the whitelist casing).
    item = cm.get_item(0)
    image_tag_repo.set_state(s, item.record_id, "redhead", STATE_MANUAL,
                             origin="user", raw_tag="redhead")
    image_tag_repo.set_state(s, item.record_id, "Asian", STATE_MANUAL,
                             origin="user", raw_tag="Asian")
    # Unmatched row must NOT leak into the completer.
    image_tag_repo.set_state(s, item.record_id, "noise", STATE_UNMATCHED,
                             raw_tag="noise")
    s.commit()
    s.close()

    ctrl._invalidate_suggestion_cache()
    ctrl._refresh_completer_from_user_tags()
    qapp.processEvents()

    names = _completer_strings(view)
    # Three entries: whitelist asian, whitelist freckles, manual redhead.
    # "Asian" manual must collapse to "asian" (whitelist casing wins).
    assert [n.lower() for n in names] == ["asian", "freckles", "redhead"]
    assert "asian" in names and "Asian" not in names
    assert "noise" not in names


def test_on_tag_added_refreshes_completer_with_new_manual_tag(controller,
                                                              qapp):
    """The bug: typing a brand-new manual tag did not appear in the
    autocomplete on the next keystroke. After this fix, `on_tag_added`
    invalidates the cache and pushes a refreshed string list."""
    ctrl, cm, view = controller
    from src.db.engine import get_session_factory
    # Seed an initial whitelist entry so there's a baseline.
    s = get_session_factory()()
    user_tag_repo.upsert(s, "baseline")
    s.commit()
    s.close()
    ctrl._invalidate_suggestion_cache()
    ctrl._refresh_completer_from_user_tags()
    qapp.processEvents()
    assert "baseline" in _completer_strings(view)
    assert "freshly_typed_tag" not in _completer_strings(view)

    ctrl.on_tag_added("freshly_typed_tag")
    qapp.processEvents()

    names = _completer_strings(view)
    assert "baseline" in names
    assert "freshly_typed_tag" in names


def test_on_tag_added_multi_select_also_refreshes(controller, qapp):
    ctrl, cm, view = controller
    from src.db.engine import get_session_factory
    s = get_session_factory()()
    user_tag_repo.upsert(s, "baseline")
    s.commit()
    s.close()
    ctrl._invalidate_suggestion_cache()
    ctrl._refresh_completer_from_user_tags()
    qapp.processEvents()
    assert "multi_added" not in _completer_strings(view)

    # Force multi-select state on indices 0 and 1.
    ctrl._selected_indices = [0, 1]
    ctrl.on_tag_added("multi_added")
    qapp.processEvents()

    assert "multi_added" in _completer_strings(view)


def test_unmatched_and_blocked_never_enter_completer(controller, qapp):
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    from src.repositories.image_tag_repo import STATE_INDIV_BLOCKED
    s = get_session_factory()()
    item = cm.get_item(0)
    image_tag_repo.set_state(s, item.record_id, "junk_unmatched",
                             STATE_UNMATCHED, raw_tag="junk_unmatched")
    image_tag_repo.set_state(s, item.record_id, "junk_blocked",
                             STATE_INDIV_BLOCKED, raw_tag="junk_blocked")
    s.commit()
    s.close()
    ctrl._invalidate_suggestion_cache()
    ctrl._refresh_completer_from_user_tags()
    qapp.processEvents()

    names = _completer_strings(controller[2])
    assert "junk_unmatched" not in names
    assert "junk_blocked" not in names
