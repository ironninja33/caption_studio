"""`_action_map_to_individually_accept` mirrors the Map-to-whitelist
right-click flow but writes IA-tier user_tag rows and lands
per-image promotions at `individually_accepted` instead of
`whitelist`. The 'a' / single-image "Individually accept" path
(`_action_individually_accept`) is also extended to look up an IA
mapping before falling back to today's raw-as-canonical behavior."""
from PIL import Image
import pytest

from src.controllers.manual_controller import ManualCaptionerController
from src.db.schema import AutotagMapping
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.settings import AppSettings
from src.models.tag_vocabulary import TagVocabulary
from src.repositories import image_tag_repo, user_tag_repo, autotag_mapping_repo
from src.repositories.image_tag_repo import (
    STATE_INDIV_ACCEPTED, STATE_UNMATCHED,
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
    ctrl._primary_index = 0
    yield ctrl, cm, view
    AppSettings._instance = None
    db_engine.reset_for_tests()


def _stub_target_name_dialog(monkeypatch, chosen: str):
    """Replace QDialog.exec with one that types `chosen` into the
    dialog's QLineEdit and clicks Accept."""
    from PyQt6.QtWidgets import QDialog, QLineEdit

    def fake_exec(self):
        edits = self.findChildren(QLineEdit)
        if edits:
            edits[0].setText(chosen)
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(QDialog, "exec", fake_exec)


def _capture_question(monkeypatch, *, reply):
    from PyQt6.QtWidgets import QMessageBox
    seen: list[tuple[str, str]] = []

    def fake_question(parent, title, text, *args, **kwargs):
        seen.append((title, text))
        return reply
    monkeypatch.setattr(QMessageBox, "question", fake_question)
    return seen


# ---------------------------------------------------------------------------
# 'a' key / single-image accept
# ---------------------------------------------------------------------------

def test_a_key_with_no_mapping_keeps_raw_as_canonical(controller, qapp):
    """First instance: no IA mapping exists for the raw. 'a' promotes
    just this row to IA with the raw text as canonical (no mapping is
    created — that's the deliberate-action right-click flow's job)."""
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    s = get_session_factory()()
    active = cm.get_item(0)
    image_tag_repo.set_state(
        s, active.record_id, "score_9", STATE_UNMATCHED,
        raw_tag="score_9", confidence=0.95,
    )
    s.commit()
    s.close()

    ctrl._action_individually_accept(active, "score_9")
    qapp.processEvents()

    s = get_session_factory()()
    row = image_tag_repo.get_row_by_name(s, active.record_id, "score_9")
    assert row is not None
    assert row.state == STATE_INDIV_ACCEPTED
    # No mapping created.
    assert s.query(AutotagMapping).filter(
        AutotagMapping.raw_tag == "score_9",
    ).count() == 0
    # No user_tag created.
    assert user_tag_repo.get_by_name(s, "score_9") is None
    s.close()


def test_a_key_with_existing_ia_mapping_writes_mapped_canonical(
    controller, qapp,
):
    """Subsequent 'a' on a different image with the same raw: the IA
    mapping auto-applies and the row lands at IA with the mapped
    canonical name (not the raw)."""
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    s = get_session_factory()()
    # Seed an existing IA mapping.
    ut = user_tag_repo.upsert(s, "Quality", tier="individually_accepted")
    autotag_mapping_repo.upsert(
        s, raw_tag="score_9", user_tag=ut, source_model_id=None,
    )
    # Image 1 has the unmatched candidate.
    img1 = cm.get_item(1)
    image_tag_repo.set_state(
        s, img1.record_id, "score_9", STATE_UNMATCHED,
        raw_tag="score_9", confidence=0.92,
    )
    s.commit()
    s.close()

    ctrl._primary_index = 1
    ctrl._action_individually_accept(img1, "score_9")
    qapp.processEvents()

    s = get_session_factory()()
    # tag_text is now the mapped canonical.
    row = image_tag_repo.get_row_by_name(s, img1.record_id, "Quality")
    assert row is not None
    assert row.state == STATE_INDIV_ACCEPTED
    assert row.user_tag_id == ut.id
    s.close()


# ---------------------------------------------------------------------------
# "Map to individually accept…" right-click flow
# ---------------------------------------------------------------------------

def test_map_to_ia_promotes_this_image_only_other_unmatched_rows_untouched(
    controller, qapp, monkeypatch,
):
    """Right-click → "Map to individually accept…" creates the IA
    mapping AND IAs only the current image's row. Other images that
    happen to carry the same raw stay unmatched — the user can still
    accept them later via 'a' (which will pick up the mapping)."""
    from PyQt6.QtWidgets import QMessageBox
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    s = get_session_factory()()
    active, img1, img2 = (cm.get_item(i) for i in range(3))
    for img in (active, img1, img2):
        image_tag_repo.set_state(
            s, img.record_id, "score_9", STATE_UNMATCHED,
            raw_tag="score_9", confidence=0.9,
        )
    s.commit()
    s.close()

    _stub_target_name_dialog(monkeypatch, "Quality")
    # Hard-fail if any confirm dialog tries to fire — the menu must not
    # prompt the user about other images.
    def _boom(*a, **kw):
        raise AssertionError(
            "no confirm dialog expected — Map to IA is single-image only"
        )
    monkeypatch.setattr(QMessageBox, "question", _boom)

    ctrl._action_map_to_individually_accept(active, "score_9")
    qapp.processEvents()

    s = get_session_factory()()
    # Mapping + IA user_tag created.
    ut = user_tag_repo.get_by_name(s, "Quality")
    assert ut is not None and ut.tier == "individually_accepted"
    assert s.query(AutotagMapping).filter(
        AutotagMapping.raw_tag == "score_9",
    ).count() == 1
    # Active image: IA at the mapped canonical name.
    active_row = image_tag_repo.get_row_by_name(
        s, active.record_id, "Quality",
    )
    assert active_row is not None
    assert active_row.state == STATE_INDIV_ACCEPTED
    assert active_row.user_tag_id == ut.id
    # Other images: still unmatched (mapping registered for later 'a').
    for img in (img1, img2):
        row = image_tag_repo.get_row_by_name(s, img.record_id, "score_9")
        assert row is not None
        assert row.state == STATE_UNMATCHED, (
            f"img {img.record_id}: must stay unmatched, got {row.state}"
        )
    s.close()


def test_map_to_ia_mapping_lets_subsequent_a_key_pick_up_canonical(
    controller, qapp, monkeypatch,
):
    """Follow-up to the single-image-only behavior: after Map-to-IA on
    one image creates a mapping, hitting 'a' on a different image
    carrying the same raw applies the mapping automatically."""
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    s = get_session_factory()()
    active, img1 = (cm.get_item(i) for i in range(2))
    for img in (active, img1):
        image_tag_repo.set_state(
            s, img.record_id, "score_9", STATE_UNMATCHED,
            raw_tag="score_9", confidence=0.9,
        )
    s.commit()
    s.close()

    _stub_target_name_dialog(monkeypatch, "Quality")
    ctrl._action_map_to_individually_accept(active, "score_9")
    qapp.processEvents()

    # Now hit 'a' on img1. The mapping created above should fire and
    # the row should land at IA with "Quality" as the canonical name.
    ctrl._primary_index = 1
    ctrl._action_individually_accept(img1, "score_9")
    qapp.processEvents()

    s = get_session_factory()()
    row = image_tag_repo.get_row_by_name(s, img1.record_id, "Quality")
    assert row is not None
    assert row.state == STATE_INDIV_ACCEPTED
    ut = user_tag_repo.get_by_name(s, "Quality")
    assert row.user_tag_id == ut.id
    s.close()


def test_map_to_ia_canonical_appears_in_autocomplete(controller, qapp, monkeypatch):
    """Regression: creating a new IA mapping via the menu must push
    the new canonical into the tag-entry autocomplete immediately
    (so the user can type the normalized name on another image
    without restarting the app)."""
    ctrl, cm, view = controller
    from src.db.engine import get_session_factory
    s = get_session_factory()()
    active = cm.get_item(0)
    image_tag_repo.set_state(
        s, active.record_id, "score_9", STATE_UNMATCHED,
        raw_tag="score_9", confidence=0.9,
    )
    s.commit()
    s.close()

    # Sanity: not in the autocomplete before the action.
    ctrl._invalidate_suggestion_cache()
    ctrl._refresh_completer_from_user_tags()
    completer_model = view.caption_pane._completer.model()
    initial = completer_model.stringList() if completer_model else []
    assert "Quality" not in initial

    _stub_target_name_dialog(monkeypatch, "Quality")
    ctrl._action_map_to_individually_accept(active, "score_9")
    qapp.processEvents()

    completer_model = view.caption_pane._completer.model()
    names = completer_model.stringList() if completer_model else []
    assert "Quality" in names, (
        f"newly-created IA canonical missing from autocomplete: {names}"
    )


def test_map_to_ia_refuses_existing_whitelist_name(
    controller, qapp, monkeypatch,
):
    """User types a name that's already on the whitelist → inline
    warning, no DB changes. (The autocomplete won't surface whitelist
    names; the user must deliberately type it.)"""
    from PyQt6.QtWidgets import QMessageBox
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    s = get_session_factory()()
    # Pre-seed "Quality" as a whitelist canonical.
    user_tag_repo.upsert(s, "Quality")  # default tier='whitelist'
    active = cm.get_item(0)
    image_tag_repo.set_state(
        s, active.record_id, "score_9", STATE_UNMATCHED,
        raw_tag="score_9", confidence=0.9,
    )
    s.commit()
    s.close()

    _stub_target_name_dialog(monkeypatch, "Quality")
    seen_warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "warning",
        lambda parent, title, text, *a, **kw:
            seen_warnings.append(text) or QMessageBox.StandardButton.Ok,
    )

    ctrl._action_map_to_individually_accept(active, "score_9")
    qapp.processEvents()

    assert any("whitelist" in w.lower() for w in seen_warnings)
    s = get_session_factory()()
    # Row stays unmatched, no IA mapping written.
    row = image_tag_repo.get_row_by_name(s, active.record_id, "score_9")
    assert row.state == STATE_UNMATCHED
    assert s.query(AutotagMapping).filter(
        AutotagMapping.raw_tag == "score_9",
    ).count() == 0
    s.close()
