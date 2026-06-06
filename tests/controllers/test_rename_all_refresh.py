"""rename_all flows refresh thumbnail previews for ALL displayed items
that changed AND preserve _autotag_tags confidence (the bulk `tags`
setter would wipe it)."""
import pytest
from PIL import Image
from sqlalchemy import select

from src.models.settings import AppSettings
from src.repositories import image_tag_repo
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.tag_vocabulary import TagVocabulary
from src.views.manual.manual_view import ManualCaptionerView
from src.views.manual.thumbnail_delegate import PreviewRole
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
    for i in range(3):
        Image.new("RGB", (8, 8), (i * 30, 100, 200)).save(sub / f"img{i}.png")
        (sub / f"img{i}.txt").write_text("apple, banana", encoding="utf-8")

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
    yield ctrl, cm, view
    AppSettings._instance = None
    db_engine.reset_for_tests()


def test_rename_all_updates_user_tags_for_every_loaded_item(controller, qapp):
    ctrl, cm, _ = controller
    ctrl.on_tag_rename_all("apple", "cherry")
    qapp.processEvents()
    for it in cm.get_all_items_flat():
        assert "cherry" in [t.lower() for t in it.user_tags]
        assert "apple" not in [t.lower() for t in it.user_tags]


def test_rename_all_refreshes_thumbnail_previews(controller, qapp):
    ctrl, cm, view = controller
    ctrl.on_tag_rename_all("apple", "cherry")
    qapp.processEvents()
    # Every displayed thumbnail row's PreviewRole reflects the rename.
    model = view.thumbnail_pane._model
    for i in range(model.rowCount()):
        preview = model._items[i][PreviewRole]
        assert "cherry" in preview.lower()
        assert "apple" not in preview.lower()


def test_rename_all_preserves_autotag_confidence(controller, qapp):
    """The rename_all path uses rename_tag_by_name (per-TagInstance),
    which preserves state and confidence on rows that aren't being
    renamed — even though the bulk `tags` setter would wipe them."""
    ctrl, cm, _ = controller
    item = cm.get_all_items_flat()[0]
    # Add an unrelated matched autotag with confidence.
    item.replace_autotag_section(
        matched_with_conf=[("watermelon", 0.93)],
        unmatched_with_conf=[],
    )
    assert any(n == "watermelon" and c == 0.93 for n, c in item.autotag_tags)

    ctrl.on_tag_rename_all("apple", "cherry")
    qapp.processEvents()
    # watermelon still a matched autotag with the same confidence.
    assert any(
        n == "watermelon" and c == 0.93 for n, c in item.autotag_tags
    ), f"autotag_tags after rename: {item.autotag_tags}"
    # And the renamed tag is a manual row (the .txt token).
    assert "cherry" in [t.lower() for t in item.user_tags]


def test_rename_all_renames_in_autotag_list_too(controller, qapp):
    """If the renamed tag is currently a whitelist row, the rename
    should apply there too — confidence preserved."""
    ctrl, cm, _ = controller
    item = cm.get_all_items_flat()[0]
    # Wipe the writeable list and re-seed: 'banana' as manual, then
    # 'apple' as a whitelist (via replace_autotag_section).
    item.tags = ["banana"]
    item.replace_autotag_section(
        matched_with_conf=[("apple", 0.95)],
        unmatched_with_conf=[],
    )
    ctrl.on_tag_rename_all("apple", "cherry")
    qapp.processEvents()
    # 'apple' replaced by 'cherry' in autotag_tags, conf preserved.
    auto = item.autotag_tags
    assert any(n == "cherry" and c == 0.95 for n, c in auto), \
        f"autotag_tags after rename: {auto}"
    assert not any(n == "apple" for n, _ in auto)


def test_rename_all_does_not_open_one_session_per_item(controller, qapp,
                                                      monkeypatch):
    """Regression: the previous implementation let every per-item
    `_serialize_and_save` emit `.changed`, triggering `_sync_item_to_db`
    which opened a fresh DB session. On a 9k-item dataset that's 9k
    session opens on the UI thread and the app appears to hang.

    The fix blocks signals during the rename loop and batches the
    reconciles into a single session in `on_tag_rename_all`. This test
    counts session opens during the rename and asserts the count stays
    O(1) regardless of how many items the rename touches."""
    ctrl, cm, _ = controller
    # Confirm we actually have multiple touchable items so the assertion
    # is meaningful.
    assert len(cm.get_all_items_flat()) >= 3

    opens = {"n": 0}
    original = ctrl._open_db_session
    def counting_open():
        opens["n"] += 1
        return original()
    monkeypatch.setattr(ctrl, "_open_db_session", counting_open)

    ctrl.on_tag_rename_all("apple", "cherry")
    qapp.processEvents()

    # `on_tag_rename_all` opens one session for the batched reconcile +
    # repo merges. `promote_raw_across_dataset` opens one more session.
    # Anything beyond ~a small constant means the per-item cascade is
    # back — the bug is the count scaling with N items.
    assert opens["n"] <= 8, (
        f"session opens={opens['n']} — the per-item .changed cascade "
        "is firing again; this scales with the dataset size and hangs "
        "the UI on large loads. (The bound is a small constant: the "
        "rename's batched reconcile + promote + completer refresh + "
        "previously-IA raws fetch each open one session.)"
    )


# ---------------------------------------------------------------------------
# IA-tier rename-all integration (Phase 4 of the IA-mapping feature).
# Heavy testing of the underlying merge_into / tier rules lives in
# tests/repositories/test_repositories.py. These tests pin the end-to-end
# rename-all flow against IA tiers.
# ---------------------------------------------------------------------------

def test_rename_all_on_ia_canonical_preserves_tier_and_keeps_mapping(
    controller, qapp,
):
    """End-to-end: rename an IA canonical 'norm1' → 'Renamed'. The
    user_tag row keeps tier=IA, the autotag_mapping that pointed at
    norm1 now resolves to 'Renamed' (same FK, new name), and every
    image_tag row carries the new tag_text and state=IA."""
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    from src.repositories import (
        autotag_mapping_repo, user_tag_repo,
    )
    from src.repositories.image_tag_repo import STATE_INDIV_ACCEPTED
    from src.db.schema import AutotagMapping

    s = get_session_factory()()
    ut = user_tag_repo.upsert(s, "norm1", tier="individually_accepted")
    autotag_mapping_repo.upsert(
        s, raw_tag="raw1", user_tag=ut, source_model_id=None,
    )
    # Put the IA canonical on every loaded image's .txt + as an IA row.
    for item in cm.get_all_items_flat():
        image_tag_repo.set_state(
            s, item.record_id, "norm1", STATE_INDIV_ACCEPTED,
            raw_tag="raw1", user_tag_id=ut.id, confidence=0.6,
        )
    s.commit()
    s.close()
    # Resync items so in-memory matches DB.
    s = get_session_factory()()
    for item in cm.get_all_items_flat():
        item.sync_from_db(s)
    s.close()

    ctrl.on_tag_rename_all("norm1", "Renamed")
    qapp.processEvents()

    s = get_session_factory()()
    # Old user_tag gone, renamed in place at same tier.
    assert user_tag_repo.get_by_name(s, "norm1") is None
    survivor = user_tag_repo.get_by_name(s, "Renamed")
    assert survivor is not None
    assert survivor.tier == "individually_accepted"
    # Mapping survives — same row id, raw_tag unchanged, now resolves to
    # the renamed canonical.
    mappings = list(s.query(AutotagMapping).filter(
        AutotagMapping.raw_tag == "raw1",
    ))
    assert len(mappings) == 1
    assert mappings[0].user_tag_id == survivor.id
    # Every image_tag row reflects the new name + still IA.
    for item in cm.get_all_items_flat():
        row = image_tag_repo.get_row_by_name(
            s, item.record_id, "Renamed",
        )
        assert row is not None
        assert row.state == STATE_INDIV_ACCEPTED
    s.close()


def test_rename_all_merging_two_ia_canonicals_consolidates_mappings(
    controller, qapp,
):
    """The 'raw1 → norm1, raw2 → norm2, rename norm1 → norm2' scenario:
    after rename both raws point at the surviving IA canonical, and
    every previously-norm1 image_tag row now has tag_text=norm2 and
    user_tag_id pointing at the survivor."""
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    from src.repositories import autotag_mapping_repo, user_tag_repo
    from src.repositories.image_tag_repo import STATE_INDIV_ACCEPTED
    from src.db.schema import AutotagMapping

    s = get_session_factory()()
    ut1 = user_tag_repo.upsert(s, "norm1", tier="individually_accepted")
    ut2 = user_tag_repo.upsert(s, "norm2", tier="individually_accepted")
    autotag_mapping_repo.upsert(
        s, raw_tag="raw1", user_tag=ut1, source_model_id=None,
    )
    autotag_mapping_repo.upsert(
        s, raw_tag="raw2", user_tag=ut2, source_model_id=None,
    )
    items = cm.get_all_items_flat()
    image_tag_repo.set_state(
        s, items[0].record_id, "norm1", STATE_INDIV_ACCEPTED,
        raw_tag="raw1", user_tag_id=ut1.id,
    )
    image_tag_repo.set_state(
        s, items[1].record_id, "norm2", STATE_INDIV_ACCEPTED,
        raw_tag="raw2", user_tag_id=ut2.id,
    )
    s.commit()
    s.close()
    s = get_session_factory()()
    for item in items:
        item.sync_from_db(s)
    s.close()

    ctrl.on_tag_rename_all("norm1", "norm2")
    qapp.processEvents()

    s = get_session_factory()()
    # Only norm2 survives at IA tier.
    assert user_tag_repo.get_by_name(s, "norm1") is None
    survivor = user_tag_repo.get_by_name(s, "norm2")
    assert survivor.tier == "individually_accepted"
    # Both raws map to the survivor. `on_tag_rename_all` also writes a
    # forward-compat `(raw="norm1", user_tag=survivor)` mapping as a
    # side-effect of the rename (the existing "if the old canonical is
    # ever emitted as a raw, route it to the new name" hook). That's
    # innocuous — verify the two original raws are present without
    # insisting on exact equality.
    raws = set(s.execute(
        select(AutotagMapping.raw_tag).where(
            AutotagMapping.user_tag_id == survivor.id,
        )
    ).scalars())
    assert "raw1" in raws and "raw2" in raws
    s.close()


def test_rename_all_whitelist_into_ia_raises_and_keeps_data_intact(
    controller, qapp, monkeypatch,
):
    """The demote-via-rename guard from user_tag_repo bubbles up through
    on_tag_rename_all. Verify nothing changed in the DB on the raise."""
    ctrl, cm, _ = controller
    from src.db.engine import get_session_factory
    from src.repositories import user_tag_repo
    from src.repositories.user_tag_repo import TierError

    s = get_session_factory()()
    user_tag_repo.upsert(s, "wl_name")  # whitelist
    user_tag_repo.upsert(s, "ia_name", tier="individually_accepted")
    s.commit()
    s.close()

    raised = []
    original = ctrl.on_tag_rename_all
    def wrapper(*a, **kw):
        try:
            return original(*a, **kw)
        except TierError as e:
            raised.append(e)
    monkeypatch.setattr(ctrl, "on_tag_rename_all", wrapper)

    ctrl.on_tag_rename_all("wl_name", "ia_name")
    qapp.processEvents()

    assert raised, "TierError should have surfaced"
    s = get_session_factory()()
    # Both rows still present.
    assert user_tag_repo.get_by_name(s, "wl_name") is not None
    assert user_tag_repo.get_by_name(s, "ia_name") is not None
    s.close()
