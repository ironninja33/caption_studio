"""T2-D: multi-select common/majority/minority partition + apply/remove."""
import pytest
from PIL import Image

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

    # 4 images, with the following tag distribution:
    # everywhere: 'shared'  → common
    # on 3 of 4:  'mostly'  → majority (75%)
    # on 1 of 4:  'rare'    → minority (25%)
    plan = [
        ["shared", "mostly", "rare"],     # img0
        ["shared", "mostly"],             # img1
        ["shared", "mostly"],             # img2
        ["shared"],                       # img3
    ]
    data = tmp_path / "data"
    sub = data / "sub"
    sub.mkdir(parents=True)
    for i, tags in enumerate(plan):
        Image.new("RGB", (8, 8), (i * 30, 100, 200)).save(sub / f"img{i}.png")
        (sub / f"img{i}.txt").write_text(
            ", ".join(tags) + ", A caption.", encoding="utf-8",
        )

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

    yield ctrl, cm
    AppSettings._instance = None
    db_engine.reset_for_tests()


def test_partition_common_majority_minority(controller, qapp):
    ctrl, cm = controller
    ctrl.on_selection_changed([0, 1, 2, 3])
    qapp.processEvents()
    items = ctrl._get_selected_items()
    common, majority, minority, n = ctrl._compute_tag_sections(items)
    assert n == 4
    assert common == ["shared"]
    assert [t for t, _ in majority] == ["mostly"]
    assert majority[0][1] == 3
    assert [t for t, _ in minority] == ["rare"]
    assert minority[0][1] == 1


def test_apply_majority_to_remaining_adds_tag_to_missing_items(controller, qapp):
    ctrl, cm = controller
    ctrl.on_selection_changed([0, 1, 2, 3])
    qapp.processEvents()
    # img3 doesn't have 'mostly'; apply should add it.
    ctrl.on_apply_majority_to_remaining("mostly")
    qapp.processEvents()
    items = cm.get_all_items_flat()
    for it in items:
        assert "mostly" in [t.lower() for t in it.tags]


def test_remove_minority_from_all_strips_only_holders(controller, qapp):
    ctrl, cm = controller
    ctrl.on_selection_changed([0, 1, 2, 3])
    qapp.processEvents()
    items = cm.get_all_items_flat()
    # Pre-condition: only img0 has 'rare'.
    assert sum(1 for it in items if "rare" in [t.lower() for t in it.tags]) == 1
    ctrl.on_remove_minority_from_all("rare")
    qapp.processEvents()
    # Post: nobody has 'rare'.
    assert all("rare" not in [t.lower() for t in it.tags] for it in items)


def test_single_select_does_not_partition(controller, qapp):
    """In single-select mode, set_tags should be used (not set_tags_multi).
    Calling the partition handler in single-select must no-op."""
    ctrl, cm = controller
    ctrl.on_selection_changed([0])
    qapp.processEvents()
    ctrl.on_apply_majority_to_remaining("anything")  # should not raise
    ctrl.on_remove_minority_from_all("anything")     # should not raise
