"""Phase 6.x: dataset image counts shown in the harmonization tab."""
from pathlib import Path

from PIL import Image
from PyQt6.QtCore import Qt

from src.models.caption_item import CaptionItem
from src.models.image_collection import ImageCollectionModel
from src.models.settings import AppSettings
from src.controllers.settings_controller import SettingsController


def _make_item(tmp_path: Path, name: str, content: str) -> CaptionItem:
    img = tmp_path / f"{name}.png"
    Image.new("RGB", (4, 4)).save(img)
    (tmp_path / f"{name}.txt").write_text(content, encoding="utf-8")
    return CaptionItem(img, "sub")


def test_compute_dataset_counts(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(AppSettings, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(AppSettings, "SETTINGS_FILE", tmp_path / "config" / "settings.json")
    monkeypatch.setattr(AppSettings, "GEMINI_PROMPTS_DIR", tmp_path / "config" / "g")
    monkeypatch.setattr(AppSettings, "HF_PROMPTS_DIR", tmp_path / "config" / "h")
    AppSettings._instance = None
    settings = AppSettings.instance()

    items = [
        _make_item(tmp_path, "a", "cat, fluffy, A caption."),
        _make_item(tmp_path, "b", "cat, dog, A caption."),
        _make_item(tmp_path, "c", "dog, A caption."),
        _make_item(tmp_path, "d", "Cat, dog, A caption."),  # parsed as caption-only
    ]
    cm = ImageCollectionModel()
    cm.set_all_items({"sub": items})

    sc = SettingsController(settings, collection_model=cm)
    # 'cat' appears in items a, b → count 2. (item d parses as no-tag because
    # 'Cat' starts uppercase per the existing parser).
    # 'dog' appears in b and c → count 2.
    # 'unused' isn't on any item → 0.
    counts = sc._compute_dataset_counts({"cat", "dog", "unused"})
    assert counts == {"cat": 2, "dog": 2, "unused": 0}

    AppSettings._instance = None


def test_counts_case_insensitive_match(qapp, tmp_path, monkeypatch):
    """User-tag 'Cat' (DB casing) is matched case-insensitively against
    lowercase 'cat' on disk."""
    monkeypatch.setattr(AppSettings, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(AppSettings, "SETTINGS_FILE", tmp_path / "config" / "settings.json")
    monkeypatch.setattr(AppSettings, "GEMINI_PROMPTS_DIR", tmp_path / "config" / "g")
    monkeypatch.setattr(AppSettings, "HF_PROMPTS_DIR", tmp_path / "config" / "h")
    AppSettings._instance = None
    settings = AppSettings.instance()

    cm = ImageCollectionModel()
    cm.set_all_items({"sub": [
        _make_item(tmp_path, "a", "cat, A caption."),
        _make_item(tmp_path, "b", "cat, A caption."),
    ]})
    sc = SettingsController(settings, collection_model=cm)
    counts = sc._compute_dataset_counts({"Cat"})
    # Returns counts keyed by the user-tag canonical casing ("Cat"), but
    # matches the lowercase form on disk.
    assert counts == {"Cat": 2}
    AppSettings._instance = None


def test_no_double_count_when_tag_repeated_in_item(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(AppSettings, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(AppSettings, "SETTINGS_FILE", tmp_path / "config" / "settings.json")
    monkeypatch.setattr(AppSettings, "GEMINI_PROMPTS_DIR", tmp_path / "config" / "g")
    monkeypatch.setattr(AppSettings, "HF_PROMPTS_DIR", tmp_path / "config" / "h")
    AppSettings._instance = None
    settings = AppSettings.instance()

    item = _make_item(tmp_path, "a", "cat, cat, A caption.")
    cm = ImageCollectionModel()
    cm.set_all_items({"sub": [item]})
    sc = SettingsController(settings, collection_model=cm)
    counts = sc._compute_dataset_counts({"cat"})
    assert counts == {"cat": 1}
    AppSettings._instance = None


def test_empty_when_no_collection(qapp):
    sc = SettingsController(AppSettings(), collection_model=None)
    assert sc._compute_dataset_counts({"anything"}) == {}


def test_harmonization_tab_renders_counts(qapp):
    """End-to-end view test: counts show in column 1."""
    from src.views.settings_harmonization_tab import (
        HarmonizationTab, ROLE_USER_TAG,
    )
    tab = HarmonizationTab()
    tab.set_data(
        {"cat": [(1, "cute_cat"), (2, "kitty")], "dog": [], "rare": []},
        counts={"cat": 5, "dog": 2, "rare": 0},
    )
    # Find the "cat" row.
    rows: dict[str, str] = {}
    for i in range(tab.tree.topLevelItemCount()):
        item = tab.tree.topLevelItem(i)
        name = item.data(0, ROLE_USER_TAG)
        rows[name] = item.text(1)
    assert rows["cat"] == "5"
    assert rows["dog"] == "2"
    assert rows["rare"] == ""  # zero suppressed


def test_harmonization_tab_column_widths(qapp):
    from src.views.settings_harmonization_tab import HarmonizationTab
    tab = HarmonizationTab()
    # User-tag column wide enough that 30-char tag names don't clip.
    assert tab.tree.columnWidth(0) >= 200
