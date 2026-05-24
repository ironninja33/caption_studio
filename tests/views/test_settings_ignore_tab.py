"""IgnoreListTab rendering + add/remove signal tests."""
from unittest.mock import patch

from PyQt6.QtWidgets import QMessageBox

from src.views.settings_ignore_tab import IgnoreListTab


def test_set_entries_populates_table(qapp):
    tab = IgnoreListTab()
    tab.set_entries(["aesthetic", "score_9_up", "1girl"])
    assert tab.table.rowCount() == 3


def test_add_button_emits_with_text(qapp):
    tab = IgnoreListTab()
    captured: list = []
    tab.add_requested.connect(captured.append)
    tab.add_edit.setText("noisy_tag")
    tab.add_btn.click()
    assert captured == ["noisy_tag"]
    # Edit is cleared.
    assert tab.add_edit.text() == ""


def test_add_button_ignores_empty(qapp):
    tab = IgnoreListTab()
    captured: list = []
    tab.add_requested.connect(captured.append)
    tab.add_edit.setText("   ")
    tab.add_btn.click()
    assert captured == []


def test_remove_emits_selected_after_confirmation(qapp, monkeypatch):
    tab = IgnoreListTab()
    tab.set_entries(["aesthetic", "score_9_up", "1girl"])
    tab.table.selectRow(1)
    monkeypatch.setattr(
        QMessageBox, "question",
        lambda *a, **k: QMessageBox.StandardButton.Yes,
    )
    captured: list = []
    tab.remove_requested.connect(lambda names: captured.extend(names))
    tab.remove_btn.click()
    # Row 1 by default after set_entries is one of the three; selecting
    # by row index works.
    assert len(captured) == 1


def test_remove_does_nothing_on_cancel(qapp, monkeypatch):
    tab = IgnoreListTab()
    tab.set_entries(["a", "b"])
    tab.table.selectRow(0)
    monkeypatch.setattr(
        QMessageBox, "question",
        lambda *a, **k: QMessageBox.StandardButton.No,
    )
    captured: list = []
    tab.remove_requested.connect(lambda names: captured.extend(names))
    tab.remove_btn.click()
    assert captured == []
