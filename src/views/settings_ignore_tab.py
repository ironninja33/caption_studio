"""Settings → Tag Harmonization → Ignore list sub-tab.

Mirrors the right-click "Ignore raw tag forever" flow from the caption
pane: lists every entry in `autotag_ignore`, lets the user remove
entries (restore them to harmonization) and add new ones manually.

UI:
  - Top row: "Add raw tag…" line edit + Add button.
  - Table of currently-ignored raw tags (one column, sortable).
  - Bottom row: Remove-selected button.

The tab owns no DB state. Wiring goes through signals to
`SettingsController._wire_ignore_tab`.
"""
from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QLineEdit,
    QTableWidget, QTableWidgetItem, QAbstractItemView, QHeaderView,
    QMessageBox,
)


class IgnoreListTab(QWidget):
    add_requested = pyqtSignal(str)         # raw_tag
    remove_requested = pyqtSignal(list)     # list[str] of raw_tags

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        intro = QLabel(
            "Raw autotags listed here are dropped from the tagger pipeline "
            "<b>before harmonization</b> on every image — they neither "
            "become matched nor unmatched. Use this for noise tags "
            "(e.g. <code>score_9_up</code>, <code>1girl</code>) that you "
            "never want to see surfaced."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        add_row = QHBoxLayout()
        add_row.addWidget(QLabel("Add raw tag:"))
        self.add_edit = QLineEdit()
        self.add_edit.setPlaceholderText("e.g. score_9_up")
        self.add_edit.returnPressed.connect(self._emit_add)
        add_row.addWidget(self.add_edit, stretch=1)
        self.add_btn = QPushButton("Add")
        self.add_btn.clicked.connect(self._emit_add)
        add_row.addWidget(self.add_btn)
        layout.addLayout(add_row)

        self.table = QTableWidget()
        self.table.setColumnCount(1)
        self.table.setHorizontalHeaderLabels(["Raw tag"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSortingEnabled(True)
        self.table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch,
        )
        layout.addWidget(self.table, stretch=1)

        bottom = QHBoxLayout()
        bottom.addStretch()
        self.remove_btn = QPushButton("Remove selected")
        self.remove_btn.clicked.connect(self._emit_remove)
        bottom.addWidget(self.remove_btn)
        layout.addLayout(bottom)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_entries(self, raw_tags: list[str]):
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(raw_tags))
        for i, name in enumerate(raw_tags):
            it = QTableWidgetItem(name)
            self.table.setItem(i, 0, it)
        self.table.setSortingEnabled(True)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _emit_add(self):
        text = self.add_edit.text().strip()
        if not text:
            return
        self.add_requested.emit(text)
        self.add_edit.clear()

    def _emit_remove(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if not rows:
            return
        names = [self.table.item(r, 0).text() for r in rows
                 if self.table.item(r, 0) is not None]
        if not names:
            return
        reply = QMessageBox.question(
            self, "Remove ignored tags",
            f"Remove {len(names)} ignored tag(s)? Future tagger runs may "
            f"reintroduce them.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self.remove_requested.emit(names)
