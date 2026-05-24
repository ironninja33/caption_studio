"""Tag harmonization settings tab.

Two sections:

- "Add new tags from directory" — repeatable; each scan populates user_tag.
  A "Recent scans" list shows directories scanned during the current dialog
  session (cleared when the dialog is closed and reopened).
- Harmonization table: two columns (user tag, mapped raw tags). Right-click
  on a user tag → "Add auto-tag…". Right-click on a mapping row → delete.

The tab owns no DB session — the controller wires `set_data` (read) and
`add_mapping_requested` / `delete_mapping_requested` / `scan_requested`
(write) signals.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFileDialog,
    QListWidget, QListWidgetItem, QInputDialog, QMenu, QLineEdit,
    QProgressBar, QTreeWidget, QTreeWidgetItem, QAbstractItemView,
    QColorDialog,
)


# Item data role identifying a mapping row (vs a user-tag header row).
ROLE_USER_TAG = Qt.ItemDataRole.UserRole + 1
ROLE_MAPPING_ID = Qt.ItemDataRole.UserRole + 2


class HarmonizationTab(QWidget):
    scan_requested = pyqtSignal(Path)
    add_mapping_requested = pyqtSignal(str, str)    # user_tag_name, raw_tag
    delete_mapping_requested = pyqtSignal(int)       # mapping_id
    rename_user_tag_requested = pyqtSignal(str, str)  # old_name, new_name
    refresh_requested = pyqtSignal()
    highlight_color_changed = pyqtSignal(str)         # hex string
    captioned_color_changed = pyqtSignal(str)         # hex string

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        # -- Scan controls --
        scan_row = QHBoxLayout()
        self.scan_btn = QPushButton("Add new tags from directory…")
        self.scan_btn.clicked.connect(self._on_scan_clicked)
        scan_row.addWidget(self.scan_btn)
        self.scan_status = QLabel("")
        self.scan_status.setStyleSheet("color: gray;")
        scan_row.addWidget(self.scan_status, stretch=1)
        layout.addLayout(scan_row)

        self.scan_progress = QProgressBar()
        self.scan_progress.hide()
        layout.addWidget(self.scan_progress)

        layout.addWidget(QLabel("Recent scans (this session):"))
        self.recent_scans = QListWidget()
        self.recent_scans.setMaximumHeight(80)
        layout.addWidget(self.recent_scans)

        # -- Highlight-color picker ---------------------------------------
        color_row = QHBoxLayout()
        color_row.addWidget(QLabel("Unmatched highlight color:"))
        self._color_hex = "#B71C1C"
        self.color_swatch = QPushButton()
        self.color_swatch.setFixedWidth(50)
        self.color_swatch.setToolTip(
            "Color used for unmatched-autotag rows in the tag list, the "
            "asterisk on thumbnails that have unmatched tags, and the "
            "subdirectory list when a subdir contains them."
        )
        self.color_swatch.clicked.connect(self._on_pick_color)
        color_row.addWidget(self.color_swatch)

        color_row.addSpacing(20)
        color_row.addWidget(QLabel("Captioned subdir color:"))
        self._captioned_hex = "#2E7D32"
        self.captioned_swatch = QPushButton()
        self.captioned_swatch.setFixedWidth(50)
        self.captioned_swatch.setToolTip(
            "Color used in the bulk captioner's left pane to mark "
            "subdirectories whose images are all captioned."
        )
        self.captioned_swatch.clicked.connect(self._on_pick_captioned_color)
        color_row.addWidget(self.captioned_swatch)
        color_row.addStretch()
        layout.addLayout(color_row)
        self._apply_swatch_style()
        self._apply_captioned_swatch_style()

        # -- Filter --
        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Filter:"))
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Type to filter user tags…")
        self.filter_edit.textChanged.connect(self._apply_filter)
        filter_row.addWidget(self.filter_edit)
        layout.addLayout(filter_row)

        # -- Harmonization tree --
        layout.addWidget(QLabel("Harmonization table:"))
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["User tag", "In dataset", "Mapped raw tag"])
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._show_context_menu)
        # Column sizing: user-tag column wide enough that long tag names
        # aren't clipped; count column compact; raw-tag column takes the
        # rest of the width.
        from PyQt6.QtWidgets import QHeaderView
        header = self.tree.header()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header.setStretchLastSection(True)
        self.tree.setColumnWidth(0, 280)
        self.tree.setColumnWidth(1, 90)
        layout.addWidget(self.tree, stretch=1)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_data(
        self,
        mappings_by_user_tag: dict[str, list[tuple[int, str]]],
        counts: dict[str, int] | None = None,
    ):
        """`mappings_by_user_tag` maps user_tag.name -> list of (mapping_id, raw_tag).
        `counts` maps user_tag.name -> number of images in the currently
        loaded dataset that carry that tag (case-insensitive). User tags with
        NO mappings and zero images still appear."""
        counts = counts or {}
        self.tree.clear()
        for name in sorted(mappings_by_user_tag.keys(), key=str.lower):
            mappings = mappings_by_user_tag[name]
            count = counts.get(name, 0)
            count_text = str(count) if count else ""
            top = QTreeWidgetItem([name, count_text, ""])
            top.setData(0, ROLE_USER_TAG, name)
            # Right-align the count column.
            top.setTextAlignment(1, Qt.AlignmentFlag.AlignRight
                                 | Qt.AlignmentFlag.AlignVCenter)
            for mid, raw in sorted(mappings, key=lambda x: x[1].lower()):
                child = QTreeWidgetItem(["", "", raw])
                child.setData(0, ROLE_USER_TAG, name)
                child.setData(0, ROLE_MAPPING_ID, mid)
                top.addChild(child)
            self.tree.addTopLevelItem(top)
        self._apply_filter(self.filter_edit.text())

    def set_scan_status(self, text: str, kind: str = "info"):
        self.scan_status.setText(text)
        if kind == "ok":
            self.scan_status.setStyleSheet("color: green;")
        elif kind == "error":
            self.scan_status.setStyleSheet("color: red;")
        else:
            self.scan_status.setStyleSheet("color: gray;")

    def set_scan_progress(self, current: int, total: int):
        if total <= 0:
            self.scan_progress.setRange(0, 0)
        else:
            self.scan_progress.setRange(0, total)
            self.scan_progress.setValue(current)
        self.scan_progress.show()

    def hide_scan_progress(self):
        self.scan_progress.hide()

    def add_recent_scan(self, path: Path, summary: str):
        item = QListWidgetItem(f"{path}  —  {summary}")
        self.recent_scans.insertItem(0, item)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_scan_clicked(self):
        chosen = QFileDialog.getExistingDirectory(self, "Choose directory to scan")
        if chosen:
            self.scan_requested.emit(Path(chosen))

    def _show_context_menu(self, pos):
        item = self.tree.itemAt(pos)
        if item is None:
            return
        menu = QMenu(self)
        mapping_id = item.data(0, ROLE_MAPPING_ID)
        user_tag = item.data(0, ROLE_USER_TAG)
        if mapping_id is not None:
            delete_action = menu.addAction("Delete mapping")
            action = menu.exec(self.tree.mapToGlobal(pos))
            if action == delete_action:
                self.delete_mapping_requested.emit(int(mapping_id))
        elif user_tag is not None:
            add_action = menu.addAction(f"Add auto-tag to “{user_tag}”…")
            rename_action = menu.addAction(f"Rename user tag “{user_tag}”…")
            action = menu.exec(self.tree.mapToGlobal(pos))
            if action == add_action:
                raw, ok = QInputDialog.getText(
                    self, "Add auto-tag", f"Raw tag to map to “{user_tag}”:",
                )
                if ok and raw.strip():
                    self.add_mapping_requested.emit(user_tag, raw.strip())
            elif action == rename_action:
                new_name, ok = QInputDialog.getText(
                    self, "Rename user tag",
                    f"Rename “{user_tag}” to:", text=user_tag,
                )
                new_name = (new_name or "").strip()
                if ok and new_name and new_name != user_tag:
                    self.rename_user_tag_requested.emit(user_tag, new_name)

    def _apply_filter(self, text: str):
        needle = text.strip().lower()
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            name = (top.data(0, ROLE_USER_TAG) or "").lower()
            visible = (not needle) or (needle in name)
            top.setHidden(not visible)

    # -- Highlight color picker --
    def set_highlight_color(self, hex_color: str):
        self._color_hex = hex_color
        self._apply_swatch_style()

    def _apply_swatch_style(self):
        # Pick contrasting text so the hex code stays legible on the swatch.
        c = QColor(self._color_hex)
        if not c.isValid():
            c = QColor("#B71C1C")
        text_color = "#FFFFFF" if c.lightnessF() < 0.5 else "#000000"
        self.color_swatch.setText(self._color_hex)
        self.color_swatch.setStyleSheet(
            f"background-color: {self._color_hex}; color: {text_color};"
        )

    def _on_pick_color(self):
        initial = QColor(self._color_hex)
        if not initial.isValid():
            initial = QColor("#B71C1C")
        chosen = QColorDialog.getColor(
            initial, self, "Choose unmatched-tag highlight color",
        )
        if chosen.isValid():
            self._color_hex = chosen.name()
            self._apply_swatch_style()
            self.highlight_color_changed.emit(self._color_hex)

    # -- Captioned color (mirror of unmatched picker) --
    def set_captioned_color(self, hex_color: str):
        self._captioned_hex = hex_color
        self._apply_captioned_swatch_style()

    def _apply_captioned_swatch_style(self):
        c = QColor(self._captioned_hex)
        if not c.isValid():
            c = QColor("#2E7D32")
        text_color = "#FFFFFF" if c.lightnessF() < 0.5 else "#000000"
        self.captioned_swatch.setText(self._captioned_hex)
        self.captioned_swatch.setStyleSheet(
            f"background-color: {self._captioned_hex}; color: {text_color};"
        )

    def _on_pick_captioned_color(self):
        initial = QColor(self._captioned_hex)
        if not initial.isValid():
            initial = QColor("#2E7D32")
        chosen = QColorDialog.getColor(
            initial, self, "Choose captioned-subdir color",
        )
        if chosen.isValid():
            self._captioned_hex = chosen.name()
            self._apply_captioned_swatch_style()
            self.captioned_color_changed.emit(self._captioned_hex)
