"""Dataset-wide unmatched-tag triage dialog.

A modeless dialog launched from File → "Unmatched tags…". Shows one row
per distinct unmatched raw tag in the currently-loaded dataset, with
counts, average confidence, an optional fuzzy suggestion, and four
one-click actions per row:

  - Accept    → promote-as-is (normalize, create user_tag + mapping)
  - Map sugg. → accept the fuzzy suggestion (when present)
  - Ignore    → add to global autotag_ignore + wipe across dataset
  - Delete    → wipe across dataset (no ignore — may come back next run)

UI is intentionally simple (QTableWidget) so users can sort by clicking
a column header.

The dialog owns no DB or controller state. Wiring goes through signals
to `UnmatchedDashboardController`, which calls into the existing
manual-controller verbs (`promote_raw_across_dataset`, ignore, etc.).
"""
from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QTableWidget,
    QTableWidgetItem, QAbstractItemView, QHeaderView, QInputDialog,
)


# Column indices.
COL_RAW = 0
COL_COUNT = 1
COL_AVG_CONF = 2
COL_SUGGESTION = 3
COL_ACTIONS = 4


class UnmatchedDashboardDialog(QDialog):
    refresh_requested = pyqtSignal()
    promote_requested = pyqtSignal(str)              # raw
    map_suggested_requested = pyqtSignal(str, str)   # raw, user_tag
    map_to_existing_requested = pyqtSignal(str, str) # raw, chosen_user_tag
    ignore_requested = pyqtSignal(str)               # raw
    delete_all_requested = pyqtSignal(str)           # raw

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Unmatched tags — current dataset")
        self.setModal(False)
        self.resize(900, 600)
        self._init_ui()
        # Held for the per-row Map-to-existing button.
        self._user_tag_names: list[str] = []

    def _init_ui(self):
        layout = QVBoxLayout(self)

        # Top bar
        top = QHBoxLayout()
        self.status_label = QLabel("0 unmatched tags")
        top.addWidget(self.status_label)
        top.addStretch()
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.refresh_requested.emit)
        top.addWidget(self.refresh_btn)
        layout.addLayout(top)

        # Table
        self.table = QTableWidget()
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(
            ["Raw tag", "Count", "Avg conf", "Suggestion", "Actions"]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSortingEnabled(True)
        h = self.table.horizontalHeader()
        h.setSectionResizeMode(COL_RAW, QHeaderView.ResizeMode.Stretch)
        h.setSectionResizeMode(COL_COUNT, QHeaderView.ResizeMode.ResizeToContents)
        h.setSectionResizeMode(COL_AVG_CONF, QHeaderView.ResizeMode.ResizeToContents)
        h.setSectionResizeMode(COL_SUGGESTION, QHeaderView.ResizeMode.Stretch)
        h.setSectionResizeMode(COL_ACTIONS, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.table, stretch=1)

        # Bottom
        bottom = QHBoxLayout()
        bottom.addStretch()
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        bottom.addWidget(close_btn)
        layout.addLayout(bottom)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_rows(
        self,
        rows: list,                              # list[UnmatchedAggregateRow]
        suggestions: dict[str, tuple[str, float] | None],
        user_tag_names: list[str],
    ):
        self._user_tag_names = list(user_tag_names)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            self._populate_row(r, row, suggestions.get(row.raw_tag.lower()))
        self.table.setSortingEnabled(True)
        n = len(rows)
        self.status_label.setText(
            f"{n} unmatched tag{'s' if n != 1 else ''}"
        )

    def _populate_row(self, r: int, row, suggestion):
        # Raw
        raw_item = QTableWidgetItem(row.raw_tag)
        raw_item.setData(Qt.ItemDataRole.UserRole, row.raw_tag)
        self.table.setItem(r, COL_RAW, raw_item)

        # Count
        cnt_item = QTableWidgetItem()
        cnt_item.setData(Qt.ItemDataRole.DisplayRole, int(row.count))
        cnt_item.setTextAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
        )
        self.table.setItem(r, COL_COUNT, cnt_item)

        # Avg conf
        if row.sum_confidence is not None and row.count:
            avg = row.sum_confidence / row.count
            conf_item = QTableWidgetItem(f"{avg:.2f}")
            conf_item.setData(Qt.ItemDataRole.UserRole, float(avg))
        else:
            conf_item = QTableWidgetItem("—")
        conf_item.setTextAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
        )
        self.table.setItem(r, COL_AVG_CONF, conf_item)

        # Suggestion
        if suggestion is not None:
            sname, score = suggestion
            sugg_item = QTableWidgetItem(
                f"{sname}  ({int(round(score * 100))}%)"
            )
            sugg_item.setData(Qt.ItemDataRole.UserRole, sname)
        else:
            sugg_item = QTableWidgetItem("")
        self.table.setItem(r, COL_SUGGESTION, sugg_item)

        # Actions cell (a cell widget with up to 5 small buttons).
        # All callbacks accept the QPushButton.clicked(bool) positional
        # arg as `_checked` and capture `raw`/`name` via default kwargs.
        actions = _ActionsCell(
            raw=row.raw_tag,
            suggestion_name=(suggestion[0] if suggestion else None),
            on_accept=lambda _checked=False, raw=row.raw_tag:
                self.promote_requested.emit(raw),
            on_map_sugg=(
                None if suggestion is None
                else (lambda _checked=False, raw=row.raw_tag, name=suggestion[0]:
                      self.map_suggested_requested.emit(raw, name))
            ),
            on_map_to=lambda _checked=False, raw=row.raw_tag:
                self._on_map_to_existing(raw),
            on_ignore=lambda _checked=False, raw=row.raw_tag:
                self.ignore_requested.emit(raw),
            on_delete=lambda _checked=False, raw=row.raw_tag:
                self.delete_all_requested.emit(raw),
        )
        self.table.setCellWidget(r, COL_ACTIONS, actions)
        self.table.setRowHeight(r, actions.sizeHint().height() + 4)

    def _on_map_to_existing(self, raw: str):
        if not self._user_tag_names:
            return
        chosen, ok = QInputDialog.getItem(
            self, "Map to existing user tag",
            f"Map '{raw}' to which user tag?",
            sorted(self._user_tag_names), 0, False,
        )
        if ok and chosen:
            self.map_to_existing_requested.emit(raw, chosen)


class _ActionsCell(__import__("PyQt6.QtWidgets", fromlist=["QWidget"]).QWidget):
    """Compact row of action buttons. Suggested-button is omitted when
    no fuzzy match is available so the row stays narrow."""

    def __init__(
        self,
        *,
        raw: str,
        suggestion_name: str | None,
        on_accept,
        on_map_sugg,
        on_map_to,
        on_ignore,
        on_delete,
    ):
        from PyQt6.QtWidgets import QHBoxLayout, QPushButton
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(4)

        accept = QPushButton("Accept")
        accept.setToolTip(
            f"Promote '{raw}' as-is: normalize → user_tag, create mapping, "
            "and apply across the loaded dataset."
        )
        accept.clicked.connect(on_accept)
        layout.addWidget(accept)

        if suggestion_name is not None and on_map_sugg is not None:
            map_sugg = QPushButton(f"Map → {suggestion_name}")
            map_sugg.setToolTip(
                f"Accept the fuzzy suggestion: map '{raw}' to "
                f"'{suggestion_name}' across the dataset."
            )
            map_sugg.clicked.connect(on_map_sugg)
            layout.addWidget(map_sugg)

        map_to = QPushButton("Map…")
        map_to.setToolTip("Map this raw to an existing user_tag of your choice.")
        map_to.clicked.connect(on_map_to)
        layout.addWidget(map_to)

        ignore = QPushButton("Ignore")
        ignore.setToolTip(
            "Globally ignore this raw tag — future tagger runs skip it."
        )
        ignore.clicked.connect(on_ignore)
        layout.addWidget(ignore)

        delete = QPushButton("Delete")
        delete.setToolTip(
            "Remove this raw's unmatched rows from every loaded image. "
            "Does not add to the ignore list — a future tagger run may "
            "reintroduce it."
        )
        delete.clicked.connect(on_delete)
        layout.addWidget(delete)
