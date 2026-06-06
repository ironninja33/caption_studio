"""Dataset-wide unmatched-tag triage dialog (§7.12 cleanup).

One row per distinct unmatched raw tag in the currently-loaded dataset
plus a single **primary action** button per row that runs the most
likely next step:
  - "Map to '<suggested>'" when a fuzzy suggestion is available
  - "Add to whitelist" otherwise

A small right-click menu covers the secondary actions (Blacklist /
Map to whitelist… / View images / Refresh). This replaces the
five-button-per-row salad from before.
"""
from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView, QDialog, QHBoxLayout, QHeaderView, QInputDialog,
    QLabel, QMenu, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
    QWidget,
)


# Column indices.
COL_RAW = 0
COL_COUNT = 1
COL_AVG_CONF = 2
COL_MODEL = 3
COL_SUGGESTION = 4
COL_ACTION = 5


class UnmatchedDashboardDialog(QDialog):
    refresh_requested = pyqtSignal()
    # Primary action when no suggestion present.
    add_to_whitelist_requested = pyqtSignal(str)              # raw
    # Primary action when a fuzzy suggestion is present.
    map_to_suggestion_requested = pyqtSignal(str, str)        # raw, suggested
    # Secondary actions (right-click menu).
    map_to_whitelist_requested = pyqtSignal(str, str)         # raw, chosen
    blacklist_requested = pyqtSignal(str)                     # raw
    delete_all_requested = pyqtSignal(str)                    # raw

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Unmatched tags — current dataset")
        self.setModal(False)
        self.resize(900, 600)
        self._user_tag_names: list[str] = []
        self._init_ui()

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

        # Table — single primary-action button per row + right-click menu.
        self.table = QTableWidget()
        self.table.setColumnCount(6)
        self.table.setHorizontalHeaderLabels([
            "Raw tag", "Count", "Max conf", "Model",
            "Suggestion", "Action",
        ])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSortingEnabled(True)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._on_context_menu)
        h = self.table.horizontalHeader()
        h.setSectionResizeMode(COL_RAW, QHeaderView.ResizeMode.Stretch)
        for i in (COL_COUNT, COL_AVG_CONF, COL_MODEL):
            h.setSectionResizeMode(i, QHeaderView.ResizeMode.ResizeToContents)
        h.setSectionResizeMode(COL_SUGGESTION, QHeaderView.ResizeMode.Stretch)
        h.setSectionResizeMode(COL_ACTION, QHeaderView.ResizeMode.ResizeToContents)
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
        rows: list,
        suggestions: dict[str, tuple[str, float] | None],
        user_tag_names: list[str],
        model_label_for_id: dict[int, str] | None = None,
    ):
        labels = model_label_for_id or {}
        self._user_tag_names = list(user_tag_names)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            self._populate_row(
                r, row, suggestions.get(row.raw_tag.lower()), labels,
            )
        self.table.setSortingEnabled(True)
        n = len(rows)
        self.status_label.setText(
            f"{n} unmatched tag{'s' if n != 1 else ''}"
        )

    def _populate_row(self, r: int, row, suggestion, model_labels):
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

        # Max conf (use sum/count when sum is set; else max if available).
        conf = None
        if row.max_confidence is not None:
            conf = float(row.max_confidence)
        elif row.sum_confidence is not None and row.count:
            conf = float(row.sum_confidence) / row.count
        if conf is not None:
            conf_item = QTableWidgetItem(f"{conf:.2f}")
            conf_item.setData(Qt.ItemDataRole.UserRole, conf)
        else:
            conf_item = QTableWidgetItem("—")
        conf_item.setTextAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
        )
        self.table.setItem(r, COL_AVG_CONF, conf_item)

        # Model label.
        mid = getattr(row, "source_model_id", None)
        model_str = (
            model_labels.get(mid, f"model #{mid}") if mid is not None
            else "—"
        )
        self.table.setItem(r, COL_MODEL, QTableWidgetItem(model_str))

        # Suggestion text + primary action button.
        if suggestion is not None:
            sname, score = suggestion
            sugg_item = QTableWidgetItem(
                f"{sname}  ({int(round(score * 100))}%)"
            )
            sugg_item.setData(Qt.ItemDataRole.UserRole, sname)
            primary_label = f"Map to '{sname}'"
            primary_cb = (
                lambda _checked=False, raw=row.raw_tag, name=sname:
                self.map_to_suggestion_requested.emit(raw, name)
            )
        else:
            sugg_item = QTableWidgetItem("")
            primary_label = "Add to whitelist"
            primary_cb = (
                lambda _checked=False, raw=row.raw_tag:
                self.add_to_whitelist_requested.emit(raw)
            )
        self.table.setItem(r, COL_SUGGESTION, sugg_item)

        btn = QPushButton(primary_label)
        btn.clicked.connect(primary_cb)
        self.table.setCellWidget(r, COL_ACTION, btn)
        self.table.setRowHeight(r, btn.sizeHint().height() + 4)

    def _on_context_menu(self, pos):
        row = self.table.indexAt(pos).row()
        if row < 0:
            return
        raw_item = self.table.item(row, COL_RAW)
        if raw_item is None:
            return
        raw = raw_item.data(Qt.ItemDataRole.UserRole) or raw_item.text()

        menu = QMenu(self)
        map_act = menu.addAction("Map to whitelist…")
        blk_act = menu.addAction("Blacklist")
        del_act = menu.addAction("Delete from all images")
        menu.addSeparator()
        refresh_act = menu.addAction("Refresh")

        action = menu.exec(self.table.viewport().mapToGlobal(pos))
        if action == map_act:
            self._on_map_to_whitelist(raw)
        elif action == blk_act:
            self.blacklist_requested.emit(raw)
        elif action == del_act:
            self.delete_all_requested.emit(raw)
        elif action == refresh_act:
            self.refresh_requested.emit()

    def _on_map_to_whitelist(self, raw: str):
        chosen, ok = QInputDialog.getItem(
            self, "Map to whitelist",
            f"Map '{raw}' to which whitelist tag?",
            sorted(self._user_tag_names), 0, True,
        )
        if ok and chosen.strip():
            self.map_to_whitelist_requested.emit(raw, chosen.strip())
