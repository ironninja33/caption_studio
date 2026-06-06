"""Tag harmonization settings tab — full redesign per §7.8.

Removed (vs. legacy):
- "Add new tags from directory" button + recent-scan list (moved to
  File → Ingest existing dataset per §7.11.3).
- "Show only blocked" checkbox + passthrough-block submenu (concept gone).

Added:
- Per-state count columns: Manual / Whitelist / Accepted / Blocked.
- Multi-state filter dropdown.
- Individually-accepted color swatch.
- Suggestions panel (§7.8.1) with one-click promote / delete-from-whitelist.

The tab owns no DB session — the controller wires `set_data` (read)
and the state-action signals (write).
"""
from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QColorDialog, QDialog, QDialogButtonBox,
    QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QMenu,
    QPushButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)


# Item-data roles on the harmonization tree rows.
ROLE_USER_TAG = Qt.ItemDataRole.UserRole + 1
ROLE_MAPPING_ID = Qt.ItemDataRole.UserRole + 2
# Per-state counts for the four count columns; used by the state filter.
ROLE_COUNTS = Qt.ItemDataRole.UserRole + 3


_STATE_FILTER_KEYS = ("manual", "whitelist", "accepted", "blocked")


class HarmonizationTab(QWidget):
    add_mapping_requested = pyqtSignal(str, str)    # user_tag_name, raw_tag
    delete_mapping_requested = pyqtSignal(int)       # mapping_id
    rename_user_tag_requested = pyqtSignal(str, str)  # old_name, new_name
    refresh_requested = pyqtSignal()
    highlight_color_changed = pyqtSignal(str)
    captioned_color_changed = pyqtSignal(str)
    passthrough_block_color_changed = pyqtSignal(str)
    individually_accepted_color_changed = pyqtSignal(str)
    # Tag-state actions on the table — mirror the caption-pane action IDs.
    tag_action_requested = pyqtSignal(str, str)   # user_tag_name, action_id

    # Suggestions panel — one-click promote / delete-from-whitelist.
    promote_suggestion_requested = pyqtSignal(str)        # raw_key
    delete_from_whitelist_suggestion_requested = pyqtSignal(str)  # tag_text

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        # -- Color picker block ------------------------------------------
        color_row = QHBoxLayout()
        color_row.addWidget(QLabel("Unmatched highlight color:"))
        self._color_hex = "#B71C1C"
        self.color_swatch = QPushButton()
        self.color_swatch.setFixedWidth(50)
        self.color_swatch.setToolTip(
            "Color used for unmatched-autotag rows in the tag list, the "
            "asterisk on thumbnails with unmatched tags, and the "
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

        color_row.addSpacing(20)
        color_row.addWidget(QLabel("Individually-blocked color:"))
        self._passthrough_hex = "#F57C00"
        self.passthrough_swatch = QPushButton()
        self.passthrough_swatch.setFixedWidth(50)
        self.passthrough_swatch.setToolTip(
            "Color used in the caption pane for tags that are "
            "individually blocked on the current image — the autotagger "
            "produced them but the user has opted out per image."
        )
        self.passthrough_swatch.clicked.connect(self._on_pick_passthrough_color)
        color_row.addWidget(self.passthrough_swatch)

        color_row.addSpacing(20)
        color_row.addWidget(QLabel("Individually-accepted color:"))
        self._indiv_accepted_hex = "#2196F3"
        self.indiv_accepted_swatch = QPushButton()
        self.indiv_accepted_swatch.setFixedWidth(50)
        self.indiv_accepted_swatch.setToolTip(
            "Color used in the caption pane for tags the user has "
            "individually accepted on a single image (promoted from "
            "the unmatched list)."
        )
        self.indiv_accepted_swatch.clicked.connect(self._on_pick_indiv_accepted_color)
        color_row.addWidget(self.indiv_accepted_swatch)
        color_row.addStretch()
        layout.addLayout(color_row)
        self._apply_swatch_style()
        self._apply_captioned_swatch_style()
        self._apply_passthrough_swatch_style()
        self._apply_indiv_accepted_swatch_style()

        # -- Filter row --------------------------------------------------
        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Filter:"))
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Type to filter tags…")
        self.filter_edit.textChanged.connect(self._apply_filter)
        filter_row.addWidget(self.filter_edit, stretch=1)

        filter_row.addWidget(QLabel("Show states:"))
        self.state_filter_btn = QPushButton("All states")
        self.state_filter_btn.setToolTip(
            "Pick which per-state count columns to require — rows with zero "
            "counts in every checked state are hidden."
        )
        self._state_filter_menu = QMenu(self)
        self._state_filter_actions: dict[str, object] = {}
        for label, key in (
            ("Manual", "manual"),
            ("Whitelist", "whitelist"),
            ("Accepted", "accepted"),
            ("Blocked", "blocked"),
        ):
            act = self._state_filter_menu.addAction(label)
            act.setCheckable(True)
            act.setChecked(True)
            act.toggled.connect(self._on_state_filter_toggled)
            self._state_filter_actions[key] = act
        self.state_filter_btn.setMenu(self._state_filter_menu)
        filter_row.addWidget(self.state_filter_btn)
        layout.addLayout(filter_row)

        # -- Total tag list (whitelist + counts) -------------------------
        layout.addWidget(QLabel("Total tag list:"))
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels([
            "Whitelist tag", "In dataset",
            "Manual", "Whitelist", "Accepted", "Blocked",
            "Mapped raw tag",
        ])
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._show_context_menu)
        header = self.tree.header()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        for i in range(1, 6):
            header.setSectionResizeMode(i, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        header.setStretchLastSection(True)
        self.tree.setColumnWidth(0, 240)
        layout.addWidget(self.tree, stretch=2)

        # -- Suggestions panel (§7.8.1) ----------------------------------
        sugg_label_row = QHBoxLayout()
        sugg_label_row.addWidget(QLabel("Suggestions:"))
        self.refresh_suggestions_btn = QPushButton("Refresh")
        self.refresh_suggestions_btn.clicked.connect(
            self.refresh_requested.emit
        )
        sugg_label_row.addStretch()
        sugg_label_row.addWidget(self.refresh_suggestions_btn)
        layout.addLayout(sugg_label_row)

        sugg_split = QHBoxLayout()

        sugg_wl_box = QVBoxLayout()
        sugg_wl_box.addWidget(QLabel("Should-be-whitelisted (frequently accepted)"))
        self.suggest_wl_tree = QTreeWidget()
        self.suggest_wl_tree.setHeaderLabels(
            ["Raw tag", "Accepts", "Images"]
        )
        self.suggest_wl_tree.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu,
        )
        self.suggest_wl_tree.customContextMenuRequested.connect(
            self._on_wl_suggest_menu
        )
        self.suggest_wl_tree.itemDoubleClicked.connect(
            self._on_wl_suggest_doubleclick
        )
        sugg_wl_box.addWidget(self.suggest_wl_tree)
        sugg_split.addLayout(sugg_wl_box)

        sugg_blk_box = QVBoxLayout()
        sugg_blk_box.addWidget(QLabel("Should-be-blocked (frequently demoted)"))
        self.suggest_blk_tree = QTreeWidget()
        self.suggest_blk_tree.setHeaderLabels(
            ["Whitelist tag", "Blocks", "Images", "Rate"]
        )
        self.suggest_blk_tree.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu,
        )
        self.suggest_blk_tree.customContextMenuRequested.connect(
            self._on_blk_suggest_menu
        )
        sugg_blk_box.addWidget(self.suggest_blk_tree)
        sugg_split.addLayout(sugg_blk_box)

        layout.addLayout(sugg_split, stretch=1)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_data(
        self,
        mappings_by_user_tag: dict[str, list[tuple[int, str]]],
        counts: dict[str, int] | None = None,
        per_state_counts: dict[str, dict[str, int]] | None = None,
    ):
        """`mappings_by_user_tag` maps whitelist_name → [(mapping_id, raw)].
        `counts` maps whitelist_name → 'In dataset' total.
        `per_state_counts` maps whitelist_name → {state: count} where state
        is one of 'manual'|'whitelist'|'accepted'|'blocked'."""
        counts = counts or {}
        psc = per_state_counts or {}
        self.tree.clear()
        for name in sorted(mappings_by_user_tag.keys(), key=str.lower):
            mappings = mappings_by_user_tag[name]
            count = counts.get(name, 0)
            psc_row = psc.get(name, {})
            n_manual = int(psc_row.get("manual", 0))
            n_whitelist = int(psc_row.get("whitelist", 0))
            n_accepted = int(psc_row.get("accepted", 0))
            n_blocked = int(psc_row.get("blocked", 0))
            top = QTreeWidgetItem([
                name,
                str(count) if count else "",
                str(n_manual) if n_manual else "",
                str(n_whitelist) if n_whitelist else "",
                str(n_accepted) if n_accepted else "",
                str(n_blocked) if n_blocked else "",
                "",
            ])
            top.setData(0, ROLE_USER_TAG, name)
            top.setData(0, ROLE_COUNTS, {
                "manual": n_manual, "whitelist": n_whitelist,
                "accepted": n_accepted, "blocked": n_blocked,
            })
            for i in range(1, 6):
                top.setTextAlignment(i, Qt.AlignmentFlag.AlignRight
                                     | Qt.AlignmentFlag.AlignVCenter)
            for mid, raw in sorted(mappings, key=lambda x: x[1].lower()):
                child = QTreeWidgetItem(["", "", "", "", "", "", raw])
                child.setData(0, ROLE_USER_TAG, name)
                child.setData(0, ROLE_MAPPING_ID, mid)
                top.addChild(child)
            self.tree.addTopLevelItem(top)
        self._apply_filter(self.filter_edit.text())

    def set_suggestions(
        self,
        whitelist_suggestions: list[tuple[str, int, int]],
        block_suggestions: list[tuple[str, int, int, float | None]],
    ):
        """`whitelist_suggestions`: list of (raw_key, accepts, images).
        `block_suggestions`:     list of (tag_text, blocks, images, rate)."""
        self.suggest_wl_tree.clear()
        for raw_key, accepts, images in whitelist_suggestions:
            it = QTreeWidgetItem([raw_key, str(accepts), str(images)])
            it.setData(0, ROLE_USER_TAG, raw_key)
            self.suggest_wl_tree.addTopLevelItem(it)
        self.suggest_blk_tree.clear()
        for tag_text, blocks, images, rate in block_suggestions:
            rate_str = (f"{rate * 100:.0f}%" if rate is not None else "")
            it = QTreeWidgetItem([tag_text, str(blocks), str(images), rate_str])
            it.setData(0, ROLE_USER_TAG, tag_text)
            self.suggest_blk_tree.addTopLevelItem(it)

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def _checked_state_keys(self) -> set[str]:
        return {
            key for key, act in self._state_filter_actions.items()
            if act.isChecked()
        }

    def _on_state_filter_toggled(self, _checked: bool):
        keys = self._checked_state_keys()
        if not keys or len(keys) == len(_STATE_FILTER_KEYS):
            self.state_filter_btn.setText("All states")
        else:
            self.state_filter_btn.setText(
                "States: " + ", ".join(sorted(keys))
            )
        self._apply_filter(self.filter_edit.text())

    def _apply_filter(self, text: str):
        needle = text.strip().lower()
        checked = self._checked_state_keys()
        full = checked == set(_STATE_FILTER_KEYS) or not checked
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            name = (top.data(0, ROLE_USER_TAG) or "").lower()
            text_visible = (not needle) or (needle in name)
            counts = top.data(0, ROLE_COUNTS) or {}
            if full:
                state_visible = True
            else:
                state_visible = any(
                    counts.get(k, 0) > 0 for k in checked
                )
            top.setHidden(not (text_visible and state_visible))

    # ------------------------------------------------------------------
    # Context menus (mirrors caption-pane dispatch)
    # ------------------------------------------------------------------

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
            return
        if user_tag is None:
            return
        # Whitelist row → mirror the caption-pane whitelist menu.
        rename_all_action = menu.addAction(f"Rename All in Dataset")
        add_mapping_action = menu.addAction(f"Add auto-tag mapping…")
        menu.addSeparator()
        delete_wl_action = menu.addAction("Delete from whitelist…")
        blacklist_action = menu.addAction("Blacklist")

        action = menu.exec(self.tree.mapToGlobal(pos))
        if action == rename_all_action:
            new_name, ok = QInputDialog.getText(
                self, "Rename whitelist tag",
                f'Rename "{user_tag}" to:', text=user_tag,
            )
            if ok and new_name.strip() and new_name.strip() != user_tag:
                self.rename_user_tag_requested.emit(user_tag, new_name.strip())
        elif action == add_mapping_action:
            raw, ok = QInputDialog.getText(
                self, "Add auto-tag", f'Raw tag to map to "{user_tag}":',
            )
            if ok and raw.strip():
                self.add_mapping_requested.emit(user_tag, raw.strip())
        elif action == delete_wl_action:
            self.tag_action_requested.emit(user_tag, "delete_from_whitelist")
        elif action == blacklist_action:
            self.tag_action_requested.emit(user_tag, "blacklist")

    def _on_wl_suggest_menu(self, pos):
        item = self.suggest_wl_tree.itemAt(pos)
        if item is None:
            return
        raw_key = item.data(0, ROLE_USER_TAG)
        menu = QMenu(self)
        promote_action = menu.addAction(f'Add "{raw_key}" to whitelist')
        action = menu.exec(self.suggest_wl_tree.mapToGlobal(pos))
        if action == promote_action:
            self.promote_suggestion_requested.emit(raw_key)

    def _on_wl_suggest_doubleclick(self, item, _col):
        raw_key = item.data(0, ROLE_USER_TAG)
        if raw_key:
            self.promote_suggestion_requested.emit(raw_key)

    def _on_blk_suggest_menu(self, pos):
        item = self.suggest_blk_tree.itemAt(pos)
        if item is None:
            return
        tag_text = item.data(0, ROLE_USER_TAG)
        menu = QMenu(self)
        delete_action = menu.addAction(f'Delete "{tag_text}" from whitelist…')
        action = menu.exec(self.suggest_blk_tree.mapToGlobal(pos))
        if action == delete_action:
            self.delete_from_whitelist_suggestion_requested.emit(tag_text)

    # ------------------------------------------------------------------
    # Color picker plumbing (4 swatches)
    # ------------------------------------------------------------------

    def set_highlight_color(self, hex_color: str):
        self._color_hex = hex_color
        self._apply_swatch_style()

    def _apply_swatch_style(self):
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

    def set_passthrough_block_color(self, hex_color: str):
        self._passthrough_hex = hex_color
        self._apply_passthrough_swatch_style()

    def _apply_passthrough_swatch_style(self):
        c = QColor(self._passthrough_hex)
        if not c.isValid():
            c = QColor("#F57C00")
        text_color = "#FFFFFF" if c.lightnessF() < 0.5 else "#000000"
        self.passthrough_swatch.setText(self._passthrough_hex)
        self.passthrough_swatch.setStyleSheet(
            f"background-color: {self._passthrough_hex}; color: {text_color};"
        )

    def _on_pick_passthrough_color(self):
        initial = QColor(self._passthrough_hex)
        if not initial.isValid():
            initial = QColor("#F57C00")
        chosen = QColorDialog.getColor(
            initial, self, "Choose individually-blocked color",
        )
        if chosen.isValid():
            self._passthrough_hex = chosen.name()
            self._apply_passthrough_swatch_style()
            self.passthrough_block_color_changed.emit(self._passthrough_hex)

    def set_indiv_accepted_color(self, hex_color: str):
        self._indiv_accepted_hex = hex_color
        self._apply_indiv_accepted_swatch_style()

    def _apply_indiv_accepted_swatch_style(self):
        c = QColor(self._indiv_accepted_hex)
        if not c.isValid():
            c = QColor("#2196F3")
        text_color = "#FFFFFF" if c.lightnessF() < 0.5 else "#000000"
        self.indiv_accepted_swatch.setText(self._indiv_accepted_hex)
        self.indiv_accepted_swatch.setStyleSheet(
            f"background-color: {self._indiv_accepted_hex}; color: {text_color};"
        )

    def _on_pick_indiv_accepted_color(self):
        initial = QColor(self._indiv_accepted_hex)
        if not initial.isValid():
            initial = QColor("#2196F3")
        chosen = QColorDialog.getColor(
            initial, self, "Choose individually-accepted color",
        )
        if chosen.isValid():
            self._indiv_accepted_hex = chosen.name()
            self._apply_indiv_accepted_swatch_style()
            self.individually_accepted_color_changed.emit(self._indiv_accepted_hex)
