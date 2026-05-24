from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QSplitter, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QPlainTextEdit, QMenu, QInputDialog,
    QAbstractItemView, QCompleter,
)
from PyQt6.QtCore import Qt, pyqtSignal, QStringListModel, QTimer
from PyQt6.QtGui import QBrush, QColor


# Default highlight color used for: unmatched autotag candidates, the
# asterisk on thumbnails with unmatched tags, and the subdir-list
# foreground when any image in a subdir has unmatched tags. User-overridable
# via `AppSettings.unmatched_highlight_color` and the call to
# `CaptionPane.set_highlight_color(...)` from the controller.
DEFAULT_HIGHLIGHT_FG = QColor("#B71C1C")
NORMAL_FG = QColor("#FFFFFF")

# Item data roles to carry per-row metadata.
ROLE_IS_UNMATCHED = Qt.ItemDataRole.UserRole + 1
ROLE_RAW_TAG = Qt.ItemDataRole.UserRole + 2
ROLE_IS_UNKNOWN_USER_TAG = Qt.ItemDataRole.UserRole + 3
# T2-D multi-select section markers. SECTION_HEADER rows are non-selectable
# labels ("Common", "Majority (N/M)", "Minority (N/M)"). MAJORITY / MINORITY
# rows carry their canonical tag name plus a count, and a special context
# menu offering "Apply to remaining" / "Remove from all".
ROLE_SECTION = Qt.ItemDataRole.UserRole + 4   # 'header'|'majority'|'minority'
ROLE_TAG_COUNT = Qt.ItemDataRole.UserRole + 5
ROLE_TAG_TEXT = Qt.ItemDataRole.UserRole + 6  # canonical-cased tag name


class CaptionPane(QWidget):
    tag_added = pyqtSignal(str)
    tag_removed = pyqtSignal(int)
    tag_renamed = pyqtSignal(int, str)
    tag_rename_all = pyqtSignal(str, str)
    tag_reordered = pyqtSignal(int, int)
    caption_changed = pyqtSignal(str)
    # Unmatched-tag context-menu actions (Flow A/B/C from §6.5).
    unmatched_add_as_is = pyqtSignal(str)
    unmatched_match_requested = pyqtSignal(str)
    unmatched_deleted = pyqtSignal(str)
    # Right-click "Ignore raw tag forever (global)" — adds to autotag_ignore
    # and clears every loaded image's instance of this raw.
    unmatched_ignore_requested = pyqtSignal(str)
    # Right-click "Match to '<suggested>' (suggested)" — accepts the fuzzy
    # suggestion (raw, suggested_user_tag) and applies it across the
    # dataset (creates autotag_mapping + promote_raw_across_dataset).
    unmatched_match_suggested = pyqtSignal(str, str)
    # Single-key `a` shortcut: accept the selected unmatched raw as a
    # user_tag on the ACTIVE image only (normalized name, no mapping,
    # no cross-dataset spread, no confirmation dialog).
    unmatched_accept_for_image = pyqtSignal(str)
    # Bulk delete of one or more selected canonical tags.
    tags_deleted = pyqtSignal(list)
    # Phase 6 — revert actions, raised from caption-edit's context menu.
    revert_caption_requested = pyqtSignal()
    revert_tags_requested = pyqtSignal()
    # Global "delete from user tags" — removes the tag from the user_tag
    # repository AND every loaded image's tag list. Emitted with the tag
    # name, not the row index (the action is global, not per-item).
    delete_user_tag_from_repo = pyqtSignal(str)

    # T2-D: in multi-select view, "Apply to remaining" on a majority tag
    # adds the tag to the items that don't yet have it; "Remove from all"
    # on a minority tag removes it from every item that does.
    apply_majority_to_remaining = pyqtSignal(str)
    remove_minority_from_all = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        splitter = QSplitter(Qt.Orientation.Vertical)
        layout.addWidget(splitter)

        # -- Top: Tags --
        tags_widget = QWidget()
        tags_layout = QVBoxLayout(tags_widget)
        tags_layout.setContentsMargins(0, 0, 0, 0)

        tags_layout.addWidget(QLabel("Tags"))

        self.tag_entry = QLineEdit()
        self.tag_entry.setPlaceholderText("Add tag...")
        self._completer = QCompleter()
        self._completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self._completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self.tag_entry.setCompleter(self._completer)
        self.tag_entry.returnPressed.connect(self._on_tag_entry_return)
        self._completer.activated.connect(self._on_completer_activated)
        tags_layout.addWidget(self.tag_entry)

        self.tag_list = QListWidget()
        # Extended selection so the user can multi-select for bulk delete.
        self.tag_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tag_list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.tag_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tag_list.customContextMenuRequested.connect(self._tag_context_menu)
        self.tag_list.model().rowsMoved.connect(self._on_rows_moved)
        # Disable drag-reorder while multiple items are selected (request:
        # "the user can only right-click and delete the selected tags").
        self.tag_list.itemSelectionChanged.connect(self._on_selection_changed)
        tags_layout.addWidget(self.tag_list)

        splitter.addWidget(tags_widget)

        # -- Bottom: Caption --
        caption_widget = QWidget()
        caption_layout = QVBoxLayout(caption_widget)
        caption_layout.setContentsMargins(0, 0, 0, 0)

        caption_layout.addWidget(QLabel("Caption"))

        self.caption_edit = QPlainTextEdit()
        self.caption_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.caption_edit.textChanged.connect(self._on_caption_changed)
        self.caption_edit.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.caption_edit.customContextMenuRequested.connect(
            self._on_caption_context_menu
        )
        caption_layout.addWidget(self.caption_edit)

        splitter.addWidget(caption_widget)
        splitter.setSizes([300, 200])

        self._highlight_unknown = False
        self._highlight_color: QColor = QColor(DEFAULT_HIGHLIGHT_FG)
        # The controller may install a synchronous callable that returns
        # `(suggested_user_tag, score)` for a given raw, or None. Used by
        # the unmatched right-click menu to prepend a "Match to '<name>'"
        # item when a fuzzy match is available.
        self._suggestion_lookup = None

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Delete and self.tag_list.hasFocus():
            rows = self._selected_canonical_rows()
            if rows:
                # In multi-select case emit list; in single, also emit single.
                if len(rows) == 1:
                    self.tag_removed.emit(rows[0])
                else:
                    self.tags_deleted.emit(rows)
                return
        if event.key() == Qt.Key.Key_A and self.tag_list.hasFocus():
            # Bare 'a' (no modifiers) on a single selected unmatched row =
            # accept-for-active-image-only. Modifier-held 'a' (Ctrl+A select-
            # all etc.) falls through to the parent.
            mods = event.modifiers()
            no_mods = (
                mods == Qt.KeyboardModifier.NoModifier
                or mods == Qt.KeyboardModifier.KeypadModifier
            )
            if no_mods:
                items = self.tag_list.selectedItems()
                if len(items) == 1 and items[0].data(ROLE_IS_UNMATCHED):
                    raw = items[0].data(ROLE_RAW_TAG) or items[0].text()
                    self.unmatched_accept_for_image.emit(raw)
                    return
        super().keyPressEvent(event)

    def _on_tag_entry_return(self):
        text = self.tag_entry.text().strip()
        if text:
            self.tag_added.emit(text)
            self.tag_entry.clear()

    def _on_completer_activated(self, text: str):
        text = text.strip()
        if text:
            self.tag_added.emit(text)
            QTimer.singleShot(0, self.tag_entry.clear)

    def _on_rows_moved(self, parent, start, end, destination, dest_row):
        from_index = start
        to_index = dest_row if dest_row < start else dest_row - 1
        if from_index != to_index:
            self.tag_reordered.emit(from_index, to_index)

    def _on_caption_changed(self):
        self.caption_changed.emit(self.caption_edit.toPlainText())

    def _on_selection_changed(self):
        # Disable internal-move drag when 2+ canonical tags are selected so
        # the user can't accidentally reorder during a bulk operation.
        canonical_rows = self._selected_canonical_rows()
        multi = len(canonical_rows) > 1
        self.tag_list.setDragDropMode(
            QAbstractItemView.DragDropMode.NoDragDrop if multi
            else QAbstractItemView.DragDropMode.InternalMove
        )

    def _selected_canonical_rows(self) -> list[int]:
        """Return row indices for selected ITEMS that aren't unmatched
        autotags (those have a separate context menu)."""
        out = []
        for item in self.tag_list.selectedItems():
            if not item.data(ROLE_IS_UNMATCHED):
                out.append(self.tag_list.row(item))
        return sorted(out)

    def _tag_context_menu(self, pos):
        item = self.tag_list.itemAt(pos)
        if not item:
            return
        if item.data(ROLE_IS_UNMATCHED):
            self._unmatched_context_menu(item, pos)
            return
        section = item.data(ROLE_SECTION)
        if section in ("majority", "minority"):
            self._multi_section_context_menu(item, pos, section)
            return
        if section == "header":
            return  # headers have no menu

        canonical_rows = self._selected_canonical_rows()
        # Multi-select: only delete is offered.
        if len(canonical_rows) > 1:
            menu = QMenu(self)
            delete_action = menu.addAction(f"Delete {len(canonical_rows)} tags")
            action = menu.exec(self.tag_list.mapToGlobal(pos))
            if action == delete_action:
                self.tags_deleted.emit(canonical_rows)
            return

        row = self.tag_list.row(item)
        old_name = item.text()
        menu = QMenu(self)
        rename_action = menu.addAction("Rename")
        rename_all_action = menu.addAction("Rename All in Dataset")
        delete_action = menu.addAction("Delete")
        menu.addSeparator()
        delete_from_repo_action = menu.addAction("Delete from user tags")
        delete_from_repo_action.setToolTip(
            "Globally delete this tag: remove it from the user-tag repository, "
            "remove all autotag mappings to it, and strip it from every loaded image."
        )

        action = menu.exec(self.tag_list.mapToGlobal(pos))
        if action == rename_action:
            new_name, ok = QInputDialog.getText(self, "Rename Tag", "New name:", text=old_name)
            if ok and new_name.strip() and new_name.strip() != old_name:
                self.tag_renamed.emit(row, new_name.strip())
        elif action == rename_all_action:
            new_name, ok = QInputDialog.getText(
                self, "Rename All in Dataset",
                f'Rename all occurrences of "{old_name}" to:', text=old_name,
            )
            if ok and new_name.strip() and new_name.strip() != old_name:
                self.tag_rename_all.emit(old_name, new_name.strip())
        elif action == delete_action:
            self.tag_removed.emit(row)
        elif action == delete_from_repo_action:
            self.delete_user_tag_from_repo.emit(old_name)

    def _unmatched_context_menu(self, item: QListWidgetItem, pos):
        raw = item.data(ROLE_RAW_TAG) or item.text()
        menu = QMenu(self)

        # Fuzzy-suggestion top item (only if controller installed a lookup
        # and it returns a hit). Accepting promotes across the dataset.
        suggest_action = None
        if self._suggestion_lookup is not None:
            try:
                hit = self._suggestion_lookup(raw)
            except Exception:
                hit = None
            if hit is not None:
                sugg_name, score = hit
                suggest_action = menu.addAction(
                    f"Match to '{sugg_name}' (suggested, {int(round(score * 100))}%)"
                )
                menu.addSeparator()

        add_action = menu.addAction("Add as-is to caption")
        match_action = menu.addAction("Match this tag with existing user tag…")
        delete_action = menu.addAction("Delete tag")
        menu.addSeparator()
        ignore_action = menu.addAction("Ignore raw tag forever")
        ignore_action.setToolTip(
            "Globally ignore this raw tag: future tagger runs across all "
            "loaded images skip it entirely."
        )

        action = menu.exec(self.tag_list.mapToGlobal(pos))
        if suggest_action is not None and action == suggest_action:
            hit = self._suggestion_lookup(raw)
            if hit is not None:
                self.unmatched_match_suggested.emit(raw, hit[0])
        elif action == add_action:
            self.unmatched_add_as_is.emit(raw)
        elif action == match_action:
            self.unmatched_match_requested.emit(raw)
        elif action == delete_action:
            self.unmatched_deleted.emit(raw)
        elif action == ignore_action:
            self.unmatched_ignore_requested.emit(raw)

    def set_suggestion_lookup(self, fn):
        """Install a callable `fn(raw) -> (suggested_name, score) | None`
        used by the unmatched right-click menu to prepend a 'Match to
        <name>' item. Pass `None` to clear."""
        self._suggestion_lookup = fn

    def _multi_section_context_menu(
        self, item: QListWidgetItem, pos, section: str,
    ):
        tag = item.data(ROLE_TAG_TEXT) or item.text()
        count = item.data(ROLE_TAG_COUNT) or 0
        menu = QMenu(self)
        if section == "majority":
            apply_action = menu.addAction(
                f"Apply '{tag}' to remaining images"
            )
            action = menu.exec(self.tag_list.mapToGlobal(pos))
            if action == apply_action:
                self.apply_majority_to_remaining.emit(tag)
        elif section == "minority":
            remove_action = menu.addAction(
                f"Remove '{tag}' from all {count} image(s) that have it"
            )
            action = menu.exec(self.tag_list.mapToGlobal(pos))
            if action == remove_action:
                self.remove_minority_from_all.emit(tag)

    def set_completer_model(self, model: QStringListModel):
        self._completer.setModel(model)

    def set_completer_strings(self, names: list[str]):
        """Replace the completer's backing string list. Used by the
        controller after T3-A to source suggestions from the user_tag
        table only (no raw autotag suggestions)."""
        model = QStringListModel(list(names))
        self._completer.setModel(model)

    def set_tags(
        self,
        tags: list[str],
        *,
        unmatched: list[tuple[str, float | None]] | None = None,
        unknown_user_tags: set[str] | None = None,
        tag_confidences: dict[str, float | None] | None = None,
    ):
        """Render canonical tags first, then unmatched autotags (highlighted).

        `unknown_user_tags` is the optional set of canonical tags that don't
        appear in `user_tag` — they're rendered with the same highlight
        color when `highlight_unknown_user_tags` is on (see §3.5).

        `tag_confidences` maps lowercased tag name → confidence (or None for
        user-origin tags). When supplied, each row gets a hover tooltip
        showing the confidence ("conf 0.82"). Unmatched rows always get
        "unmatched conf 0.71" from their own confidence value.
        """
        self.tag_list.blockSignals(True)
        self.tag_list.clear()
        unknown_set = {t.lower() for t in (unknown_user_tags or set())}
        confs = tag_confidences or {}
        for tag in tags:
            item = QListWidgetItem(tag)
            if self._highlight_unknown and tag.lower() in unknown_set:
                item.setForeground(QBrush(self._highlight_color))
                item.setData(ROLE_IS_UNKNOWN_USER_TAG, True)
            conf = confs.get(tag.lower())
            if conf is not None:
                item.setToolTip(f"conf {float(conf):.2f}")
            self.tag_list.addItem(item)
        if unmatched:
            for raw, conf in unmatched:
                item = QListWidgetItem(raw + "  (unmatched)")
                item.setForeground(QBrush(self._highlight_color))
                item.setData(ROLE_IS_UNMATCHED, True)
                item.setData(ROLE_RAW_TAG, raw)
                if conf is not None:
                    item.setToolTip(f"unmatched conf {float(conf):.2f}")
                # Unmatched items don't participate in drag-reorder.
                flags = item.flags()
                flags &= ~Qt.ItemFlag.ItemIsDragEnabled
                item.setFlags(flags)
                self.tag_list.addItem(item)
        self.tag_list.blockSignals(False)

    def set_tags_multi(
        self,
        common: list[str],
        majority: list[tuple[str, int]],
        minority: list[tuple[str, int]],
        n_items: int,
    ):
        """Multi-select rendering with three labelled sections.

        - Common: rendered as plain tags (every selected item has them).
          Removing / renaming is the same as in single-select mode.
        - Majority (≥75% of selected items): grayed background; right-click
          → "Apply to remaining N images".
        - Minority (≤25%): grayed background; right-click → "Remove from
          all N images that have it".
        """
        self.tag_list.blockSignals(True)
        self.tag_list.clear()

        def _add_header(text: str):
            it = QListWidgetItem(text)
            it.setData(ROLE_SECTION, "header")
            it.setForeground(QBrush(QColor("#888888")))
            it.setFlags(Qt.ItemFlag.NoItemFlags)  # not selectable
            self.tag_list.addItem(it)

        def _add_section_tag(tag: str, count: int, section: str):
            text = f"{tag}  ({count}/{n_items})"
            it = QListWidgetItem(text)
            it.setData(ROLE_SECTION, section)
            it.setData(ROLE_TAG_COUNT, int(count))
            it.setData(ROLE_TAG_TEXT, tag)
            # Soft background so users can see this isn't a canonical/common
            # row. Pair with a light foreground so the text stays legible
            # against the dark fill (the default text color inherits from
            # the theme and was hard to read on the dark band).
            it.setBackground(QBrush(QColor(50, 50, 60)))
            it.setForeground(QBrush(QColor("#D0D0D0")))
            # Don't allow drag-reorder of section rows.
            flags = it.flags() & ~Qt.ItemFlag.ItemIsDragEnabled
            it.setFlags(flags)
            self.tag_list.addItem(it)

        if common:
            _add_header(f"Common — every selected ({n_items})")
            for tag in common:
                it = QListWidgetItem(tag)
                self.tag_list.addItem(it)

        if majority:
            _add_header(f"Majority — ≥75% (right-click → apply to remaining)")
            for tag, cnt in majority:
                _add_section_tag(tag, cnt, "majority")

        if minority:
            _add_header(f"Minority — ≤25% (right-click → remove from all)")
            for tag, cnt in minority:
                _add_section_tag(tag, cnt, "minority")

        self.tag_list.blockSignals(False)

    def set_highlight_unknown(self, enabled: bool):
        self._highlight_unknown = bool(enabled)

    def set_highlight_color(self, color: str | QColor):
        """Update the foreground color used to mark unmatched autotag rows
        and (when enabled) unknown user tags. Re-painting happens on the
        next `set_tags` call."""
        c = color if isinstance(color, QColor) else QColor(color)
        if c.isValid():
            self._highlight_color = c

    def highlight_color(self) -> QColor:
        return QColor(self._highlight_color)

    def set_caption(self, text: str):
        self.caption_edit.blockSignals(True)
        self.caption_edit.setPlainText(text)
        self.caption_edit.blockSignals(False)

    def set_caption_enabled(self, enabled: bool):
        self.caption_edit.setEnabled(enabled)

    def _on_caption_context_menu(self, pos):
        # Build a custom menu that wraps the default Qt context menu and
        # appends a "Revert to previous caption" / "Revert tags" pair.
        menu = self.caption_edit.createStandardContextMenu()
        menu.addSeparator()
        revert_cap_action = menu.addAction("Revert caption to previous")
        revert_tag_action = menu.addAction("Revert tags to previous")
        action = menu.exec(self.caption_edit.mapToGlobal(pos))
        if action == revert_cap_action:
            self.revert_caption_requested.emit()
        elif action == revert_tag_action:
            self.revert_tags_requested.emit()

    def clear(self):
        self.tag_list.blockSignals(True)
        self.tag_list.clear()
        self.tag_list.blockSignals(False)
        self.caption_edit.blockSignals(True)
        self.caption_edit.clear()
        self.caption_edit.blockSignals(False)
