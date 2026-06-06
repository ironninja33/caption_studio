"""Caption pane — tag list + caption text editor.

Tag state refactor §7.7 — single ROLE_STATE drives rendering + per-state
menus and key bindings. All actions go through one signal:
`tag_action(tag_text, action_id)` (or `tag_multi_action(tags, action_id)`
for multi-row selections). Action IDs match `tag_state_service`'s public
methods 1:1 — see §5.7 and §5.8.
"""
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QSplitter, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QPlainTextEdit, QMenu, QInputDialog,
    QAbstractItemView, QCompleter,
)
from PyQt6.QtCore import (
    Qt, pyqtSignal, QEvent, QItemSelectionModel, QStringListModel, QTimer,
)
from PyQt6.QtGui import QBrush, QColor


# Foreground colors per the §3 display spec.
DEFAULT_HIGHLIGHT_FG = QColor("#B71C1C")              # unmatched (red)
# Unmatched candidates whose raw_tag has been individually accepted at
# least once somewhere in the dataset. These sort to the top of the
# unmatched section with the "(unmatched, previously accepted)" suffix.
# A darker, more saturated red so they stand apart at a glance.
DEFAULT_PREV_IA_UNMATCHED_FG = QColor("#7B0A0A")
DEFAULT_PASSTHROUGH_BLOCK_FG = QColor("#F57C00")      # individually_blocked (amber)
DEFAULT_INDIV_ACCEPTED_FG = QColor("#2196F3")         # individually_accepted (blue)
NORMAL_FG = QColor("#FFFFFF")                          # manual / whitelist (white)


# ---------------------------------------------------------------------------
# Item data roles
# ---------------------------------------------------------------------------

# Single source of truth for the row's state. One of the five state strings:
# 'manual' | 'whitelist' | 'individually_accepted' | 'individually_blocked'
# | 'unmatched'. Required for every row except section-header rows in the
# multi-select view.
ROLE_STATE = Qt.ItemDataRole.UserRole + 1

# The canonical tag_text the row represents. For unmatched / blocked, this
# is the displayed text (raw or canonical). Used for action dispatch.
ROLE_TAG_TEXT = Qt.ItemDataRole.UserRole + 2

# The underlying raw_tag (autotag-origin only). For 'unmatched' / 'individually_blocked'
# rows, the raw and the display text may differ — the raw is what the tagger
# emitted; the display text is the canonical (whitelist) name when applicable.
ROLE_RAW_TAG = Qt.ItemDataRole.UserRole + 3

# Multi-select section markers (T2-D feature, unchanged by the refactor).
ROLE_SECTION = Qt.ItemDataRole.UserRole + 10        # 'header'|'majority'|'minority'
ROLE_TAG_COUNT = Qt.ItemDataRole.UserRole + 11

# Back-compat aliases for tests written against the pre-refactor role
# constants. New code should use ROLE_STATE directly. These all alias to
# ROLE_STATE; a test that checks `row.data(ROLE_IS_AUTOTAG)` for truthiness
# now gets the state string ('whitelist' / 'individually_accepted') which
# is truthy for autotag-derived rows. Same for ROLE_IS_UNMATCHED.
ROLE_IS_AUTOTAG = ROLE_STATE
ROLE_IS_UNMATCHED = ROLE_STATE
ROLE_IS_BLOCKED_PASSTHROUGH = ROLE_STATE
ROLE_IS_UNKNOWN_USER_TAG = ROLE_STATE
ROLE_BLOCKED_USER_TAG_NAME = ROLE_TAG_TEXT
ROLE_BLOCKED_RAW = ROLE_RAW_TAG


# State -> display annotation suffix in the tag list. Whitelist gets its
# annotation built dynamically (`(<model>)` or `(<raw>, <model>)`).
_STATE_ANNOTATION = {
    "manual": "",
    "individually_accepted": "  (accepted)",
    "individually_blocked": "  (blocked)",
    "unmatched": "  (unmatched)",
    # whitelist annotation is constructed in _whitelist_annotation()
}


# Action IDs emitted from `tag_action`. Match tag_state_service entry points.
ACTION_DELETE = "delete"
ACTION_DELETE_KEY = "delete_key"
ACTION_BLOCK = "block"
ACTION_UNBLOCK = "unblock"
ACTION_BLACKLIST = "blacklist"
ACTION_INDIV_ACCEPT = "individually_accept"
ACTION_MAP_TO_INDIV_ACCEPT = "map_to_individually_accept"
ACTION_ADD_TO_WHITELIST = "add_to_whitelist"
ACTION_MAP_TO_WHITELIST = "map_to_whitelist"
ACTION_DELETE_FROM_WHITELIST = "delete_from_whitelist"


class CaptionPane(QWidget):
    """Tag list + caption editor with per-state context menus and key
    bindings (spec §5.7 / §5.8).

    Signal surface:
      tag_added(name)            user typed into the entry box
      tag_renamed(idx, new)      Rename one row (kept from legacy)
      tag_rename_all(old, new)   Rename All in Dataset
      tag_reordered(from, to)    Drag-reorder within the writeable run
      tag_action(text, action)   Any per-row state action (see ACTION_*)
      tag_multi_action(texts, a) Multi-row action ('delete' only for now)
      caption_changed(text)      Caption text edit
      focus_thumbnail_pane_requested
      revert_caption_requested / revert_tags_requested
      apply_majority_to_remaining / remove_minority_from_all
    """

    # Core (unchanged) signals
    tag_added = pyqtSignal(str)
    tag_renamed = pyqtSignal(int, str)            # row index, new name
    tag_rename_all = pyqtSignal(str, str)         # old name, new name
    tag_reordered = pyqtSignal(int, int)
    caption_changed = pyqtSignal(str)
    focus_thumbnail_pane_requested = pyqtSignal()
    # Emitted when the user presses N/P on the tag list. Payload is +1 / -1.
    advance_image_requested = pyqtSignal(int)
    revert_caption_requested = pyqtSignal()
    revert_tags_requested = pyqtSignal()
    apply_majority_to_remaining = pyqtSignal(str)
    remove_minority_from_all = pyqtSignal(str)

    # NEW: single state-action signal pair (spec §7.7).
    tag_action = pyqtSignal(str, str)             # (tag_text, action_id)
    tag_multi_action = pyqtSignal(list, str)      # (tag_texts, action_id)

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
        self.tag_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tag_list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.tag_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tag_list.customContextMenuRequested.connect(self._tag_context_menu)
        self.tag_list.model().rowsMoved.connect(self._on_rows_moved)
        self.tag_list.itemSelectionChanged.connect(self._on_selection_changed)
        self.tag_list.installEventFilter(self)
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

        # Colors (settable per setting key from the controller).
        self._highlight_color: QColor = QColor(DEFAULT_HIGHLIGHT_FG)
        self._prev_ia_unmatched_color: QColor = QColor(DEFAULT_PREV_IA_UNMATCHED_FG)
        self._passthrough_block_color: QColor = QColor(DEFAULT_PASSTHROUGH_BLOCK_FG)
        self._indiv_accepted_color: QColor = QColor(DEFAULT_INDIV_ACCEPTED_FG)
        # When True, manual rows whose name isn't on the whitelist render
        # in the highlight color (unknown_user_tags arg of set_tags
        # supplies the names — typically populated by the controller).
        self._highlight_unknown = False

        # Lookups installed by the controller. `name_on_whitelist` lets us
        # conditionally hide "Add to whitelist" / "Map to whitelist" on
        # manual rows whose name is already in the whitelist.
        self._name_on_whitelist_lookup = None
        # Model display name for the whitelist annotation `(<model>)` /
        # `(<raw>, <model>)`.
        self._model_label_lookup = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_highlight_color(self, color):
        c = color if isinstance(color, QColor) else QColor(color)
        if c.isValid():
            self._highlight_color = c

    def highlight_color(self) -> QColor:
        return QColor(self._highlight_color)

    def set_passthrough_block_color(self, color):
        c = color if isinstance(color, QColor) else QColor(color)
        if c.isValid():
            self._passthrough_block_color = c

    def set_indiv_accepted_color(self, color):
        c = color if isinstance(color, QColor) else QColor(color)
        if c.isValid():
            self._indiv_accepted_color = c

    def set_highlight_unknown(self, enabled: bool):
        self._highlight_unknown = bool(enabled)

    def set_completer_strings(self, names: list[str]):
        model = QStringListModel(list(names))
        self._completer.setModel(model)

    def set_name_on_whitelist_lookup(self, fn):
        """Install a callable `fn(name) -> bool`. Used by the right-click
        menu builder to conditionally show 'Add to whitelist' / 'Map to
        whitelist' on manual rows (hidden when name is already on the
        whitelist)."""
        self._name_on_whitelist_lookup = fn

    def set_model_label_lookup(self, fn):
        """Install a callable `fn(model_id) -> str` used to construct the
        whitelist annotation `(<model>)` / `(<raw>, <model>)`."""
        self._model_label_lookup = fn

    def set_caption(self, text: str):
        self.caption_edit.blockSignals(True)
        self.caption_edit.setPlainText(text)
        self.caption_edit.blockSignals(False)

    def set_caption_enabled(self, enabled: bool):
        self.caption_edit.setEnabled(enabled)

    def _select_after_delete(self, first_deleted_row: int) -> None:
        """After a Delete-key emit returns (synchronously), the slot has
        already mutated the item and re-rendered the list. Select the
        row that took the deleted slot's position — limited to canonical
        writeable rows (skip section headers, blocked, unmatched).
        """
        n = self.tag_list.count()
        if n == 0:
            return
        target = min(first_deleted_row, n - 1)

        def _is_writeable(idx: int) -> bool:
            it = self.tag_list.item(idx)
            if it is None:
                return False
            if it.data(ROLE_SECTION):
                return False
            state = it.data(ROLE_STATE)
            return state in ("manual", "whitelist", "individually_accepted")

        forward = target
        while forward < n and not _is_writeable(forward):
            forward += 1
        if forward < n:
            self.tag_list.setCurrentRow(forward)
            return
        backward = target - 1
        while backward >= 0 and not _is_writeable(backward):
            backward -= 1
        if backward >= 0:
            self.tag_list.setCurrentRow(backward)

    def scroll_tag_list_to_top(self) -> None:
        self.tag_list.scrollToTop()
        self.tag_list.clearSelection()
        self.tag_list.setCurrentRow(-1)

    def clear(self):
        self.tag_list.blockSignals(True)
        self.tag_list.clear()
        self.tag_list.blockSignals(False)
        self.caption_edit.blockSignals(True)
        self.caption_edit.clear()
        self.caption_edit.blockSignals(False)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def set_tags(
        self,
        tags: list[str],
        *,
        unmatched: list[tuple[str, float | None]] | None = None,
        blocked_passthrough: list[
            tuple[str, float | None, str]
        ] | None = None,
        unknown_user_tags: set[str] | None = None,
        tag_confidences: dict[str, float | None] | None = None,
        tag_states: dict[str, str] | None = None,
        tag_models: dict[str, int | None] | None = None,
        tag_raws: dict[str, str | None] | None = None,
        previously_ia_raws: set[str] | None = None,
    ):
        """Render the tag list. Order:
          1. Writeable rows (manual + whitelist + individually_accepted)
             — mixed in position order (the .txt write order).
          2. Individually-blocked rows — DESC by confidence.
          3. Unmatched rows, partitioned:
             3a. "Previously accepted" unmatched — DESC by confidence,
                 dark-red, suffixed "(unmatched, previously accepted)".
                 These are unmatched candidates whose `raw_tag` has been
                 accepted at least once somewhere in the dataset.
             3b. The remaining unmatched — DESC by confidence, normal red,
                 suffixed "(unmatched)".

        `previously_ia_raws`  optional set of lowercased raw_tag values
                              that the dataset has seen at IA state at
                              least once. Drives the partitioning above.
        ... (other args unchanged)
        """
        self.tag_list.blockSignals(True)
        self.tag_list.clear()

        confs = tag_confidences or {}
        states = tag_states or {}
        models = tag_models or {}
        raws = tag_raws or {}
        unknown_set = {t.lower() for t in (unknown_user_tags or set())}

        # Writeable run renders in the order the controller hands us — which
        # is `CaptionItem.tags`, i.e. position-true across all three writeable
        # states. The user's drag-reorder sticks here because we don't re-sort.
        for tag in tags:
            low = tag.lower()
            state = states.get(low, "manual")
            self._add_writeable_row(
                tag, state,
                conf=confs.get(low),
                model_id=models.get(low),
                raw=raws.get(low),
                unknown=(self._highlight_unknown and low in unknown_set),
            )

        # Blocked rows (amber). Already DESC by confidence from sync_from_db.
        if blocked_passthrough:
            for raw, conf, canon in blocked_passthrough:
                self._add_blocked_row(canon, raw, conf)

        # Unmatched rows (red). Partition into "previously accepted"
        # (rendered first, darker red) and the rest. Each group is sorted
        # DESC by confidence to mirror the existing UX.
        if unmatched:
            prev_set = {r.lower() for r in (previously_ia_raws or set())}
            prev_ia: list[tuple[str, float | None]] = []
            others:  list[tuple[str, float | None]] = []
            for raw, conf in unmatched:
                if (raw or "").lower() in prev_set:
                    prev_ia.append((raw, conf))
                else:
                    others.append((raw, conf))
            prev_ia.sort(key=lambda x: -((x[1] or 0.0)))
            others.sort(key=lambda x: -((x[1] or 0.0)))
            for raw, conf in prev_ia:
                self._add_unmatched_row(raw, conf, previously_ia=True)
            for raw, conf in others:
                self._add_unmatched_row(raw, conf, previously_ia=False)

        self.tag_list.blockSignals(False)

    def _whitelist_annotation(
        self, raw: str | None, model_id: int | None, canonical: str,
    ) -> str:
        """Suffix shown on whitelist autotag rows so they stand apart
        from manual rows. `(whitelist)` for verbatim mappings, or
        `(whitelist, mapped from <raw>)` when the model output a
        different string that was harmonized to `canonical`."""
        if raw and raw.lower() != canonical.lower():
            return f"  (whitelist, mapped from {raw})"
        return "  (whitelist)"

    def _add_writeable_row(
        self, tag: str, state: str, *,
        conf: float | None = None,
        model_id: int | None = None,
        raw: str | None = None,
        unknown: bool = False,
    ):
        label = tag
        tooltip = None
        if state == "whitelist":
            label = tag + self._whitelist_annotation(raw, model_id, tag)
            if conf is not None:
                tooltip = f"whitelist  conf {float(conf):.2f}"
        elif state == "individually_accepted":
            label = tag + "  (accepted)"
            if conf is not None:
                tooltip = f"individually accepted  conf {float(conf):.2f}"
            else:
                tooltip = "individually accepted"
        # 'manual' → plain text, no annotation, no tooltip.

        item = QListWidgetItem(label)
        item.setData(ROLE_STATE, state)
        item.setData(ROLE_TAG_TEXT, tag)
        if raw is not None:
            item.setData(ROLE_RAW_TAG, raw)
        if state == "individually_accepted":
            item.setForeground(QBrush(self._indiv_accepted_color))
        elif state == "manual" and unknown:
            item.setForeground(QBrush(self._highlight_color))
        # whitelist + manual (known) use the default foreground.
        if tooltip:
            item.setToolTip(tooltip)
        self.tag_list.addItem(item)

    def _add_blocked_row(self, canonical: str, raw: str, conf: float | None):
        label = canonical + "  (blocked)"
        item = QListWidgetItem(label)
        item.setForeground(QBrush(self._passthrough_block_color))
        item.setData(ROLE_STATE, "individually_blocked")
        item.setData(ROLE_TAG_TEXT, canonical)
        item.setData(ROLE_RAW_TAG, raw)
        if conf is not None:
            item.setToolTip(f"individually blocked  conf {float(conf):.2f}")
        else:
            item.setToolTip("individually blocked")
        # No drag-reorder of non-writeable rows.
        flags = item.flags() & ~Qt.ItemFlag.ItemIsDragEnabled
        item.setFlags(flags)
        self.tag_list.addItem(item)

    def _add_unmatched_row(
        self, raw: str, conf: float | None,
        *, previously_ia: bool = False,
    ):
        if previously_ia:
            label = raw + "  (unmatched, previously accepted)"
            fg = self._prev_ia_unmatched_color
            tooltip_prefix = "unmatched (previously accepted)"
        else:
            label = raw + "  (unmatched)"
            fg = self._highlight_color
            tooltip_prefix = "unmatched"
        item = QListWidgetItem(label)
        item.setForeground(QBrush(fg))
        item.setData(ROLE_STATE, "unmatched")
        item.setData(ROLE_TAG_TEXT, raw)
        item.setData(ROLE_RAW_TAG, raw)
        if conf is not None:
            item.setToolTip(f"{tooltip_prefix}  conf {float(conf):.2f}")
        else:
            item.setToolTip(tooltip_prefix)
        flags = item.flags() & ~Qt.ItemFlag.ItemIsDragEnabled
        item.setFlags(flags)
        self.tag_list.addItem(item)

    # ------------------------------------------------------------------
    # Multi-select (T2-D) — alphabetized common / majority / minority
    # ------------------------------------------------------------------

    def set_tags_multi(
        self,
        common: list[str],
        majority: list[tuple[str, int]],
        minority: list[tuple[str, int]],
        n_items: int,
    ):
        self.tag_list.blockSignals(True)
        self.tag_list.clear()

        def _add_header(text: str):
            it = QListWidgetItem(text)
            it.setData(ROLE_SECTION, "header")
            it.setForeground(QBrush(QColor("#888888")))
            it.setFlags(Qt.ItemFlag.NoItemFlags)
            self.tag_list.addItem(it)

        def _add_section_tag(tag: str, count: int, section: str):
            text = f"{tag}  ({count}/{n_items})"
            it = QListWidgetItem(text)
            it.setData(ROLE_SECTION, section)
            it.setData(ROLE_TAG_COUNT, int(count))
            it.setData(ROLE_TAG_TEXT, tag)
            it.setBackground(QBrush(QColor(50, 50, 60)))
            it.setForeground(QBrush(QColor("#D0D0D0")))
            flags = it.flags() & ~Qt.ItemFlag.ItemIsDragEnabled
            it.setFlags(flags)
            self.tag_list.addItem(it)

        if common:
            _add_header(f"Common — every selected ({n_items})")
            for tag in common:
                it = QListWidgetItem(tag)
                it.setData(ROLE_STATE, "manual")
                it.setData(ROLE_TAG_TEXT, tag)
                self.tag_list.addItem(it)

        if majority:
            _add_header("Majority — ≥75% (right-click → apply to remaining)")
            for tag, cnt in majority:
                _add_section_tag(tag, cnt, "majority")

        if minority:
            _add_header("Minority — ≤25% (right-click → remove from all)")
            for tag, cnt in minority:
                _add_section_tag(tag, cnt, "minority")

        self.tag_list.blockSignals(False)

    # ------------------------------------------------------------------
    # Key handling per §5.8
    # ------------------------------------------------------------------

    def keyPressEvent(self, event):
        # Left arrow on tag list → focus thumbnails (existing UX).
        if event.key() == Qt.Key.Key_Left and self.tag_list.hasFocus():
            self.focus_thumbnail_pane_requested.emit()
            return

        if event.key() == Qt.Key.Key_Delete and self.tag_list.hasFocus():
            self._handle_delete_key()
            return

        super().keyPressEvent(event)

    def eventFilter(self, obj, event):
        """Catch A/D/W on the tag list before QListWidget's built-in
        keyboard-search consumes them. Modifier-less only — Ctrl+D etc.
        fall through. Returns True unconditionally for these three keys
        so the row never jumps even when the per-state handler is a
        no-op."""
        if obj is self.tag_list and event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key in (
                Qt.Key.Key_A, Qt.Key.Key_D, Qt.Key.Key_W,
                Qt.Key.Key_X, Qt.Key.Key_Z,
            ):
                mods = event.modifiers()
                no_mods = (
                    mods == Qt.KeyboardModifier.NoModifier
                    or mods == Qt.KeyboardModifier.KeypadModifier
                )
                if no_mods:
                    if key == Qt.Key.Key_A:
                        self._handle_a_key()
                    elif key == Qt.Key.Key_D:
                        self._handle_delete_key()
                    elif key == Qt.Key.Key_W:
                        self._handle_w_key()
                    elif key == Qt.Key.Key_X:
                        self.advance_image_requested.emit(+1)
                    elif key == Qt.Key.Key_Z:
                        self.advance_image_requested.emit(-1)
                    return True
        return super().eventFilter(obj, event)

    def _handle_delete_key(self):
        items = self.tag_list.selectedItems()
        if not items:
            return
        if len(items) > 1:
            tags = [
                (it.data(ROLE_TAG_TEXT) or it.text())
                for it in items
                if it.data(ROLE_STATE) is not None
            ]
            if not tags:
                return
            # Anchor on the lowest of the selected rows so post-rebuild
            # we land on whatever's now at that index (the row directly
            # below the last deleted one, slid up).
            target_row = max(self.tag_list.row(it) for it in items)
            self.tag_multi_action.emit(tags, ACTION_DELETE_KEY)
            self._select_after_delete(target_row)
            return
        only = items[0]
        state = only.data(ROLE_STATE)
        tag_text = only.data(ROLE_TAG_TEXT) or only.text()
        if state is None:
            return
        target_row = self.tag_list.row(only)
        self.tag_action.emit(tag_text, ACTION_DELETE_KEY)
        self._select_after_delete(target_row)

    def _select_after_delete(self, deleted_row: int) -> None:
        """Move selection to the tag that occupied the position
        immediately below the deleted one. The controller's
        post-action re-render runs synchronously inside the emit
        above, so by the time we get here `tag_list` already reflects
        the new state — the row at `deleted_row` is now the row that
        was below it (slid up), or beyond the end if the deletion
        emptied or shortened the list. Clamp, then prefer a writeable
        row (manual / whitelist / individually_accepted): walk forward
        first, then backward; if only non-writeable rows remain
        (unmatched / individually_blocked / section headers), leave
        the selection cleared so the keyboard nav doesn't land on
        rows the user can't usefully act on next."""
        n = self.tag_list.count()
        if n == 0:
            return
        # Walk forward looking for a writeable row.
        target = min(deleted_row, n - 1)
        while target < n and not self._is_writeable_row(target):
            target += 1
        if target >= n:
            # Walk backward from the clamped position.
            target = min(deleted_row, n - 1)
            while target >= 0 and not self._is_writeable_row(target):
                target -= 1
            if target < 0:
                # No writeable row left — don't land on unmatched /
                # blocked / headers. Caller (the test suite) asserts
                # currentRow stays at -1 in this case.
                self.tag_list.setCurrentRow(
                    -1, QItemSelectionModel.SelectionFlag.Clear,
                )
                return
        self.tag_list.setCurrentRow(
            target, QItemSelectionModel.SelectionFlag.ClearAndSelect,
        )

    def _is_writeable_row(self, row: int) -> bool:
        item = self.tag_list.item(row)
        if item is None:
            return False
        state = item.data(ROLE_STATE)
        return state in ("manual", "whitelist", "individually_accepted")

    def _handle_a_key(self) -> bool:
        items = self.tag_list.selectedItems()
        if len(items) != 1:
            return False
        only = items[0]
        state = only.data(ROLE_STATE)
        tag_text = only.data(ROLE_TAG_TEXT) or only.text()
        if state == "unmatched":
            self.tag_action.emit(tag_text, ACTION_INDIV_ACCEPT)
            return True
        if state == "individually_blocked":
            self.tag_action.emit(tag_text, ACTION_UNBLOCK)
            return True
        if state == "individually_accepted":
            self.tag_action.emit(tag_text, ACTION_MAP_TO_WHITELIST)
            return True
        # manual / whitelist → no-op per §5.8.
        return False

    def _handle_w_key(self) -> bool:
        """`W` → Add to whitelist. Only `unmatched` and
        `individually_accepted` rows participate; routes through the
        same `ACTION_ADD_TO_WHITELIST` the right-click menu uses, so the
        cross-image promotion + confirm dialog is identical."""
        items = self.tag_list.selectedItems()
        if len(items) != 1:
            return False
        only = items[0]
        state = only.data(ROLE_STATE)
        tag_text = only.data(ROLE_TAG_TEXT) or only.text()
        if state in ("unmatched", "individually_accepted"):
            self.tag_action.emit(tag_text, ACTION_ADD_TO_WHITELIST)
            return True
        return False

    # ------------------------------------------------------------------
    # Right-click menus per §5.7
    # ------------------------------------------------------------------

    def _tag_context_menu(self, pos):
        item = self.tag_list.itemAt(pos)
        if item is None:
            return
        section = item.data(ROLE_SECTION)
        if section in ("majority", "minority"):
            self._multi_section_context_menu(item, pos, section)
            return
        if section == "header":
            return

        # Multi-select handling — if more than one writeable row is
        # selected, offer a simple Delete-all (spec §5.8 mixed-selection rule).
        selected_state_rows = [
            (self.tag_list.item(i), i)
            for i in range(self.tag_list.count())
            if (self.tag_list.item(i).isSelected()
                and self.tag_list.item(i).data(ROLE_STATE) is not None)
        ]
        if len(selected_state_rows) > 1:
            menu = QMenu(self)
            delete_action = menu.addAction(
                f"Delete {len(selected_state_rows)} tags"
            )
            action = menu.exec(self.tag_list.mapToGlobal(pos))
            if action == delete_action:
                tags = [
                    (it.data(ROLE_TAG_TEXT) or it.text())
                    for it, _i in selected_state_rows
                ]
                self.tag_multi_action.emit(tags, ACTION_DELETE)
            return

        state = item.data(ROLE_STATE)
        tag_text = item.data(ROLE_TAG_TEXT) or item.text()
        row = self.tag_list.row(item)
        if state == "manual":
            self._menu_manual(tag_text, row, pos)
        elif state == "whitelist":
            self._menu_whitelist(tag_text, row, pos)
        elif state == "individually_accepted":
            self._menu_individually_accepted(tag_text, row, pos)
        elif state == "individually_blocked":
            self._menu_individually_blocked(tag_text, row, pos)
        elif state == "unmatched":
            self._menu_unmatched(tag_text, row, pos)

    def _is_on_whitelist(self, name: str) -> bool:
        if self._name_on_whitelist_lookup is None:
            return False
        try:
            return bool(self._name_on_whitelist_lookup(name))
        except Exception:
            return False

    def _emit(self, tag_text: str, action_id: str):
        self.tag_action.emit(tag_text, action_id)

    def _menu_manual(self, tag_text: str, row: int, pos):
        menu = QMenu(self)
        rename_action = menu.addAction("Rename")
        rename_all_action = menu.addAction("Rename All in Dataset")
        on_wl = self._is_on_whitelist(tag_text)
        add_wl_action = None
        map_wl_action = None
        if not on_wl:
            add_wl_action = menu.addAction("Add to whitelist")
            map_wl_action = menu.addAction("Map to whitelist…")
        delete_action = menu.addAction("Delete…")
        menu.addSeparator()
        blacklist_action = menu.addAction("Blacklist")

        action = menu.exec(self.tag_list.mapToGlobal(pos))
        if action == rename_action:
            new_name, ok = QInputDialog.getText(
                self, "Rename Tag", "New name:", text=tag_text,
            )
            if ok and new_name.strip() and new_name.strip() != tag_text:
                self.tag_renamed.emit(row, new_name.strip())
        elif action == rename_all_action:
            new_name, ok = QInputDialog.getText(
                self, "Rename All in Dataset",
                f'Rename all occurrences of "{tag_text}" to:', text=tag_text,
            )
            if ok and new_name.strip() and new_name.strip() != tag_text:
                self.tag_rename_all.emit(tag_text, new_name.strip())
        elif add_wl_action is not None and action == add_wl_action:
            self._emit(tag_text, ACTION_ADD_TO_WHITELIST)
        elif map_wl_action is not None and action == map_wl_action:
            self._emit(tag_text, ACTION_MAP_TO_WHITELIST)
        elif action == delete_action:
            self._emit(tag_text, ACTION_DELETE)
        elif action == blacklist_action:
            self._emit(tag_text, ACTION_BLACKLIST)

    def _menu_whitelist(self, tag_text: str, row: int, pos):
        menu = QMenu(self)
        rename_all_action = menu.addAction("Rename All in Dataset")
        block_action = menu.addAction("Block (this image)")
        delete_action = menu.addAction("Delete…")
        menu.addSeparator()
        delete_wl_action = menu.addAction("Delete from whitelist…")
        blacklist_action = menu.addAction("Blacklist")

        action = menu.exec(self.tag_list.mapToGlobal(pos))
        if action == rename_all_action:
            new_name, ok = QInputDialog.getText(
                self, "Rename All in Dataset",
                f'Rename all occurrences of "{tag_text}" to:', text=tag_text,
            )
            if ok and new_name.strip() and new_name.strip() != tag_text:
                self.tag_rename_all.emit(tag_text, new_name.strip())
        elif action == block_action:
            self._emit(tag_text, ACTION_BLOCK)
        elif action == delete_action:
            self._emit(tag_text, ACTION_DELETE)
        elif action == delete_wl_action:
            self._emit(tag_text, ACTION_DELETE_FROM_WHITELIST)
        elif action == blacklist_action:
            self._emit(tag_text, ACTION_BLACKLIST)

    def _menu_individually_accepted(self, tag_text: str, row: int, pos):
        menu = QMenu(self)
        rename_action = menu.addAction("Rename")
        rename_all_action = menu.addAction("Rename All in Dataset")
        on_wl = self._is_on_whitelist(tag_text)
        add_wl_action = None
        map_wl_action = None
        if not on_wl:
            add_wl_action = menu.addAction("Add to whitelist")
            map_wl_action = menu.addAction("Map to whitelist…")
        block_action = menu.addAction("Block (this image)")
        delete_action = menu.addAction("Delete…")
        menu.addSeparator()
        blacklist_action = menu.addAction("Blacklist")

        action = menu.exec(self.tag_list.mapToGlobal(pos))
        if action == rename_action:
            new_name, ok = QInputDialog.getText(
                self, "Rename Tag", "New name:", text=tag_text,
            )
            if ok and new_name.strip() and new_name.strip() != tag_text:
                self.tag_renamed.emit(row, new_name.strip())
        elif action == rename_all_action:
            new_name, ok = QInputDialog.getText(
                self, "Rename All in Dataset",
                f'Rename all occurrences of "{tag_text}" to:', text=tag_text,
            )
            if ok and new_name.strip() and new_name.strip() != tag_text:
                self.tag_rename_all.emit(tag_text, new_name.strip())
        elif add_wl_action is not None and action == add_wl_action:
            self._emit(tag_text, ACTION_ADD_TO_WHITELIST)
        elif map_wl_action is not None and action == map_wl_action:
            self._emit(tag_text, ACTION_MAP_TO_WHITELIST)
        elif action == block_action:
            self._emit(tag_text, ACTION_BLOCK)
        elif action == delete_action:
            self._emit(tag_text, ACTION_DELETE)
        elif action == blacklist_action:
            self._emit(tag_text, ACTION_BLACKLIST)

    def _menu_individually_blocked(self, tag_text: str, row: int, pos):
        menu = QMenu(self)
        unblock_action = menu.addAction("Unblock (→ whitelist)")
        rename_all_action = menu.addAction("Rename All in Dataset")
        delete_action = menu.addAction("Delete…")
        menu.addSeparator()
        blacklist_action = menu.addAction("Blacklist")

        action = menu.exec(self.tag_list.mapToGlobal(pos))
        if action == unblock_action:
            self._emit(tag_text, ACTION_UNBLOCK)
        elif action == rename_all_action:
            new_name, ok = QInputDialog.getText(
                self, "Rename All in Dataset",
                f'Rename all occurrences of "{tag_text}" to:', text=tag_text,
            )
            if ok and new_name.strip() and new_name.strip() != tag_text:
                self.tag_rename_all.emit(tag_text, new_name.strip())
        elif action == delete_action:
            self._emit(tag_text, ACTION_DELETE)
        elif action == blacklist_action:
            self._emit(tag_text, ACTION_BLACKLIST)

    def _menu_unmatched(self, tag_text: str, row: int, pos):
        menu = QMenu(self)
        accept_action = menu.addAction("Individually accept (this image)")
        map_ia_action = menu.addAction("Map to individually accept…")
        on_wl = self._is_on_whitelist(tag_text)
        add_wl_action = None
        map_wl_action = None
        if not on_wl:
            add_wl_action = menu.addAction("Add to whitelist")
            map_wl_action = menu.addAction("Map to whitelist…")
        delete_action = menu.addAction("Delete… (this image)")
        menu.addSeparator()
        blacklist_action = menu.addAction("Blacklist")

        action = menu.exec(self.tag_list.mapToGlobal(pos))
        if action == accept_action:
            self._emit(tag_text, ACTION_INDIV_ACCEPT)
        elif action == map_ia_action:
            self._emit(tag_text, ACTION_MAP_TO_INDIV_ACCEPT)
        elif add_wl_action is not None and action == add_wl_action:
            self._emit(tag_text, ACTION_ADD_TO_WHITELIST)
        elif map_wl_action is not None and action == map_wl_action:
            self._emit(tag_text, ACTION_MAP_TO_WHITELIST)
        elif action == delete_action:
            self._emit(tag_text, ACTION_DELETE)
        elif action == blacklist_action:
            self._emit(tag_text, ACTION_BLACKLIST)

    def _multi_section_context_menu(self, item, pos, section: str):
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

    # ------------------------------------------------------------------
    # Tag entry + reorder + caption editor wiring
    # ------------------------------------------------------------------

    def _on_tag_entry_return(self):
        # When the completer popup is visible AND a row is currently
        # selected, Enter belongs to the completer — `activated` will
        # fire with the completion text and `_on_completer_activated`
        # will emit it. Returning here prevents the typed prefix from
        # also being emitted (the user-reported "fre" + "freckles" double
        # add when typing → arrow-down → Enter).
        popup = self._completer.popup()
        if popup is not None and popup.isVisible():
            idx = popup.currentIndex()
            if idx.isValid():
                return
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
        # Disable drag-reorder during multi-select bulk operations.
        n_state_selected = sum(
            1 for it in self.tag_list.selectedItems()
            if it.data(ROLE_STATE) is not None
        )
        multi = n_state_selected > 1
        self.tag_list.setDragDropMode(
            QAbstractItemView.DragDropMode.NoDragDrop if multi
            else QAbstractItemView.DragDropMode.InternalMove
        )

    def _on_caption_context_menu(self, pos):
        menu = self.caption_edit.createStandardContextMenu()
        menu.addSeparator()
        revert_cap_action = menu.addAction("Revert caption to previous")
        revert_tag_action = menu.addAction("Revert tags to previous")
        action = menu.exec(self.caption_edit.mapToGlobal(pos))
        if action == revert_cap_action:
            self.revert_caption_requested.emit()
        elif action == revert_tag_action:
            self.revert_tags_requested.emit()
