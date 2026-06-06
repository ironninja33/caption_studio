import json

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QAbstractItemView,
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor

from .thumbnail_pane import THUMBNAIL_MIME


# Default — controller updates to match `AppSettings.unmatched_highlight_color`.
DEFAULT_HIGHLIGHT_COLOR = QColor("#B71C1C")

# Item-data role: the canonical subdir name (text is "name (N)"; the name
# alone lives here so existing get_selected / select / set_unmatched_subdirs
# don't have to parse counts back out of the display text).
ROLE_SUBDIR_NAME = Qt.ItemDataRole.UserRole + 1


def _display(
    name: str,
    count: int | None,
    *,
    visible_count: int | None = None,
    chip: object | None = None,
) -> str:
    """`name`, `name  (N)`, `name  (visible / total)`, optionally with
    `  [MAC]` appended. Empty subdirs (count == 0) get no chip (per
    docs/plans/claude_state_indicators.md decision)."""
    if count is None:
        return name
    if visible_count is not None and visible_count != count:
        body = f"{name}  ({visible_count} / {count})"
    else:
        body = f"{name}  ({count})"
    if chip is not None and count > 0:
        body = f"{body}  {chip}"
    return body


class _DropList(QListWidget):
    """QListWidget that accepts drops of THUMBNAIL_MIME and forwards them
    to a `images_dropped(target_subdir_name: str, source_row_indices: list[int])`
    signal. Also paints a hover background on the row under the cursor
    during drag-over so the user can see the drop target.
    """

    images_dropped = pyqtSignal(str, list)

    # Steel-blue, semi-transparent — contrasts in both light and dark
    # themes without colliding with selection highlight or the
    # captioned/unmatched foreground highlights (which paint text, not
    # background).
    DROP_HOVER_BRUSH = QBrush(QColor(70, 130, 180, 130))

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._drop_hover_row: int | None = None
        self._saved_hover_brush = None  # to restore on leave

    # -- drop highlight helpers ----------------------------------------

    def _set_drop_hover(self, row: int | None):
        """Move the hover highlight to `row`; clears it if `row is None`
        or out of range. Idempotent on the same row."""
        if row is not None and (row < 0 or row >= self.count()):
            row = None
        if row == self._drop_hover_row:
            return
        # Restore previous row's background.
        if self._drop_hover_row is not None:
            prev = self.item(self._drop_hover_row)
            if prev is not None:
                if self._saved_hover_brush is None:
                    prev.setData(Qt.ItemDataRole.BackgroundRole, None)
                else:
                    prev.setBackground(self._saved_hover_brush)
        self._drop_hover_row = row
        self._saved_hover_brush = None
        if row is not None:
            item = self.item(row)
            if item is not None:
                # Capture whatever background the item already had (e.g. a
                # subclass might set one) so we can restore on leave.
                existing = item.data(Qt.ItemDataRole.BackgroundRole)
                if isinstance(existing, QBrush):
                    self._saved_hover_brush = existing
                item.setBackground(self.DROP_HOVER_BRUSH)

    # -- drag/drop event overrides -------------------------------------

    def dragEnterEvent(self, event):
        if event.mimeData().hasFormat(THUMBNAIL_MIME):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if event.mimeData().hasFormat(THUMBNAIL_MIME):
            target_item = self.itemAt(event.position().toPoint())
            if target_item is not None:
                self._set_drop_hover(self.row(target_item))
                event.acceptProposedAction()
            else:
                self._set_drop_hover(None)
                event.ignore()
        else:
            super().dragMoveEvent(event)

    def dragLeaveEvent(self, event):
        self._set_drop_hover(None)
        super().dragLeaveEvent(event)

    def dropEvent(self, event):
        if not event.mimeData().hasFormat(THUMBNAIL_MIME):
            self._set_drop_hover(None)
            return super().dropEvent(event)
        target_item = self.itemAt(event.position().toPoint())
        self._set_drop_hover(None)
        if target_item is None:
            event.ignore()
            return
        payload = bytes(event.mimeData().data(THUMBNAIL_MIME))
        if not self._handle_thumbnail_drop(target_item, payload):
            event.ignore()
            return
        event.acceptProposedAction()

    @staticmethod
    def decode_thumbnail_payload(payload: bytes) -> list[int] | None:
        """Parse a THUMBNAIL_MIME payload. Returns the row-index list or
        None if the payload is malformed. Exposed (and static) so tests
        can exercise the decode path without constructing a QDropEvent —
        synthetic drop events segfault on PyQt6's offscreen platform."""
        try:
            rows = json.loads(payload.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None
        if not isinstance(rows, list):
            return None
        try:
            return [int(r) for r in rows]
        except (ValueError, TypeError):
            return None

    def _handle_thumbnail_drop(self, target_item, payload: bytes) -> bool:
        """Return True on a successful emit; False if the payload was
        malformed (caller should `event.ignore()`)."""
        target = target_item.data(ROLE_SUBDIR_NAME)
        if not isinstance(target, str):
            target = target_item.text()
        rows = self.decode_thumbnail_payload(payload)
        if rows is None:
            return False
        self.images_dropped.emit(target, rows)
        return True


class SubdirectoryPane(QWidget):
    """Subdirectory list with per-subdir image counts.

    Each row's visible text is `name  (N)`; the canonical name is in
    `ROLE_SUBDIR_NAME`. All other code (controller, selection helpers,
    highlight, set_unmatched_subdirs) reads the canonical name, never the
    display text, so renaming/recounting is purely a display update.
    """

    subdirectory_selected = pyqtSignal(str)
    subdirectories_selected = pyqtSignal(list)
    # Retained for API compatibility — never emitted now that the pane no
    # longer drives splitter / window resizes. The pane stays at its modest
    # minimum and elides long rows; full text is available via tooltip.
    min_width_needed = pyqtSignal(int)
    # Re-emit of `_DropList.images_dropped`: when thumbnails are dragged
    # from the thumbnail pane and dropped onto a row here, the controller
    # listens to this signal and runs the move-with-confirmation flow.
    images_dropped = pyqtSignal(str, list)

    def __init__(self):
        super().__init__()
        self.setMinimumWidth(180)
        self._unmatched_subdirs: set[str] = set()
        self._highlight_color: QColor = QColor(DEFAULT_HIGHLIGHT_COLOR)
        self._counts: dict[str, int] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        header = QLabel("Subdirectories")
        header.setStyleSheet("font-weight: bold;")
        layout.addWidget(header)

        self.dir_list = _DropList()
        self.dir_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        # Truncate long "name (N)" rows with an ellipsis instead of forcing a
        # horizontal scrollbar or pushing the pane wider. The full text is
        # available on hover via the per-item tooltip.
        self.dir_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.dir_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.dir_list.itemSelectionChanged.connect(self._on_selection_changed)
        self.dir_list.images_dropped.connect(self.images_dropped)
        layout.addWidget(self.dir_list)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _name_of(item: QListWidgetItem) -> str:
        """Read the canonical subdir name off the item, falling back to
        the visible text when the item was added without UserRole data."""
        name = item.data(ROLE_SUBDIR_NAME)
        return name if isinstance(name, str) else item.text()

    def _on_selection_changed(self):
        names = [self._name_of(it) for it in self.dir_list.selectedItems()]
        self.subdirectories_selected.emit(names)
        if len(names) == 1:
            self.subdirectory_selected.emit(names[0])

    # ------------------------------------------------------------------
    # Public API: populate, count, highlight
    # ------------------------------------------------------------------

    def set_subdirectories(self, names: list[str]):
        """Replace the list. Counts are wiped — call `set_subdir_counts`
        after the worker loads items to fill them in."""
        self.dir_list.clear()
        self._counts = {}
        for name in names:
            text = _display(name, None)
            item = QListWidgetItem(text)
            item.setData(ROLE_SUBDIR_NAME, name)
            item.setToolTip(text)
            self.dir_list.addItem(item)
        self._apply_highlight()

    def set_subdir_counts(
        self,
        counts: dict[str, int],
        *,
        visible_counts: dict[str, int] | None = None,
    ):
        """Push image counts; each row's display text becomes "name (N)".
        Subdirs missing from `counts` show `(0)`. When `visible_counts`
        is supplied AND differs from `counts` for a subdir, the row reads
        `(visible / total)` instead — used by the View-menu filter on
        the manual side. Full text is mirrored to the tooltip so elided
        rows are readable on hover."""
        self._counts = dict(counts or {})
        self._visible_counts = dict(visible_counts or {})
        self._reapply_display()

    def set_subdir_chips(
        self,
        chips: dict[str, object | None],
        *,
        tooltips: dict[str, str] | None = None,
    ):
        """Push per-subdir aggregate `[MAC]` chips. Pass `None` for a
        subdir (or omit it) to drop the chip from that row — used for
        empty subdirs. `tooltips` is the human-readable description
        from `state_chip.chip_tooltip(...)` and is appended below the
        display text in the tooltip."""
        self._chips = dict(chips or {})
        self._chip_tooltips = dict(tooltips or {})
        self._reapply_display()

    def update_subdir_chip(
        self,
        name: str,
        chip: object | None,
        *,
        tooltip: str | None = None,
        visible_count: int | None = None,
    ):
        """Targeted single-subdir update: mutate just the chip (and
        optionally the visible_count) for `name`, then re-render. Used
        on per-image state changes (manual tag add, caption set, etc.)
        so the chip stays in sync without recomputing every subdir.
        Pass `chip=None` to drop the chip from that row."""
        chips = getattr(self, "_chips", None)
        if chips is None:
            self._chips = {}
        self._chips[name] = chip
        if not hasattr(self, "_chip_tooltips"):
            self._chip_tooltips = {}
        if tooltip is not None:
            self._chip_tooltips[name] = tooltip
        else:
            self._chip_tooltips.pop(name, None)
        if visible_count is not None:
            if not hasattr(self, "_visible_counts"):
                self._visible_counts = {}
            self._visible_counts[name] = visible_count
        self._reapply_display()

    def _reapply_display(self):
        """Re-render every row from the cached counts + chips. Called
        whenever counts, visible counts, or chips change."""
        counts    = getattr(self, "_counts", {})
        visibles  = getattr(self, "_visible_counts", {})
        chips     = getattr(self, "_chips", {})
        chip_tips = getattr(self, "_chip_tooltips", {})
        # Show `(0)` for missing subdirs only after counts have been
        # pushed at least once. Before that (initial set_subdirectories
        # render), keep rows as bare names.
        default = 0 if counts else None
        for i in range(self.dir_list.count()):
            item = self.dir_list.item(i)
            if item is None:
                continue
            name = self._name_of(item)
            count = counts.get(name, default)
            vis   = visibles.get(name)
            chip  = chips.get(name)
            text = _display(name, count, visible_count=vis, chip=chip)
            item.setText(text)
            tip = text
            if chip is not None and name in chip_tips:
                tip = f"{text}\n{chip_tips[name]}"
            item.setToolTip(tip)

    def set_unmatched_subdirs(self, names: set[str]):
        """Color foreground of every subdir item that is in `names` (i.e.
        contains at least one image with unmatched autotag rows)."""
        self._unmatched_subdirs = set(names or [])
        self._apply_highlight()

    def set_highlight_color(self, color):
        c = color if isinstance(color, QColor) else QColor(color)
        if c.isValid():
            self._highlight_color = c
            self._apply_highlight()

    def _apply_highlight(self):
        red_brush = QBrush(self._highlight_color)
        for i in range(self.dir_list.count()):
            item = self.dir_list.item(i)
            if item is None:
                continue
            if self._name_of(item) in self._unmatched_subdirs:
                item.setForeground(red_brush)
            else:
                item.setData(Qt.ItemDataRole.ForegroundRole, None)

    # ------------------------------------------------------------------
    # Selection helpers
    # ------------------------------------------------------------------

    def clear_selection(self):
        self.dir_list.clearSelection()
        self.dir_list.setCurrentRow(-1)

    def get_selected(self) -> str | None:
        items = self.dir_list.selectedItems()
        return self._name_of(items[0]) if items else None

    def get_all_selected(self) -> list[str]:
        return [self._name_of(it) for it in self.dir_list.selectedItems()]

    def select(self, names: list[str], *, quiet: bool = False):
        """Programmatic multi-selection. `quiet=True` skips the
        consolidated signal emission at the end."""
        target = set(names)
        self.dir_list.blockSignals(True)
        self.dir_list.clearSelection()
        for i in range(self.dir_list.count()):
            item = self.dir_list.item(i)
            if self._name_of(item) in target:
                item.setSelected(True)
        self.dir_list.blockSignals(False)
        if quiet:
            return
        final = [self._name_of(self.dir_list.item(i))
                 for i in range(self.dir_list.count())
                 if self.dir_list.item(i).isSelected()]
        self.subdirectories_selected.emit(final)
        if len(final) == 1:
            self.subdirectory_selected.emit(final[0])
