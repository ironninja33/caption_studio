import json

from PyQt6.QtWidgets import QWidget, QVBoxLayout, QListView, QAbstractItemView, QMenu
from PyQt6.QtCore import Qt, pyqtSignal, QAbstractListModel, QModelIndex, QMimeData, QPoint
from PyQt6.QtGui import QPixmap, QImageReader, QKeyEvent, QDrag, QPainter, QColor, QFont

from .thumbnail_delegate import (
    ThumbnailDelegate, ThumbnailRole, FilenameRole,
    PreviewRole, SubdirectoryRole, ShowSubdirRole, HasUnmatchedRole,
    ReviewedRole, THUMBNAIL_SIZE,
)
from src.models.caption_item import CaptionItem


# MIME type used to carry a list of source row indices when dragging
# thumbnails. The payload is JSON: `[0, 4, 7]`. Other widgets (e.g. the
# subdirectory pane drop target) import this constant.
THUMBNAIL_MIME = "application/x-caption-studio-thumbnails"

# Pixel size of the drag pixmap. Small on purpose so the cursor
# preview doesn't occlude the subdirectory row being dropped onto.
DRAG_PIXMAP_SIZE = 80


class _ThumbnailListView(QListView):
    """QListView subclass that overrides `startDrag` so the cursor
    pixmap is just a small thumbnail of the first dragged item, with a
    badge `+N` when more than one is selected. The default Qt behavior
    paints the entire row rect (thumbnail + filename + preview text),
    which is too tall and wide to see what's underneath when hovering
    over the subdirectory pane."""

    def startDrag(self, supportedActions):
        sm = self.selectionModel()
        if sm is None:
            return
        indexes = sm.selectedIndexes()
        if not indexes:
            return
        model = self.model()
        if model is None:
            return
        mime = model.mimeData(indexes)
        if mime is None:
            return

        # Use the *first selected row's* thumbnail as the drag preview.
        first = indexes[0]
        thumb = model.data(first, ThumbnailRole)
        if isinstance(thumb, QPixmap) and not thumb.isNull():
            preview = thumb.scaled(
                DRAG_PIXMAP_SIZE, DRAG_PIXMAP_SIZE,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        else:
            preview = QPixmap(DRAG_PIXMAP_SIZE, DRAG_PIXMAP_SIZE)
            preview.fill(QColor(60, 60, 60))

        if len(indexes) > 1:
            # Overlay a "+N" badge in the bottom-right corner.
            painter = QPainter(preview)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            badge = f"+{len(indexes) - 1}"
            font = QFont()
            font.setBold(True)
            font.setPointSize(10)
            painter.setFont(font)
            fm = painter.fontMetrics()
            w = fm.horizontalAdvance(badge) + 8
            h = fm.height() + 2
            x = preview.width() - w - 2
            y = preview.height() - h - 2
            painter.setBrush(QColor(0, 0, 0, 200))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(x, y, w, h, 4, 4)
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(
                x, y, w, h,
                int(Qt.AlignmentFlag.AlignCenter), badge,
            )
            painter.end()

        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.setPixmap(preview)
        drag.setHotSpot(QPoint(preview.width() // 2, preview.height() // 2))
        drag.exec(supportedActions, Qt.DropAction.MoveAction)


class ThumbnailListModel(QAbstractListModel):
    def __init__(self):
        super().__init__()
        self._items: list[dict] = []
        self.show_subdirectory = False

    def rowCount(self, parent=QModelIndex()):
        return len(self._items)

    def data(self, index: QModelIndex, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or index.row() >= len(self._items):
            return None
        item = self._items[index.row()]
        if role == ThumbnailRole:
            if item[ThumbnailRole] is None:
                reader = QImageReader(item["_image_path"])
                reader.setAutoTransform(True)
                reader.setScaledSize(
                    reader.size().scaled(
                        THUMBNAIL_SIZE, THUMBNAIL_SIZE,
                        Qt.AspectRatioMode.KeepAspectRatio,
                    )
                )
                item[ThumbnailRole] = QPixmap.fromImageReader(reader)
            return item[ThumbnailRole]
        if role == FilenameRole:
            return item.get(FilenameRole)
        if role == PreviewRole:
            return item.get(PreviewRole)
        if role == SubdirectoryRole:
            return item.get(SubdirectoryRole)
        if role == ShowSubdirRole:
            return self.show_subdirectory
        if role == HasUnmatchedRole:
            return bool(item.get(HasUnmatchedRole, False))
        if role == ReviewedRole:
            return bool(item.get(ReviewedRole, False))
        return None

    def set_items(self, items: list[CaptionItem]):
        self.beginResetModel()
        self._items.clear()
        for ci in items:
            self._items.append({
                ThumbnailRole: None,
                "_image_path": str(ci.image_path),
                FilenameRole: ci.name,
                PreviewRole: ci.thumbnail_preview,
                SubdirectoryRole: ci.subdirectory,
                HasUnmatchedRole: bool(ci.unmatched_autotags),
                ReviewedRole: False,
            })
        self.endResetModel()

    def update_preview(self, index: int, text: str):
        if 0 <= index < len(self._items):
            self._items[index][PreviewRole] = text
            model_index = self.index(index, 0)
            self.dataChanged.emit(model_index, model_index, [PreviewRole])

    def set_unmatched(self, index: int, has_unmatched: bool):
        if 0 <= index < len(self._items):
            self._items[index][HasUnmatchedRole] = bool(has_unmatched)
            model_index = self.index(index, 0)
            self.dataChanged.emit(model_index, model_index, [HasUnmatchedRole])

    def set_reviewed(self, index: int, reviewed: bool):
        if 0 <= index < len(self._items):
            self._items[index][ReviewedRole] = bool(reviewed)
            model_index = self.index(index, 0)
            self.dataChanged.emit(model_index, model_index, [ReviewedRole])

    def set_all_reviewed(self, by_index: dict[int, bool]):
        """Batch update used after directory load / dataset-wide refresh."""
        if not by_index:
            return
        for idx, val in by_index.items():
            if 0 <= idx < len(self._items):
                self._items[idx][ReviewedRole] = bool(val)
        top = self.index(0, 0)
        bot = self.index(self.rowCount() - 1, 0)
        self.dataChanged.emit(top, bot, [ReviewedRole])

    def any_unmatched_among(self, indices: list[int]) -> bool:
        for idx in indices:
            if 0 <= idx < len(self._items):
                if self._items[idx].get(HasUnmatchedRole):
                    return True
        return False

    # ------------------------------------------------------------------
    # Drag-source plumbing (drop target lives on the subdirectory pane).
    # ------------------------------------------------------------------

    def flags(self, index: QModelIndex):
        base = super().flags(index)
        if index.isValid():
            return base | Qt.ItemFlag.ItemIsDragEnabled
        return base

    def supportedDragActions(self):
        # Always move — copy would duplicate files on disk. Holding Ctrl
        # at drop time is silently treated as a move.
        return Qt.DropAction.MoveAction

    def mimeTypes(self):
        return [THUMBNAIL_MIME]

    def mimeData(self, indexes):
        rows = sorted({i.row() for i in indexes if i.isValid()})
        md = QMimeData()
        md.setData(THUMBNAIL_MIME, json.dumps(rows).encode("utf-8"))
        return md


class ThumbnailPane(QWidget):
    selection_changed = pyqtSignal(list)
    delete_requested = pyqtSignal(list)  # delete IMAGES at these indices
    delete_unmatched_requested = pyqtSignal(list)  # clear unmatched at these indices
    # Mark/unmark review state for the selected images. Per the rules, the
    # controller will silently skip indices whose images aren't yet
    # eligible (no auto event has happened on them).
    mark_reviewed_requested = pyqtSignal(list)
    mark_unreviewed_requested = pyqtSignal(list)

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._model = ThumbnailListModel()
        self._delegate = ThumbnailDelegate()

        self.list_view = _ThumbnailListView()
        self.list_view.setModel(self._model)
        self.list_view.setItemDelegate(self._delegate)
        self.list_view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list_view.setFlow(QListView.Flow.TopToBottom)
        self.list_view.setWrapping(False)
        self.list_view.setResizeMode(QListView.ResizeMode.Adjust)
        self.list_view.setUniformItemSizes(False)
        self.list_view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list_view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list_view.customContextMenuRequested.connect(self._show_context_menu)
        # Drag-source: drop target is the subdirectory pane. The view
        # never accepts internal drops (DragOnly), and the action is
        # always Move.
        self.list_view.setDragEnabled(True)
        self.list_view.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.list_view.setDefaultDropAction(Qt.DropAction.MoveAction)

        self.list_view.selectionModel().selectionChanged.connect(self._on_selection_changed)
        layout.addWidget(self.list_view)

    def keyPressEvent(self, event: QKeyEvent):
        if event.key() == Qt.Key.Key_Delete:
            indices = self.get_selected_indices()
            if indices:
                self.delete_requested.emit(indices)
                return
        if event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up):
            self._move_selection(+1 if event.key() == Qt.Key.Key_Down else -1)
            return
        super().keyPressEvent(event)

    def _move_selection(self, delta: int):
        """Move the thumbnail selection by `delta` (+1 / -1). Clamps to
        list bounds. Replaces any existing multi-selection with a single
        item so the active-item view updates predictably."""
        n = self._model.rowCount()
        if n == 0:
            return
        current = self.list_view.currentIndex().row()
        if current < 0:
            target = 0
        else:
            target = max(0, min(n - 1, current + delta))
        idx = self._model.index(target, 0)
        sm = self.list_view.selectionModel()
        sm.setCurrentIndex(
            idx,
            sm.SelectionFlag.ClearAndSelect,
        )
        self.list_view.scrollTo(idx)

    def _show_context_menu(self, pos):
        indices = self.get_selected_indices()
        if not indices:
            return
        menu = QMenu(self)
        count = len(indices)
        label = f"Delete {count} image{'s' if count > 1 else ''}..."
        delete_action = menu.addAction(label)

        # Only offer the unmatched-clear action when at least one of the
        # selected images actually has unmatched tags — otherwise the menu
        # entry would be a no-op and confusing.
        delete_unmatched_action = None
        if self._model.any_unmatched_among(indices):
            menu.addSeparator()
            n_img = count
            delete_unmatched_action = menu.addAction(
                f"Delete all unmatched tags from {n_img} image"
                f"{'s' if n_img > 1 else ''}"
            )

        menu.addSeparator()
        n_sel = len(indices)
        mark_reviewed_action = menu.addAction(
            f"Mark {n_sel} image{'s' if n_sel > 1 else ''} as reviewed"
        )
        mark_unreviewed_action = menu.addAction(
            f"Mark {n_sel} image{'s' if n_sel > 1 else ''} as unreviewed"
        )

        action = menu.exec(self.list_view.viewport().mapToGlobal(pos))
        if action == delete_action:
            self.delete_requested.emit(indices)
        elif delete_unmatched_action is not None and action == delete_unmatched_action:
            self.delete_unmatched_requested.emit(indices)
        elif action == mark_reviewed_action:
            self.mark_reviewed_requested.emit(indices)
        elif action == mark_unreviewed_action:
            self.mark_unreviewed_requested.emit(indices)

    def _on_selection_changed(self):
        indices = [idx.row() for idx in self.list_view.selectionModel().selectedIndexes()]
        indices.sort()
        self.selection_changed.emit(indices)

    def set_items(self, items: list[CaptionItem]):
        self._model.set_items(items)

    def get_selected_indices(self) -> list[int]:
        indices = [idx.row() for idx in self.list_view.selectionModel().selectedIndexes()]
        indices.sort()
        return indices

    def set_search_mode(self, active: bool):
        self._model.show_subdirectory = active
        self._model.layoutChanged.emit()

    def update_preview(self, index: int, text: str):
        self._model.update_preview(index, text)

    def set_unmatched(self, index: int, has_unmatched: bool):
        self._model.set_unmatched(index, has_unmatched)

    def set_reviewed(self, index: int, reviewed: bool):
        self._model.set_reviewed(index, reviewed)

    def set_all_reviewed(self, by_index: dict[int, bool]):
        self._model.set_all_reviewed(by_index)

    def set_highlight_color(self, color):
        self._delegate.set_highlight_color(color)
        # Re-paint visible rows so the new color takes effect immediately.
        if self._model.rowCount() > 0:
            top = self._model.index(0, 0)
            bot = self._model.index(self._model.rowCount() - 1, 0)
            self._model.dataChanged.emit(top, bot, [HasUnmatchedRole])
