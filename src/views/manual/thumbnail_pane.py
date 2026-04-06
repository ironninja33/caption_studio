from PyQt6.QtWidgets import QWidget, QVBoxLayout, QListView, QAbstractItemView, QMenu
from PyQt6.QtCore import Qt, pyqtSignal, QAbstractListModel, QModelIndex
from PyQt6.QtGui import QPixmap, QImageReader, QKeyEvent

from .thumbnail_delegate import (
    ThumbnailDelegate, ThumbnailRole, FilenameRole,
    PreviewRole, SubdirectoryRole, ShowSubdirRole, THUMBNAIL_SIZE,
)
from src.models.caption_item import CaptionItem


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
            })
        self.endResetModel()

    def update_preview(self, index: int, text: str):
        if 0 <= index < len(self._items):
            self._items[index][PreviewRole] = text
            model_index = self.index(index, 0)
            self.dataChanged.emit(model_index, model_index, [PreviewRole])


class ThumbnailPane(QWidget):
    selection_changed = pyqtSignal(list)
    delete_requested = pyqtSignal(list)  # list of selected indices

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._model = ThumbnailListModel()
        self._delegate = ThumbnailDelegate()

        self.list_view = QListView()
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

        self.list_view.selectionModel().selectionChanged.connect(self._on_selection_changed)
        layout.addWidget(self.list_view)

    def keyPressEvent(self, event: QKeyEvent):
        if event.key() == Qt.Key.Key_Delete:
            indices = self.get_selected_indices()
            if indices:
                self.delete_requested.emit(indices)
                return
        super().keyPressEvent(event)

    def _show_context_menu(self, pos):
        indices = self.get_selected_indices()
        if not indices:
            return
        menu = QMenu(self)
        count = len(indices)
        label = f"Delete {count} image{'s' if count > 1 else ''}..."
        delete_action = menu.addAction(label)
        action = menu.exec(self.list_view.viewport().mapToGlobal(pos))
        if action == delete_action:
            self.delete_requested.emit(indices)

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
