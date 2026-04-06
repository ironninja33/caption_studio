from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QSplitter, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QPlainTextEdit, QMenu, QInputDialog,
    QAbstractItemView, QCompleter,
)
from PyQt6.QtCore import Qt, pyqtSignal, QStringListModel, QTimer


class CaptionPane(QWidget):
    tag_added = pyqtSignal(str)
    tag_removed = pyqtSignal(int)
    tag_renamed = pyqtSignal(int, str)
    tag_rename_all = pyqtSignal(str, str)
    tag_reordered = pyqtSignal(int, int)
    caption_changed = pyqtSignal(str)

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
        self.tag_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tag_list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.tag_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tag_list.customContextMenuRequested.connect(self._tag_context_menu)
        self.tag_list.model().rowsMoved.connect(self._on_rows_moved)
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
        caption_layout.addWidget(self.caption_edit)

        splitter.addWidget(caption_widget)
        splitter.setSizes([300, 200])

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Delete and self.tag_list.hasFocus():
            row = self.tag_list.currentRow()
            if row >= 0:
                self.tag_removed.emit(row)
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

    def _tag_context_menu(self, pos):
        item = self.tag_list.itemAt(pos)
        if not item:
            return
        row = self.tag_list.row(item)
        old_name = item.text()

        menu = QMenu(self)
        rename_action = menu.addAction("Rename")
        rename_all_action = menu.addAction("Rename All in Dataset")
        delete_action = menu.addAction("Delete")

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

    def set_completer_model(self, model: QStringListModel):
        self._completer.setModel(model)

    def set_tags(self, tags: list[str]):
        self.tag_list.blockSignals(True)
        self.tag_list.clear()
        for tag in tags:
            self.tag_list.addItem(tag)
        self.tag_list.blockSignals(False)

    def set_caption(self, text: str):
        self.caption_edit.blockSignals(True)
        self.caption_edit.setPlainText(text)
        self.caption_edit.blockSignals(False)

    def set_caption_enabled(self, enabled: bool):
        self.caption_edit.setEnabled(enabled)

    def clear(self):
        self.tag_list.blockSignals(True)
        self.tag_list.clear()
        self.tag_list.blockSignals(False)
        self.caption_edit.blockSignals(True)
        self.caption_edit.clear()
        self.caption_edit.blockSignals(False)
