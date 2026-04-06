from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel, QListWidget, QAbstractItemView
from PyQt6.QtCore import pyqtSignal


class SubdirectoryPane(QWidget):
    subdirectory_selected = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setMinimumWidth(150)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        header = QLabel("Subdirectories")
        header.setStyleSheet("font-weight: bold;")
        layout.addWidget(header)

        self.dir_list = QListWidget()
        self.dir_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.dir_list.currentTextChanged.connect(self._on_selection)
        layout.addWidget(self.dir_list)

    def _on_selection(self, text):
        if text:
            self.subdirectory_selected.emit(text)

    def set_subdirectories(self, names: list[str]):
        self.dir_list.clear()
        self.dir_list.addItems(names)

    def clear_selection(self):
        self.dir_list.clearSelection()
        self.dir_list.setCurrentRow(-1)

    def get_selected(self) -> str | None:
        item = self.dir_list.currentItem()
        return item.text() if item else None
