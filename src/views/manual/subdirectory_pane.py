from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel, QListWidget, QAbstractItemView
from PyQt6.QtCore import pyqtSignal


class SubdirectoryPane(QWidget):
    """Subdirectory list. Supports extended selection so a future controller
    can load the union of selected subdirs; today only one signal,
    `subdirectory_selected`, is consumed and it fires when exactly one item is
    selected.
    """

    subdirectory_selected = pyqtSignal(str)
    subdirectories_selected = pyqtSignal(list)

    def __init__(self):
        super().__init__()
        self.setMinimumWidth(150)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        header = QLabel("Subdirectories")
        header.setStyleSheet("font-weight: bold;")
        layout.addWidget(header)

        self.dir_list = QListWidget()
        self.dir_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.dir_list.itemSelectionChanged.connect(self._on_selection_changed)
        layout.addWidget(self.dir_list)

    def _on_selection_changed(self):
        names = [item.text() for item in self.dir_list.selectedItems()]
        # Always announce the full set; single-select consumers get a separate
        # signal when exactly one item is selected so they don't have to filter.
        self.subdirectories_selected.emit(names)
        if len(names) == 1:
            self.subdirectory_selected.emit(names[0])

    def set_subdirectories(self, names: list[str]):
        self.dir_list.clear()
        self.dir_list.addItems(names)

    def clear_selection(self):
        self.dir_list.clearSelection()
        self.dir_list.setCurrentRow(-1)

    def get_selected(self) -> str | None:
        items = self.dir_list.selectedItems()
        return items[0].text() if items else None

    def get_all_selected(self) -> list[str]:
        return [item.text() for item in self.dir_list.selectedItems()]
