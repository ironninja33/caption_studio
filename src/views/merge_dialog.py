from pathlib import Path

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QListWidget, QAbstractItemView, QTreeWidget, QTreeWidgetItem,
    QRadioButton, QButtonGroup, QCheckBox, QProgressBar,
    QFileDialog, QMessageBox, QHeaderView,
)
from PyQt6.QtCore import pyqtSignal, Qt
from PyQt6.QtGui import QColor, QBrush

from src.models.settings import AppSettings
from src.utils.config import IMAGE_EXTENSIONS


class MergeDialog(QDialog):
    merge_requested = pyqtSignal()

    def __init__(self, subdirectories: list[str], subdir_paths: dict[str, Path],
                 settings: AppSettings, parent=None):
        super().__init__(parent)
        self.subdirectories = subdirectories
        self.subdir_paths = subdir_paths
        self.settings = settings
        self._worker = None
        self.setWindowTitle("Merge Subdirectories")
        self.resize(900, 500)
        self._init_ui()
        self._restore_settings()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        # Three-pane top section
        panes = QHBoxLayout()

        # -- Left pane: subdirectory selection --
        left = QVBoxLayout()
        left.addWidget(QLabel("<b>Subdirectories:</b>"))
        self.subdir_list = QListWidget()
        self.subdir_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        for name in self.subdirectories:
            self.subdir_list.addItem(name)
        self.subdir_list.itemSelectionChanged.connect(self._update_analysis)
        left.addWidget(self.subdir_list)

        btn_row = QHBoxLayout()
        select_all_btn = QPushButton("Select All")
        select_all_btn.clicked.connect(self._on_select_all)
        btn_row.addWidget(select_all_btn)
        select_none_btn = QPushButton("None")
        select_none_btn.clicked.connect(self._on_select_none)
        btn_row.addWidget(select_none_btn)
        left.addLayout(btn_row)
        panes.addLayout(left, stretch=1)

        # -- Middle pane: merge analysis --
        mid = QVBoxLayout()
        mid.addWidget(QLabel("<b>Merge Analysis:</b>"))
        self.analysis_tree = QTreeWidget()
        self.analysis_tree.setHeaderLabels(["Subdirectory", "Status", "Existing", "New", "Conflicts"])
        self.analysis_tree.setRootIsDecorated(False)
        self.analysis_tree.setSortingEnabled(False)
        self.analysis_tree.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        header = self.analysis_tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in range(1, 5):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        mid.addWidget(self.analysis_tree)
        panes.addLayout(mid, stretch=2)

        # -- Right pane: configuration --
        right = QVBoxLayout()
        right.addWidget(QLabel("<b>Output Directory:</b>"))
        self.output_btn = QPushButton("Select...")
        self.output_btn.clicked.connect(self._select_output_directory)
        right.addWidget(self.output_btn)
        self.output_label = QLabel("Not selected")
        self.output_label.setWordWrap(True)
        self.output_label.setStyleSheet("color: gray;")
        right.addWidget(self.output_label)

        right.addSpacing(16)
        right.addWidget(QLabel("<b>Conflict Resolution:</b>"))
        self.overwrite_radio = QRadioButton("Overwrite existing")
        self.keep_radio = QRadioButton("Keep existing")
        self.conflict_group = QButtonGroup(self)
        self.conflict_group.addButton(self.overwrite_radio)
        self.conflict_group.addButton(self.keep_radio)
        self.overwrite_radio.setChecked(True)
        right.addWidget(self.overwrite_radio)
        right.addWidget(self.keep_radio)

        right.addSpacing(16)
        self.delete_chk = QCheckBox("Delete source files\nafter merge")
        right.addWidget(self.delete_chk)

        right.addStretch()
        panes.addLayout(right, stretch=1)

        layout.addLayout(panes)

        # -- Bottom bar: progress + buttons --
        self.progress_bar = QProgressBar()
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)

        self.progress_label = QLabel("")
        self.progress_label.hide()
        layout.addWidget(self.progress_label)

        bottom = QHBoxLayout()
        bottom.addStretch()
        self.merge_btn = QPushButton("Merge")
        self.merge_btn.setStyleSheet("font-weight: bold; padding: 8px 24px;")
        self.merge_btn.clicked.connect(self._on_merge_clicked)
        bottom.addWidget(self.merge_btn)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        bottom.addWidget(self.cancel_btn)
        layout.addLayout(bottom)

    def _restore_settings(self):
        saved_output = self.settings.merge_output_directory
        if saved_output:
            self.output_label.setText(saved_output)
            self.output_label.setStyleSheet("")

        if self.settings.merge_conflict_mode == "keep":
            self.keep_radio.setChecked(True)
        else:
            self.overwrite_radio.setChecked(True)

        self.delete_chk.setChecked(self.settings.merge_delete_source)

    def _select_output_directory(self):
        current = self.output_label.text()
        start = current if current != "Not selected" else ""
        path = QFileDialog.getExistingDirectory(self, "Select Output Directory", start)
        if path:
            self.output_label.setText(path)
            self.output_label.setStyleSheet("")
            self._update_analysis()

    def _on_select_all(self):
        self.subdir_list.selectAll()

    def _on_select_none(self):
        self.subdir_list.clearSelection()

    def _update_analysis(self):
        self.analysis_tree.clear()
        output_dir = self.get_output_directory()
        selected = self.get_selected_subdirectories()

        blue_brush = QBrush(QColor(50, 120, 220))

        for name in selected:
            source_path = self.subdir_paths[name]
            source_images = {
                f.name for f in source_path.iterdir()
                if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            }

            if not output_dir:
                item = QTreeWidgetItem([name, "?", "-", str(len(source_images)), "-"])
                self.analysis_tree.addTopLevelItem(item)
                continue

            target_path = Path(output_dir) / name

            if not target_path.exists():
                item = QTreeWidgetItem([name, "new", "-", str(len(source_images)), "-"])
                for col in range(5):
                    item.setForeground(col, blue_brush)
                self.analysis_tree.addTopLevelItem(item)
            else:
                target_images = {
                    f.name for f in target_path.iterdir()
                    if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
                }
                conflicts = len(source_images & target_images)
                new_count = len(source_images - target_images)
                existing = len(target_images - source_images)
                item = QTreeWidgetItem([
                    name, "merge",
                    str(existing), str(new_count), str(conflicts),
                ])
                self.analysis_tree.addTopLevelItem(item)

    def _on_merge_clicked(self):
        selected = self.get_selected_subdirectories()
        if not selected:
            QMessageBox.warning(self, "Merge", "No subdirectories selected.")
            return
        output = self.get_output_directory()
        if not output:
            QMessageBox.warning(self, "Merge", "No output directory selected.")
            return
        if not Path(output).is_dir():
            QMessageBox.warning(self, "Merge", "Output directory does not exist.")
            return

        # Save settings
        self.settings.merge_output_directory = output
        self.settings.merge_conflict_mode = self.get_conflict_mode()
        self.settings.merge_delete_source = self.is_delete_source()
        self.settings.save()

        # Disable controls
        self.subdir_list.setEnabled(False)
        self.output_btn.setEnabled(False)
        self.overwrite_radio.setEnabled(False)
        self.keep_radio.setEnabled(False)
        self.delete_chk.setEnabled(False)
        self.merge_btn.setEnabled(False)

        # Show progress
        self.progress_bar.setRange(0, 0)
        self.progress_bar.show()
        self.progress_label.show()

        self.merge_requested.emit()

    def _on_merge_progress(self, current: int, total: int):
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(current)
        self.progress_label.setText(f"{current}/{total}")

    def _on_merge_complete(self):
        self.progress_bar.hide()
        self.progress_label.hide()
        QMessageBox.information(self, "Merge", "Merge complete.")
        self.accept()

    def _on_merge_error(self, error_msg: str):
        self.progress_bar.hide()
        self.progress_label.hide()
        QMessageBox.warning(self, "Merge Error", error_msg)
        # Re-enable controls
        self.subdir_list.setEnabled(True)
        self.output_btn.setEnabled(True)
        self.overwrite_radio.setEnabled(True)
        self.keep_radio.setEnabled(True)
        self.delete_chk.setEnabled(True)
        self.merge_btn.setEnabled(True)

    # -- Public API --

    def get_selected_subdirectories(self) -> list[str]:
        return [item.text() for item in self.subdir_list.selectedItems()]

    def get_output_directory(self) -> str:
        text = self.output_label.text()
        return text if text != "Not selected" else ""

    def get_conflict_mode(self) -> str:
        return "keep" if self.keep_radio.isChecked() else "overwrite"

    def is_delete_source(self) -> bool:
        return self.delete_chk.isChecked()
