from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QLineEdit, QCheckBox, QPushButton, QLabel,
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QPixmap, QResizeEvent

from .subdirectory_pane import SubdirectoryPane
from .thumbnail_pane import ThumbnailPane
from .caption_pane import CaptionPane
from .model_pane import ModelPane


class ScalableImageLabel(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background-color: #333;")
        self._pixmap = None

    def set_pixmap(self, pixmap):
        self._pixmap = pixmap
        self.update_display()

    def resizeEvent(self, event: QResizeEvent):
        self.update_display()
        super().resizeEvent(event)

    def update_display(self):
        if self._pixmap and not self._pixmap.isNull():
            scaled = self._pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            super().setPixmap(scaled)
        else:
            super().clear()


class ManualCaptionerView(QWidget):
    search_signal = pyqtSignal(str, bool)
    reset_search_signal = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._init_ui()

    def _init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(5, 5, 5, 5)

        # -- Search bar --
        search_layout = QHBoxLayout()
        self.search_bar = QLineEdit()
        self.search_bar.setPlaceholderText("Search captions...")
        self.search_bar.returnPressed.connect(self._on_search)
        search_layout.addWidget(self.search_bar)

        self.restrict_checkbox = QCheckBox("Restrict to subdirectory")
        search_layout.addWidget(self.restrict_checkbox)

        self.search_button = QPushButton("Search")
        self.search_button.clicked.connect(self._on_search)
        search_layout.addWidget(self.search_button)

        self.reset_button = QPushButton("Reset")
        self.reset_button.clicked.connect(self._on_reset)
        search_layout.addWidget(self.reset_button)

        main_layout.addLayout(search_layout)

        # -- Main splitter --
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(self.splitter, stretch=1)

        # Pane 1: Subdirectories
        self.subdirectory_pane = SubdirectoryPane()
        self.splitter.addWidget(self.subdirectory_pane)

        # Pane 2: Thumbnails
        self.thumbnail_pane = ThumbnailPane()
        self.splitter.addWidget(self.thumbnail_pane)

        # Pane 3: Image + Caption (vertical split)
        center_splitter = QSplitter(Qt.Orientation.Vertical)
        self.image_label = ScalableImageLabel()
        center_splitter.addWidget(self.image_label)
        self.caption_pane = CaptionPane()
        center_splitter.addWidget(self.caption_pane)
        center_splitter.setSizes([350, 350])
        self.splitter.addWidget(center_splitter)

        # Pane 4: Model
        self.model_pane = ModelPane()
        self.splitter.addWidget(self.model_pane)

        self.splitter.setSizes([170, 220, 550, 280])


    def _on_search(self):
        pattern = self.search_bar.text()
        restrict = self.restrict_checkbox.isChecked()
        self.search_signal.emit(pattern, restrict)

    def _on_reset(self):
        self.search_bar.clear()
        self.reset_search_signal.emit()

    def display_image(self, image_path):
        if image_path:
            pixmap = QPixmap(str(image_path))
            if not pixmap.isNull():
                self.image_label.set_pixmap(pixmap)
            else:
                self.image_label.setText("Failed to load image")
        else:
            self.image_label.set_pixmap(None)

