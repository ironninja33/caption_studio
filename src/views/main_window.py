from PyQt6.QtWidgets import QMainWindow, QTabWidget, QStatusBar, QMenuBar, QWidget
from PyQt6.QtCore import pyqtSignal, QSettings
from PyQt6.QtGui import QAction, QGuiApplication


class MainWindow(QMainWindow):
    open_directory_signal = pyqtSignal()
    refresh_signal = pyqtSignal()
    merge_signal = pyqtSignal()
    upload_hf_signal = pyqtSignal()
    open_settings_signal = pyqtSignal()
    select_untagged_signal = pyqtSignal()              # all subdirs
    select_untagged_current_signal = pyqtSignal()      # current subdir
    select_uncaptioned_signal = pyqtSignal()
    fix_formats_signal = pyqtSignal()
    unmatched_dashboard_signal = pyqtSignal()
    reset_reviews_signal = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Caption Studio")
        self.resize(1600, 900)

        self._init_menu()
        self._init_tabs()
        self._init_status_bar()
        self._load_geometry()

    def _init_menu(self):
        menu_bar = self.menuBar()
        file_menu = menu_bar.addMenu("File")

        open_action = QAction("Open Directory", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.open_directory_signal.emit)
        file_menu.addAction(open_action)

        refresh_action = QAction("Refresh", self)
        refresh_action.setShortcut("F5")
        refresh_action.triggered.connect(self.refresh_signal.emit)
        file_menu.addAction(refresh_action)

        merge_action = QAction("Merge Subdirectories...", self)
        merge_action.triggered.connect(self.merge_signal.emit)
        file_menu.addAction(merge_action)

        upload_hf_action = QAction("Upload to HuggingFace...", self)
        upload_hf_action.triggered.connect(self.upload_hf_signal.emit)
        file_menu.addAction(upload_hf_action)

        file_menu.addSeparator()

        # Manual-tab-only actions.
        self.action_select_untagged = QAction("Select all untagged images", self)
        self.action_select_untagged.triggered.connect(self.select_untagged_signal.emit)
        file_menu.addAction(self.action_select_untagged)

        self.action_select_untagged_current = QAction(
            "Select untagged images in current subdirectory", self,
        )
        self.action_select_untagged_current.triggered.connect(
            self.select_untagged_current_signal.emit
        )
        file_menu.addAction(self.action_select_untagged_current)

        # Bulk-tab-only action.
        self.action_select_uncaptioned = QAction(
            "Select all uncaptioned images", self,
        )
        self.action_select_uncaptioned.triggered.connect(
            self.select_uncaptioned_signal.emit
        )
        file_menu.addAction(self.action_select_uncaptioned)

        file_menu.addSeparator()

        self.action_reset_reviews = QAction("Reset all reviews in dataset…", self)
        self.action_reset_reviews.setToolTip(
            "Clear the 'reviewed' badge from every loaded image so you can "
            "do another review pass. Auto-event timestamps (autotagged_at / "
            "autocaptioned_at) are unchanged."
        )
        self.action_reset_reviews.triggered.connect(self.reset_reviews_signal.emit)
        file_menu.addAction(self.action_reset_reviews)

        self.action_unmatched_dashboard = QAction("Unmatched tags…", self)
        self.action_unmatched_dashboard.setToolTip(
            "Open a dialog listing every unmatched autotag in the current "
            "dataset, with one-click triage actions (accept, map, ignore, "
            "delete from all)."
        )
        self.action_unmatched_dashboard.triggered.connect(
            self.unmatched_dashboard_signal.emit
        )
        file_menu.addAction(self.action_unmatched_dashboard)

        file_menu.addSeparator()

        fix_formats_action = QAction("Fix image formats...", self)
        fix_formats_action.triggered.connect(self.fix_formats_signal.emit)
        fix_formats_action.setToolTip(
            "Scan the current root for images whose extension disagrees "
            "with their actual format (e.g. .jpg files that are really WebP) "
            "and rewrite them so strict-extension viewers can decode them. "
            "Also converts .webp files to .jpg / .png."
        )
        file_menu.addAction(fix_formats_action)

        file_menu.addSeparator()

        settings_action = QAction("Settings", self)
        settings_action.triggered.connect(self.open_settings_signal.emit)
        file_menu.addAction(settings_action)

    def _init_tabs(self):
        self.tab_widget = QTabWidget()
        self.setCentralWidget(self.tab_widget)

        self.manual_view = QWidget()
        self.bulk_view = QWidget()
        self.tab_widget.addTab(self.manual_view, "Manual Captioner")
        self.tab_widget.addTab(self.bulk_view, "Bulk Captioner")

        self.tab_widget.currentChanged.connect(self._on_tab_changed)
        # Apply visibility for the initially-selected tab.
        self._on_tab_changed(self.tab_widget.currentIndex())

    def _on_tab_changed(self, index: int):
        """Show autotag-select menu items only on the Manual tab; show
        'Select uncaptioned' only on the Bulk tab. The actions are owned by
        the main window — toggled, not duplicated."""
        is_manual = index == self.tab_widget.indexOf(self.manual_view)
        self.action_select_untagged.setVisible(is_manual)
        self.action_select_untagged_current.setVisible(is_manual)
        self.action_unmatched_dashboard.setVisible(is_manual)
        self.action_reset_reviews.setVisible(is_manual)
        self.action_select_uncaptioned.setVisible(not is_manual)

    def set_manual_view(self, widget):
        index = self.tab_widget.indexOf(self.manual_view)
        self.tab_widget.removeTab(index)
        self.manual_view = widget
        self.tab_widget.insertTab(index, self.manual_view, "Manual Captioner")
        self.tab_widget.setCurrentIndex(index)

    def set_bulk_view(self, widget):
        index = self.tab_widget.indexOf(self.bulk_view)
        self.tab_widget.removeTab(index)
        self.bulk_view = widget
        self.tab_widget.insertTab(index, self.bulk_view, "Bulk Captioner")

    def _init_status_bar(self):
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self._status_label = _make_status_label()
        self.status_bar.addPermanentWidget(self._status_label)

    def update_status_bar(
        self,
        total: int,
        displayed: int,
        selected: int,
        char_count: int,
        *,
        tagged: int = 0,
        captioned: int = 0,
    ):
        self._status_label.setText(
            f"Total: {total}  |  Tagged: {tagged}  |  Captioned: {captioned}  |  "
            f"Displayed: {displayed}  |  Selected: {selected}  |  "
            f"Characters: {char_count}"
        )

    def _load_geometry(self):
        settings = QSettings("ImagePreprocessing", "CaptionStudio")
        geometry = settings.value("geometry")
        if geometry:
            self.restoreGeometry(geometry)
        else:
            self._center_window()

    def _save_geometry(self):
        settings = QSettings("ImagePreprocessing", "CaptionStudio")
        settings.setValue("geometry", self.saveGeometry())

    def _center_window(self):
        screen = QGuiApplication.primaryScreen().availableGeometry()
        size = self.geometry()
        self.move(
            (screen.width() - size.width()) // 2,
            (screen.height() - size.height()) // 2,
        )

    def closeEvent(self, event):
        self._save_geometry()
        if hasattr(self.bulk_view, 'save_state'):
            self.bulk_view.save_state()
        super().closeEvent(event)


def _make_status_label():
    from PyQt6.QtWidgets import QLabel
    label = QLabel(
        "Total: 0  |  Tagged: 0  |  Captioned: 0  |  "
        "Displayed: 0  |  Selected: 0  |  Characters: 0"
    )
    return label
