import os
from pathlib import Path

from PyQt6.QtWidgets import QFileDialog

from src.models.settings import AppSettings
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.tag_vocabulary import TagVocabulary
from src.views.main_window import MainWindow
from src.views.manual.manual_view import ManualCaptionerView
from src.views.bulk.bulk_view import BulkCaptionerView
from src.controllers.manual_controller import ManualCaptionerController
from src.controllers.bulk_controller import BulkCaptionerController
from src.controllers.settings_controller import SettingsController


class AppController:
    def __init__(self, main_window: MainWindow):
        self.main_window = main_window

        # Shared models
        self.settings = AppSettings.instance()
        self.directory_model = DirectoryModel()
        self.collection_model = ImageCollectionModel()
        self.tag_vocabulary = TagVocabulary()

        # Create tab views and replace placeholders
        self.manual_view = ManualCaptionerView()
        self.bulk_view = BulkCaptionerView()

        self.main_window.set_manual_view(self.manual_view)
        self.main_window.set_bulk_view(self.bulk_view)

        # Create sub-controllers
        self.manual_controller = ManualCaptionerController(
            self.manual_view,
            self.collection_model,
            self.tag_vocabulary,
            self.directory_model,
            self.settings,
            main_window=self.main_window,
        )
        self.bulk_controller = BulkCaptionerController(
            self.bulk_view,
            self.directory_model,
            self.settings,
        )
        self.settings_controller = SettingsController(self.settings)

        # Wire main-window signals
        self.main_window.open_directory_signal.connect(self.open_directory)
        self.main_window.refresh_signal.connect(self.refresh)
        self.main_window.merge_signal.connect(self.open_merge_dialog)
        self.main_window.upload_hf_signal.connect(self.open_hf_upload_dialog)
        self.main_window.open_settings_signal.connect(self.open_settings)

        # Restore last session directory if available and still exists
        last = self.settings.last_root_directory
        if last and os.path.isdir(last):
            self._load_directory(last)

    # ------------------------------------------------------------------
    # Directory handling
    # ------------------------------------------------------------------

    def refresh(self):
        root = self.directory_model.root_directory
        if not root:
            return
        if self.manual_controller.is_busy():
            return
        self.directory_model.load_root(str(root))
        self.manual_controller.refresh()
        self.bulk_controller.on_directory_loaded()

    def open_directory(self):
        start = self.settings.last_root_directory or ""
        path = QFileDialog.getExistingDirectory(
            self.main_window, "Open Directory", start
        )
        if path:
            self._load_directory(path)

    def _load_directory(self, path: str):
        self.directory_model.load_root(path)
        self.settings.last_root_directory = path
        self.settings.save()
        self.main_window.setWindowTitle(f"Caption Studio: {path}")

        self.manual_controller.on_directory_loaded()
        self.bulk_controller.on_directory_loaded()

    # ------------------------------------------------------------------
    # Merge
    # ------------------------------------------------------------------

    def open_merge_dialog(self):
        from src.views.merge_dialog import MergeDialog
        from src.utils.merge_worker import MergeWorker

        root = self.directory_model.root_directory
        if not root:
            return
        subdirs = self.directory_model.subdirectories
        if not subdirs:
            return

        subdir_paths = {
            name: self.directory_model.get_subdirectory_path(name)
            for name in subdirs
        }

        dialog = MergeDialog(subdirs, subdir_paths, self.settings,
                             parent=self.main_window)

        def on_merge_requested():
            selected = dialog.get_selected_subdirectories()
            source_dirs = [subdir_paths[name] for name in selected]
            output_dir = Path(dialog.get_output_directory())

            worker = MergeWorker(
                source_dirs, output_dir,
                dialog.get_conflict_mode(),
                dialog.is_delete_source(),
            )
            worker.progress.connect(dialog._on_merge_progress)
            worker.merge_complete.connect(dialog._on_merge_complete)
            worker.error.connect(dialog._on_merge_error)
            dialog._worker = worker
            worker.start()

        dialog.merge_requested.connect(on_merge_requested)

        if dialog.exec():
            self.refresh()

    # ------------------------------------------------------------------
    # HuggingFace Upload
    # ------------------------------------------------------------------

    def open_hf_upload_dialog(self):
        from src.views.hf_upload_dialog import HfUploadDialog
        from src.utils.hf_upload_worker import HfUploadWorker

        root = self.directory_model.root_directory
        if not root:
            return

        token = self.settings.hf_api_key
        if not token:
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.warning(
                self.main_window, "Upload",
                "HuggingFace API key not set. Configure it in Settings.",
            )
            return

        dialog = HfUploadDialog(str(root), self.settings,
                                parent=self.main_window)

        def on_upload_requested():
            worker = HfUploadWorker(
                repo_id=dialog.get_repo_id(),
                folder_path=root,
                token=token,
                private=dialog.is_private(),
                num_workers=dialog.get_num_workers(),
            )
            worker.log_message.connect(dialog._on_log_message)
            worker.upload_complete.connect(dialog._on_upload_complete)
            worker.error.connect(dialog._on_upload_error)
            dialog._worker = worker
            worker.start()

        dialog.upload_requested.connect(on_upload_requested)
        dialog.exec()

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    def open_settings(self):
        changed = self.settings_controller.open_dialog(self.main_window)
        if changed:
            self.manual_controller.refresh_settings()
            self.bulk_controller.refresh_settings()
