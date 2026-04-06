import os
from pathlib import Path

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QLineEdit, QCheckBox, QProgressBar, QTextEdit, QSpinBox,
)
from PyQt6.QtCore import pyqtSignal

from src.models.settings import AppSettings
from src.utils.config import IMAGE_EXTENSIONS


class HfUploadDialog(QDialog):
    upload_requested = pyqtSignal()

    def __init__(self, upload_path: str, settings: AppSettings, parent=None):
        super().__init__(parent)
        self.upload_path = upload_path
        self.settings = settings
        self._worker = None
        self.setWindowTitle("Upload to HuggingFace")
        self.resize(600, 400)
        self._init_ui()
        self._restore_settings()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel("<b>Repository ID:</b>"))
        self.repo_id_entry = QLineEdit()
        self.repo_id_entry.setPlaceholderText("username/dataset-name")
        layout.addWidget(self.repo_id_entry)

        self.private_chk = QCheckBox("Private dataset")
        self.private_chk.setChecked(True)
        layout.addWidget(self.private_chk)

        workers_row = QHBoxLayout()
        workers_row.addWidget(QLabel("Workers:"))
        self.workers_spin = QSpinBox()
        self.workers_spin.setMinimum(1)
        self.workers_spin.setMaximum(os.cpu_count() or 16)
        self.workers_spin.setValue(8)
        self.workers_spin.setToolTip(
            "Lower values are more reliable on slow/unstable connections"
        )
        workers_row.addWidget(self.workers_spin)
        workers_row.addStretch()
        layout.addLayout(workers_row)

        layout.addSpacing(8)
        path_label = QLabel(f"Upload path: <b>{self.upload_path}</b>")
        path_label.setWordWrap(True)
        layout.addWidget(path_label)

        stats = self._compute_stats()
        stats_label = QLabel(
            f"{stats['subdirs']} subdirectories | "
            f"{stats['images']} images | "
            f"{stats['total_files']} total files to upload"
        )
        stats_label.setStyleSheet("color: gray;")
        layout.addWidget(stats_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)

        self.log_pane = QTextEdit()
        self.log_pane.setReadOnly(True)
        self.log_pane.hide()
        layout.addWidget(self.log_pane)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.upload_btn = QPushButton("Upload")
        self.upload_btn.setStyleSheet("font-weight: bold; padding: 8px 24px;")
        self.upload_btn.clicked.connect(self._on_upload_clicked)
        btn_row.addWidget(self.upload_btn)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.cancel_btn)
        layout.addLayout(btn_row)

    def _compute_stats(self) -> dict:
        root = Path(self.upload_path)
        subdirs = 0
        images = 0
        captions = 0
        for d in sorted(root.iterdir()):
            if not d.is_dir() or d.name.startswith("."):
                continue
            subdirs += 1
            for f in d.iterdir():
                if f.is_file():
                    if f.suffix.lower() in IMAGE_EXTENSIONS:
                        images += 1
                    elif f.suffix.lower() == ".txt":
                        captions += 1
        return {"subdirs": subdirs, "images": images, "total_files": images + captions}

    def _restore_settings(self):
        saved_repo = self.settings.hf_upload_repo_id
        if saved_repo:
            self.repo_id_entry.setText(saved_repo)
        self.private_chk.setChecked(self.settings.hf_upload_private)
        self.workers_spin.setValue(self.settings.hf_upload_workers)

    def _on_upload_clicked(self):
        repo_id = self.get_repo_id()
        if not repo_id or "/" not in repo_id:
            self.log_pane.show()
            self.log_pane.append(
                '<span style="color: red;">Repository ID must be in format "owner/name".</span>'
            )
            return

        # Save settings
        self.settings.hf_upload_repo_id = repo_id
        self.settings.hf_upload_private = self.is_private()
        self.settings.hf_upload_workers = self.get_num_workers()
        self.settings.save()

        # Disable controls
        self.repo_id_entry.setEnabled(False)
        self.private_chk.setEnabled(False)
        self.workers_spin.setEnabled(False)
        self.upload_btn.setEnabled(False)

        # Show progress and log
        self.progress_bar.show()
        self.log_pane.show()
        self.log_pane.append("Starting upload...")

        self.upload_requested.emit()

    def _on_log_message(self, message: str):
        self.log_pane.append(message)

    def _on_upload_complete(self):
        self.progress_bar.hide()
        self.log_pane.append('<b style="color: green;">Upload complete!</b>')
        self.upload_btn.setText("Close")
        self.upload_btn.setEnabled(True)
        self.upload_btn.clicked.disconnect()
        self.upload_btn.clicked.connect(self.accept)
        self.cancel_btn.hide()

    def _on_upload_error(self, error_msg: str):
        self.progress_bar.hide()
        self.log_pane.append(f'<span style="color: red;">Error: {error_msg}</span>')
        # Re-enable controls for retry
        self.repo_id_entry.setEnabled(True)
        self.private_chk.setEnabled(True)
        self.workers_spin.setEnabled(True)
        self.upload_btn.setEnabled(True)

    # -- Public API --

    def get_repo_id(self) -> str:
        return self.repo_id_entry.text().strip()

    def is_private(self) -> bool:
        return self.private_chk.isChecked()

    def get_num_workers(self) -> int:
        return self.workers_spin.value()
