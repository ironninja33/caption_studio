"""Modal dialog for the "Fix image formats..." File menu action.

UI elements (top to bottom):

- Scope picker (recursive / single subdir).
- Dry-run + Deep-verify checkboxes.
- Two stacked determinate progress bars: scan + fix.
- A current-file label under each bar.
- A live log (one line per result).
- Run / Cancel / Close buttons.

On completion fires a QMessageBox.information summary the user has to
acknowledge. Dry-run flips the wording and exposes an "Apply now"
button that re-runs the same scope with dry_run=False.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFontMetrics
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QCheckBox, QPushButton,
    QProgressBar, QPlainTextEdit, QMessageBox, QFrame,
)

from src.utils.image_format_fix_worker import ImageFormatFixWorker


def _elide(text: str, char_budget: int = 80) -> str:
    if len(text) <= char_budget:
        return text
    head = char_budget // 2 - 1
    return text[:head] + "…" + text[-(char_budget - head - 1):]


class ImageFormatFixDialog(QDialog):
    """Run an image-format fix against `root`. Emits no signals — the
    caller can call `was_dirty()` after `exec()` to decide whether to
    trigger an AppController.refresh()."""

    def __init__(self, root: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Fix image formats")
        self.setModal(True)
        self.resize(720, 520)
        self.root = Path(root)
        self._worker: Optional[ImageFormatFixWorker] = None
        self._started_at: Optional[datetime] = None
        self._last_summary: Optional[dict] = None
        self._dirty: bool = False
        self._init_ui()

    def was_dirty(self) -> bool:
        """True if the run actually mutated any files on disk."""
        return self._dirty

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _init_ui(self):
        layout = QVBoxLayout(self)

        # Root label
        root_row = QHBoxLayout()
        root_row.addWidget(QLabel("<b>Root:</b>"))
        self.root_label = QLabel(str(self.root))
        self.root_label.setWordWrap(True)
        root_row.addWidget(self.root_label, stretch=1)
        layout.addLayout(root_row)

        # Options
        opts = QHBoxLayout()
        self.recursive_chk = QCheckBox("Recursive")
        self.recursive_chk.setChecked(True)
        opts.addWidget(self.recursive_chk)
        self.dry_run_chk = QCheckBox("Dry-run (don't modify files)")
        self.dry_run_chk.setChecked(False)
        opts.addWidget(self.dry_run_chk)
        self.deep_chk = QCheckBox("Deep verify (slower; catches truncation)")
        opts.addWidget(self.deep_chk)
        opts.addStretch()
        layout.addLayout(opts)

        # Progress bars
        bars_frame = QFrame()
        bars_frame.setFrameShape(QFrame.Shape.StyledPanel)
        bars = QVBoxLayout(bars_frame)

        bars.addWidget(QLabel("<b>Scan</b>"))
        self.scan_bar = QProgressBar()
        self.scan_bar.setRange(0, 0)
        bars.addWidget(self.scan_bar)
        self.scan_label = QLabel("Idle")
        self.scan_label.setStyleSheet("color: gray;")
        bars.addWidget(self.scan_label)

        bars.addWidget(QLabel("<b>Fix</b>"))
        self.fix_bar = QProgressBar()
        self.fix_bar.setRange(0, 0)
        bars.addWidget(self.fix_bar)
        self.fix_label = QLabel("Idle")
        self.fix_label.setStyleSheet("color: gray;")
        bars.addWidget(self.fix_label)

        layout.addWidget(bars_frame)

        # Live log
        layout.addWidget(QLabel("<b>Log</b>"))
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        layout.addWidget(self.log, stretch=1)

        # Buttons
        btns = QHBoxLayout()
        btns.addStretch()
        self.run_btn = QPushButton("Run")
        self.run_btn.clicked.connect(self._start_run)
        btns.addWidget(self.run_btn)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel)
        btns.addWidget(self.cancel_btn)
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.accept)
        btns.addWidget(self.close_btn)
        layout.addLayout(btns)

    # ------------------------------------------------------------------
    # Run lifecycle
    # ------------------------------------------------------------------

    def _start_run(self):
        if self._worker is not None and self._worker.isRunning():
            return
        # Reset bars + log.
        self.scan_bar.setRange(0, 0)
        self.fix_bar.setRange(0, 0)
        self.fix_bar.setValue(0)
        self.scan_bar.setValue(0)
        self.scan_label.setText("Starting…")
        self.fix_label.setText("Waiting on scan…")
        self.log.clear()
        self._started_at = datetime.now()
        self._last_summary = None

        self.recursive_chk.setEnabled(False)
        self.dry_run_chk.setEnabled(False)
        self.deep_chk.setEnabled(False)
        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.close_btn.setEnabled(False)

        worker = ImageFormatFixWorker(
            self.root,
            recursive=self.recursive_chk.isChecked(),
            dry_run=self.dry_run_chk.isChecked(),
            deep_verify=self.deep_chk.isChecked(),
            parent=self,
        )
        worker.scan_progress.connect(self._on_scan_progress)
        worker.fix_progress.connect(self._on_fix_progress)
        worker.image_fixed.connect(self._on_image_fixed)
        worker.error.connect(self._on_error)
        worker.finished_summary.connect(self._on_finished)
        worker.finished.connect(self._on_thread_done)
        self._worker = worker
        worker.start()

    def _cancel(self):
        if self._worker is not None:
            self._worker.stop()
        self.cancel_btn.setEnabled(False)
        self._append_log("[cancel] requested — finishing in-flight files…")

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_scan_progress(self, done: int, total: int, current: str):
        if total > 0:
            self.scan_bar.setRange(0, total)
            self.scan_bar.setValue(done)
        self.scan_label.setText(f"Scanning {done} / {total} — {_elide(current)}")

    def _on_fix_progress(self, done: int, total: int, current: str):
        if total > 0:
            self.fix_bar.setRange(0, total)
            self.fix_bar.setValue(done)
        self.fix_label.setText(f"Fixing {done} / {total} — {_elide(current)}")

    def _on_image_fixed(self, original: str, final: str, status: str, reason: str):
        if status in ("converted_webp", "renamed", "reencoded_in_place"):
            self._dirty = True
        line = f"[{status}]  {original}"
        if final and final != original:
            line += f" → {final}"
        if reason:
            line += f"  ({reason})"
        self._append_log(line)

    def _on_error(self, path: str, reason: str):
        self._append_log(f"[error]  {path}  ({reason})")

    def _on_finished(self, summary: dict):
        self._last_summary = summary or {}
        elapsed = ""
        if self._started_at is not None:
            delta = datetime.now() - self._started_at
            elapsed = f"  (elapsed {self._fmt_elapsed(delta.total_seconds())})"
        if summary.get("cancelled"):
            self._append_log(f"[cancelled]  no further work{elapsed}")
        else:
            self._append_log(f"[done]{elapsed}")
        self.fix_label.setText("Done.")
        self.scan_label.setText("Done.")
        # Show the user-facing notification.
        self._show_completion_popup()

    def _on_thread_done(self):
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.close_btn.setEnabled(True)
        self.recursive_chk.setEnabled(True)
        self.dry_run_chk.setEnabled(True)
        self.deep_chk.setEnabled(True)
        self._worker = None

    # ------------------------------------------------------------------
    # Notification
    # ------------------------------------------------------------------

    def _show_completion_popup(self):
        s = self._last_summary or {}
        if s.get("cancelled"):
            QMessageBox.information(
                self, "Image format fix",
                "Run cancelled. Files completed before the cancel are saved.",
            )
            return

        fixed_total = (
            s.get("converted_webp", 0)
            + s.get("renamed", 0)
            + s.get("reencoded_in_place", 0)
        )
        would_fix = s.get("would_fix", 0)
        failed = s.get("failed", 0)
        scanned = s.get("scanned", 0)

        if s.get("dry_run"):
            body = (
                f"Dry-run complete.\n\n"
                f"  Scanned: {scanned}\n"
                f"  Would fix: {would_fix}\n"
                f"  Failed: {failed}\n"
            )
            msg = QMessageBox(self)
            msg.setWindowTitle("Image format fix — dry run")
            msg.setIcon(QMessageBox.Icon.Information)
            msg.setText(body)
            apply_btn = msg.addButton("Apply now",
                                      QMessageBox.ButtonRole.AcceptRole)
            close_btn = msg.addButton(QMessageBox.StandardButton.Close)
            msg.exec()
            if msg.clickedButton() is apply_btn:
                # Re-run without dry-run.
                self.dry_run_chk.setChecked(False)
                self._start_run()
            return

        lines = [f"Image format fix complete.\n",
                 f"  {fixed_total} image{'s' if fixed_total != 1 else ''} fixed"]
        if s.get("reencoded_in_place"):
            lines.append(
                f"  - {s['reencoded_in_place']} mislabeled re-encoded "
                f"in place"
            )
        if s.get("converted_webp"):
            lines.append(
                f"  - {s['converted_webp']} WebP file"
                f"{'s' if s['converted_webp'] != 1 else ''} converted"
            )
        if s.get("renamed"):
            lines.append(
                f"  - {s['renamed']} renamed to match content"
            )
        if failed:
            lines.append(f"  - {failed} failed (see log)")
        lines.append(f"\n  Scanned {scanned} files total.")
        QMessageBox.information(
            self, "Image format fix", "\n".join(lines),
        )

    @staticmethod
    def _fmt_elapsed(seconds: float) -> str:
        if seconds < 60:
            return f"{seconds:.1f}s"
        m, s = divmod(int(seconds), 60)
        if m < 60:
            return f"{m}m {s}s"
        h, m = divmod(m, 60)
        return f"{h}h {m}m"

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    def _append_log(self, line: str):
        self.log.appendPlainText(line)

    def reject(self):
        # Prevent closing mid-run.
        if self._worker is not None and self._worker.isRunning():
            self._cancel()
            return
        super().reject()
