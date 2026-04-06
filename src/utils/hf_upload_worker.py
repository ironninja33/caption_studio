import sys
import io
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal


class _SignalStream(io.TextIOBase):
    """Wraps a pyqtSignal to capture stdout writes."""

    def __init__(self, signal):
        super().__init__()
        self._signal = signal
        self._buffer = ""

    def write(self, text):
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line.strip():
                self._signal.emit(line.strip())
        return len(text)

    def flush(self):
        if self._buffer.strip():
            self._signal.emit(self._buffer.strip())
            self._buffer = ""


class HfUploadWorker(QThread):
    log_message = pyqtSignal(str)
    upload_complete = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, repo_id: str, folder_path: Path, token: str,
                 private: bool, num_workers: int = 8):
        super().__init__()
        self.repo_id = repo_id
        self.folder_path = folder_path
        self.token = token
        self.private = private
        self.num_workers = num_workers

    def run(self):
        from huggingface_hub import HfApi

        stream = _SignalStream(self.log_message)
        old_stdout = sys.stdout
        sys.stdout = stream
        try:
            api = HfApi(token=self.token)
            api.upload_large_folder(
                repo_id=self.repo_id,
                folder_path=str(self.folder_path),
                repo_type="dataset",
                private=self.private,
                allow_patterns=[
                    "*.jpg", "*.jpeg", "*.png", "*.gif",
                    "*.bmp", "*.tiff", "*.webp", "*.txt",
                ],
                num_workers=self.num_workers,
                print_report=True,
                print_report_every=15,
            )
            self.upload_complete.emit()
        except Exception as e:
            self.error.emit(str(e))
        finally:
            sys.stdout = old_stdout
            stream.flush()
