import threading
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal


class GeminiCaptionWorker(QThread):
    """Captions one or more images via Gemini single-image API."""

    progress = pyqtSignal(int, int)
    image_completed = pyqtSignal(int, str)  # index_in_selection, caption
    error = pyqtSignal(int, str)  # index_in_selection, error_message

    def __init__(self, gemini_service, items, model_name: str, prompt_text: str,
                 parent=None):
        super().__init__(parent)
        self.gemini_service = gemini_service
        self.items = items  # list of CaptionItem
        self.model_name = model_name
        self.prompt_text = prompt_text
        self._stop = False

    def run(self):
        total = len(self.items)
        for i, item in enumerate(self.items):
            if self._stop:
                break
            try:
                caption = self.gemini_service.predict(
                    item.image_path, self.model_name, self.prompt_text
                )
                self.image_completed.emit(i, caption)
            except Exception as e:
                self.error.emit(i, str(e))
            self.progress.emit(i + 1, total)

    def stop(self):
        self._stop = True


class HuggingFaceCaptionWorker(QThread):
    """Loads HF model if needed, then captions one or more images."""

    progress = pyqtSignal(int, int)
    image_completed = pyqtSignal(int, str)
    error = pyqtSignal(int, str)
    model_load_failed = pyqtSignal(str)

    def __init__(self, hf_service, items, prompt_text: str,
                 model_name: str | None = None, parent=None):
        super().__init__(parent)
        self.hf_service = hf_service
        self.items = items
        self.prompt_text = prompt_text
        self.model_name = model_name
        self._stop_event = threading.Event()

    def run(self):
        # Phase 1: Load model if needed
        if self.model_name is not None:
            if self._stop_event.is_set():
                return
            try:
                self.hf_service.load_model(self.model_name)
            except Exception as e:
                self.model_load_failed.emit(str(e))
                return
        # Phase 2: Caption images
        total = len(self.items)
        for i, item in enumerate(self.items):
            if self._stop_event.is_set():
                break
            try:
                caption = self.hf_service.predict(item.image_path, self.prompt_text)
                self.image_completed.emit(i, caption)
            except Exception as e:
                self.error.emit(i, str(e))
            self.progress.emit(i + 1, total)

    def stop(self):
        self._stop_event.set()


class BatchWorker(QThread):
    """Runs GeminiBatchWorkflow.run() in background."""

    log_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(int, int)
    status_signal = pyqtSignal(str, str)
    finished_signal = pyqtSignal()

    def __init__(
        self,
        workflow,
        input_dirs,
        output_root,
        prompts,
        resume_file,
        job_dir,
        merge_captions,
        delete_on_completion,
        fallback_only=False,
        uncaptioned_only=False,
    ):
        super().__init__()
        self.workflow = workflow
        self.input_dirs = input_dirs
        self.output_root = output_root
        self.prompts = prompts
        self.resume_file = resume_file
        self.job_dir = job_dir
        self.merge_captions = merge_captions
        self.delete_on_completion = delete_on_completion
        self.fallback_only = fallback_only
        self.uncaptioned_only = uncaptioned_only

        self.workflow.log_callback = self.log_signal.emit
        self.workflow.progress_callback = self.progress_signal.emit
        self.workflow.status_callback = self.status_signal.emit

    def run(self):
        self.workflow.run(
            self.input_dirs,
            self.output_root,
            self.prompts,
            resume_file=self.resume_file,
            job_dir=self.job_dir,
            merge_captions=self.merge_captions,
            delete_on_completion=self.delete_on_completion,
            fallback_only=self.fallback_only,
            uncaptioned_only=self.uncaptioned_only,
        )
        self.finished_signal.emit()
