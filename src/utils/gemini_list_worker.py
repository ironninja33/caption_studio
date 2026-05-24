from PyQt6.QtCore import QThread, pyqtSignal

from src.services.gemini_service import GeminiService


class GeminiListWorker(QThread):
    """Calls `client.models.list()` off the main thread."""

    done = pyqtSignal(list)
    failed = pyqtSignal(str)

    def __init__(self, api_key: str, parent=None):
        super().__init__(parent)
        self.api_key = api_key

    def run(self):
        try:
            service = GeminiService(self.api_key)
            models = service.list_models()
        except Exception as e:
            self.failed.emit(str(e))
            return
        self.done.emit(models)
