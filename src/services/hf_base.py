from PyQt6.QtCore import QObject, pyqtSignal


class HuggingFaceModelService(QObject):
    """Common interface for HuggingFace model services (captioning, tagging).

    Concrete subclasses load a single model at a time onto the GPU and emit
    `model_loaded` / `model_unloaded` / `load_error` for UI status updates.
    """

    model_loaded = pyqtSignal(str)
    model_unloaded = pyqtSignal()
    load_error = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self._current_model_name: str | None = None

    def is_loaded(self) -> bool:
        raise NotImplementedError

    def get_loaded_model_name(self) -> str | None:
        return self._current_model_name

    def load_model(self, model_name: str):
        raise NotImplementedError

    def unload_model(self):
        raise NotImplementedError
