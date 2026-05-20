from PyQt6.QtWidgets import QWidget, QVBoxLayout
from PyQt6.QtCore import pyqtSignal

from .model_section import ModelSection


class ModelPane(QWidget):
    gemini_run_signal = pyqtSignal(str, str)
    gemini_stop_signal = pyqtSignal()
    hf_run_signal = pyqtSignal(str, str)
    hf_stop_signal = pyqtSignal()

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.gemini_section = ModelSection("Gemini Captioning")
        self.gemini_section.run_signal.connect(self.gemini_run_signal.emit)
        self.gemini_section.stop_signal.connect(self.gemini_stop_signal.emit)
        layout.addWidget(self.gemini_section)

        self.hf_section = ModelSection("HuggingFace Captioning")
        self.hf_section.run_signal.connect(self.hf_run_signal.emit)
        self.hf_section.stop_signal.connect(self.hf_stop_signal.emit)
        self.hf_section.set_status("Not loaded")
        layout.addWidget(self.hf_section)

        layout.addStretch()

    # -- Public API (preserved from previous flat ModelPane) --
    def set_gemini_models(self, models: list[str]):
        self.gemini_section.set_models(models)

    def set_hf_models(self, models: list[str]):
        self.hf_section.set_models(models)

    def set_gemini_prompts(self, prompts: list[str]):
        self.gemini_section.set_prompts(prompts)

    def set_hf_prompts(self, prompts: list[str]):
        self.hf_section.set_prompts(prompts)

    def set_loading(self, provider: str, loading: bool, current: int = 0, total: int = 0):
        section = self._section_for(provider)
        section.set_loading(loading, current, total)

    def set_hf_model_status(self, status: str, is_loaded: bool = False):
        self.hf_section.set_status(status, "ok" if is_loaded else "info")

    def set_caption_error(self, provider: str, message: str):
        section = self._section_for(provider)
        section.set_status(message, "error")

    def _section_for(self, provider: str) -> ModelSection:
        if provider == "gemini":
            return self.gemini_section
        return self.hf_section
