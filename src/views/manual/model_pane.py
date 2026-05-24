from PyQt6.QtWidgets import QWidget, QVBoxLayout
from PyQt6.QtCore import pyqtSignal

from .model_section import ModelSection


class ModelPane(QWidget):
    gemini_run_signal = pyqtSignal(str, str)
    gemini_stop_signal = pyqtSignal()
    hf_run_signal = pyqtSignal(str, str)
    hf_stop_signal = pyqtSignal()
    # Tagger-specific signals — (model_name, _ignored_prompt) for run, and
    # parameter change signals so the controller can persist them.
    tagger_run_signal = pyqtSignal(str)
    # New: (model_name, target_key) from the Run-dropdown menu.
    tagger_run_target_signal = pyqtSignal(str, str)
    tagger_stop_signal = pyqtSignal()
    tagger_harmonize_changed = pyqtSignal(bool)
    tagger_hide_unmatched_changed = pyqtSignal(bool)
    tagger_threshold_changed = pyqtSignal(float)
    tagger_batch_size_changed = pyqtSignal(int)
    tagger_reset_threshold = pyqtSignal()
    tagger_model_changed = pyqtSignal(str)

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

        self.tagger_section = ModelSection("HuggingFace Tagging", kind="tagger")
        # Legacy `run_signal` (when prompt combo would fire) is unused for
        # taggers — the QToolButton dropdown emits `run_target_signal` for
        # every action including the default 'selection'.
        self.tagger_section.run_target_signal.connect(
            self.tagger_run_target_signal.emit
        )
        self.tagger_section.stop_signal.connect(self.tagger_stop_signal.emit)
        self.tagger_section.harmonize_changed.connect(
            self.tagger_harmonize_changed.emit
        )
        self.tagger_section.hide_unmatched_changed.connect(
            self.tagger_hide_unmatched_changed.emit
        )
        self.tagger_section.threshold_changed.connect(
            self.tagger_threshold_changed.emit
        )
        self.tagger_section.batch_size_changed.connect(
            self.tagger_batch_size_changed.emit
        )
        self.tagger_section.reset_threshold_requested.connect(
            self.tagger_reset_threshold.emit
        )
        self.tagger_section.model_combo.currentTextChanged.connect(
            self.tagger_model_changed.emit
        )
        self.tagger_section.set_status("Not loaded")
        layout.addWidget(self.tagger_section)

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

    # -- Tagger pane --
    def set_tag_models(self, models: list[str]):
        self.tagger_section.set_models(models)

    def set_tagger_model_status(self, status: str, is_loaded: bool = False):
        self.tagger_section.set_status(status, "ok" if is_loaded else "info")

    def set_tagger_batch_size(self, value: int):
        if self.tagger_section.batch_size_spin is not None:
            self.tagger_section.batch_size_spin.setValue(int(value))

    def set_tagger_threshold(self, value: float, *, card_default_verified: bool = True):
        if self.tagger_section.threshold_spin is not None:
            self.tagger_section.threshold_spin.setValue(float(value))
        if not card_default_verified:
            self.tagger_section.set_status(
                "Default threshold unverified — adjust as needed", "info"
            )

    def set_tagger_harmonize(self, value: bool):
        if self.tagger_section.harmonize_chk is not None:
            self.tagger_section.harmonize_chk.setChecked(bool(value))

    def set_tagger_hide_unmatched(self, value: bool):
        if self.tagger_section.hide_unmatched_chk is not None:
            self.tagger_section.hide_unmatched_chk.setChecked(bool(value))

    def _section_for(self, provider: str) -> ModelSection:
        if provider == "gemini":
            return self.gemini_section
        if provider == "tagger":
            return self.tagger_section
        return self.hf_section
