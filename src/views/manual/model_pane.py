from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QPushButton,
    QComboBox, QLabel, QFrame, QProgressBar,
)
from PyQt6.QtCore import pyqtSignal


class ModelPane(QWidget):
    gemini_run_signal = pyqtSignal(str, str)
    gemini_stop_signal = pyqtSignal()
    hf_run_signal = pyqtSignal(str, str)
    hf_stop_signal = pyqtSignal()

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._build_gemini_section(layout)
        self._build_hf_section(layout)
        layout.addStretch()

    # -- Gemini --
    def _build_gemini_section(self, parent_layout):
        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        fl = QVBoxLayout(frame)

        fl.addWidget(QLabel("<b>Gemini Captioning</b>"))

        fl.addWidget(QLabel("Model:"))
        self.gemini_model_combo = QComboBox()
        fl.addWidget(self.gemini_model_combo)

        fl.addWidget(QLabel("Prompt:"))
        self.gemini_prompt_combo = QComboBox()
        fl.addWidget(self.gemini_prompt_combo)

        self.gemini_status_label = QLabel("")
        self.gemini_status_label.setStyleSheet("color: gray;")
        fl.addWidget(self.gemini_status_label)

        self.gemini_run_btn = QPushButton("Run")
        self.gemini_run_btn.clicked.connect(self._on_gemini_run)
        fl.addWidget(self.gemini_run_btn)

        self.gemini_stop_btn = QPushButton("Stop")
        self.gemini_stop_btn.setEnabled(False)
        self.gemini_stop_btn.clicked.connect(self.gemini_stop_signal.emit)
        fl.addWidget(self.gemini_stop_btn)

        self.gemini_progress = QProgressBar()
        self.gemini_progress.setRange(0, 0)
        self.gemini_progress.setTextVisible(False)
        self.gemini_progress.hide()
        fl.addWidget(self.gemini_progress)

        parent_layout.addWidget(frame)

    # -- HuggingFace --
    def _build_hf_section(self, parent_layout):
        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        fl = QVBoxLayout(frame)

        fl.addWidget(QLabel("<b>HuggingFace Captioning</b>"))

        fl.addWidget(QLabel("Model:"))
        self.hf_model_combo = QComboBox()
        fl.addWidget(self.hf_model_combo)

        fl.addWidget(QLabel("Prompt:"))
        self.hf_prompt_combo = QComboBox()
        fl.addWidget(self.hf_prompt_combo)

        self.hf_status_label = QLabel("Not loaded")
        self.hf_status_label.setStyleSheet("color: gray;")
        fl.addWidget(self.hf_status_label)

        self.hf_run_btn = QPushButton("Run")
        self.hf_run_btn.clicked.connect(self._on_hf_run)
        fl.addWidget(self.hf_run_btn)

        self.hf_stop_btn = QPushButton("Stop")
        self.hf_stop_btn.setEnabled(False)
        self.hf_stop_btn.clicked.connect(self.hf_stop_signal.emit)
        fl.addWidget(self.hf_stop_btn)

        self.hf_progress = QProgressBar()
        self.hf_progress.setRange(0, 0)
        self.hf_progress.setTextVisible(False)
        self.hf_progress.hide()
        fl.addWidget(self.hf_progress)

        parent_layout.addWidget(frame)

    # -- Slots --
    def _on_gemini_run(self):
        model = self.gemini_model_combo.currentText()
        prompt = self.gemini_prompt_combo.currentText()
        self.gemini_run_signal.emit(model, prompt)

    def _on_hf_run(self):
        model = self.hf_model_combo.currentText()
        prompt = self.hf_prompt_combo.currentText()
        self.hf_run_signal.emit(model, prompt)

    # -- Public API --
    def set_gemini_models(self, models: list[str]):
        self.gemini_model_combo.clear()
        self.gemini_model_combo.addItems(models)

    def set_hf_models(self, models: list[str]):
        self.hf_model_combo.clear()
        self.hf_model_combo.addItems(models)

    def set_gemini_prompts(self, prompts: list[str]):
        self.gemini_prompt_combo.clear()
        self.gemini_prompt_combo.addItems(prompts)

    def set_hf_prompts(self, prompts: list[str]):
        self.hf_prompt_combo.clear()
        self.hf_prompt_combo.addItems(prompts)

    def set_loading(self, provider: str, loading: bool, current: int = 0, total: int = 0):
        if provider == "gemini":
            progress = self.gemini_progress
            run_btn = self.gemini_run_btn
            stop_btn = self.gemini_stop_btn
        else:
            progress = self.hf_progress
            run_btn = self.hf_run_btn
            stop_btn = self.hf_stop_btn

        run_btn.setEnabled(not loading)
        stop_btn.setEnabled(loading)

        if loading:
            if total > 0:
                progress.setRange(0, total)
                progress.setValue(current)
            else:
                progress.setRange(0, 0)
            progress.show()
        else:
            progress.hide()

    def set_hf_model_status(self, status: str, is_loaded: bool = False):
        self.hf_status_label.setText(status)
        if is_loaded:
            self.hf_status_label.setStyleSheet("color: green; font-weight: bold;")
        else:
            self.hf_status_label.setStyleSheet("color: gray;")

    def set_caption_error(self, provider: str, message: str):
        label = self.hf_status_label if provider == "hf" else self.gemini_status_label
        label.setText(message)
        label.setStyleSheet("color: red;")
