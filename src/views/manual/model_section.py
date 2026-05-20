from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QPushButton, QComboBox, QLabel, QFrame, QProgressBar,
)
from PyQt6.QtCore import pyqtSignal


class ModelSection(QFrame):
    """A reusable framed section with: title, model combo, optional prompt combo,
    status label, run/stop buttons, and an indeterminate-or-determinate progress
    bar.

    Emits `run_signal(model_name, prompt_name)` when the run button is clicked.
    Re-emits the stop button click as `stop_signal()`.
    """

    run_signal = pyqtSignal(str, str)
    stop_signal = pyqtSignal()

    def __init__(self, title: str, *, show_prompt: bool = True, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self._show_prompt = show_prompt

        layout = QVBoxLayout(self)

        layout.addWidget(QLabel(f"<b>{title}</b>"))

        layout.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        layout.addWidget(self.model_combo)

        if show_prompt:
            layout.addWidget(QLabel("Prompt:"))
            self.prompt_combo = QComboBox()
            layout.addWidget(self.prompt_combo)
        else:
            self.prompt_combo = None

        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: gray;")
        layout.addWidget(self.status_label)

        self.run_btn = QPushButton("Run")
        self.run_btn.clicked.connect(self._on_run)
        layout.addWidget(self.run_btn)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_signal.emit)
        layout.addWidget(self.stop_btn)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.hide()
        layout.addWidget(self.progress)

    # -- Slots --
    def _on_run(self):
        model = self.model_combo.currentText()
        prompt = self.prompt_combo.currentText() if self.prompt_combo else ""
        self.run_signal.emit(model, prompt)

    # -- Public API --
    def set_models(self, models: list[str]):
        self.model_combo.clear()
        self.model_combo.addItems(models)

    def set_prompts(self, prompts: list[str]):
        if self.prompt_combo is None:
            return
        self.prompt_combo.clear()
        self.prompt_combo.addItems(prompts)

    def set_loading(self, loading: bool, current: int = 0, total: int = 0):
        self.run_btn.setEnabled(not loading)
        self.stop_btn.setEnabled(loading)
        if loading:
            if total > 0:
                self.progress.setRange(0, total)
                self.progress.setValue(current)
            else:
                self.progress.setRange(0, 0)
            self.progress.show()
        else:
            self.progress.hide()

    def set_status(self, text: str, kind: str = "info"):
        """kind: 'info' (gray), 'ok' (green), 'error' (red)."""
        self.status_label.setText(text)
        if kind == "ok":
            self.status_label.setStyleSheet("color: green; font-weight: bold;")
        elif kind == "error":
            self.status_label.setStyleSheet("color: red;")
        else:
            self.status_label.setStyleSheet("color: gray;")
