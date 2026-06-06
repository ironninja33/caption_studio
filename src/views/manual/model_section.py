from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QComboBox, QLabel, QFrame,
    QProgressBar, QSpinBox, QDoubleSpinBox, QCheckBox, QToolButton, QMenu,
)
from PyQt6.QtCore import pyqtSignal, Qt
from PyQt6.QtGui import QAction


# Public target keys for the tagger Run dropdown. Stored as `data` on each
# QAction so the controller decides which item set to feed the worker.
RUN_TARGET_SELECTION = "selection"
RUN_TARGET_CURRENT_SUBDIR = "current_subdir"
RUN_TARGET_UNTAGGED_SUBDIR = "untagged_subdir"
RUN_TARGET_ALL_LOADED = "all_loaded"
RUN_TARGET_UNTAGGED_DATASET = "untagged_dataset"


class ModelSection(QFrame):
    """A reusable framed section with: title, model combo, optional prompt combo,
    status label, run/stop buttons, and progress bar.

    With `kind='tagger'` it also exposes a batch_size spinner, a threshold
    spinner, and two checkboxes (harmonize / hide-unmatched). The two extra
    signals `harmonize_changed(bool)` and `hide_unmatched_changed(bool)` fire
    on toggle.

    Emits `run_signal(model_name, prompt_name)` when the run button is clicked.
    Re-emits the stop button click as `stop_signal()`.
    """

    run_signal = pyqtSignal(str, str)
    stop_signal = pyqtSignal()
    harmonize_changed = pyqtSignal(bool)
    hide_unmatched_changed = pyqtSignal(bool)
    threshold_changed = pyqtSignal(float)
    batch_size_changed = pyqtSignal(int)
    reset_threshold_requested = pyqtSignal()
    # Tagger-only: emitted from each Run-dropdown menu item.
    # (model_name, target_key) — target_key is one of the RUN_TARGET_* consts.
    run_target_signal = pyqtSignal(str, str)

    def __init__(
        self, title: str, *,
        show_prompt: bool = True,
        kind: str = "captioner",  # 'captioner' | 'tagger'
        parent=None,
    ):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self._show_prompt = show_prompt and kind != "tagger"
        self.kind = kind

        layout = QVBoxLayout(self)

        layout.addWidget(QLabel(f"<b>{title}</b>"))

        layout.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        layout.addWidget(self.model_combo)

        if self._show_prompt:
            layout.addWidget(QLabel("Prompt:"))
            self.prompt_combo = QComboBox()
            layout.addWidget(self.prompt_combo)
        else:
            self.prompt_combo = None

        # Tagger-only controls.
        self.batch_size_spin: QSpinBox | None = None
        self.threshold_spin: QDoubleSpinBox | None = None
        self.harmonize_chk: QCheckBox | None = None
        self.hide_unmatched_chk: QCheckBox | None = None
        self.reset_threshold_btn: QPushButton | None = None
        if kind == "tagger":
            row = QHBoxLayout()
            row.addWidget(QLabel("Batch:"))
            self.batch_size_spin = QSpinBox()
            self.batch_size_spin.setRange(1, 64)
            self.batch_size_spin.setValue(4)
            self.batch_size_spin.valueChanged.connect(self.batch_size_changed.emit)
            row.addWidget(self.batch_size_spin)
            row.addWidget(QLabel("Threshold:"))
            self.threshold_spin = QDoubleSpinBox()
            self.threshold_spin.setRange(0.0, 1.0)
            self.threshold_spin.setSingleStep(0.05)
            self.threshold_spin.setDecimals(2)
            self.threshold_spin.setValue(0.35)
            self.threshold_spin.valueChanged.connect(self.threshold_changed.emit)
            row.addWidget(self.threshold_spin)
            self.reset_threshold_btn = QPushButton("↺")
            self.reset_threshold_btn.setToolTip(
                "Reset threshold to the model card's default"
            )
            self.reset_threshold_btn.setFixedWidth(28)
            self.reset_threshold_btn.clicked.connect(
                self.reset_threshold_requested.emit
            )
            row.addWidget(self.reset_threshold_btn)
            row.addStretch()
            layout.addLayout(row)

            self.harmonize_chk = QCheckBox("Harmonize tags")
            self.harmonize_chk.setChecked(True)
            self.harmonize_chk.toggled.connect(self._on_harmonize_toggled)
            layout.addWidget(self.harmonize_chk)

            self.hide_unmatched_chk = QCheckBox("Hide unmatched tags")
            self.hide_unmatched_chk.setChecked(False)
            self.hide_unmatched_chk.toggled.connect(self.hide_unmatched_changed.emit)
            layout.addWidget(self.hide_unmatched_chk)

        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: gray;")
        self.status_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        if kind == "tagger":
            # Run as a QToolButton with a dropdown so the user can pick
            # what set of images to tag. Default action = run on selection
            # (preserves the pre-existing keyboard / left-click behavior).
            self.run_btn = QToolButton()
            self.run_btn.setText("Run")
            self.run_btn.setPopupMode(
                QToolButton.ToolButtonPopupMode.MenuButtonPopup
            )
            menu = QMenu(self.run_btn)
            self._run_actions: dict[str, QAction] = {}
            for target, label, tip in (
                (RUN_TARGET_SELECTION, "Run on selection",
                 "Tag every image currently selected in the thumbnail pane."),
                (RUN_TARGET_CURRENT_SUBDIR, "Run on current subdirectory",
                 "Tag every image in the active subdirectory."),
                (RUN_TARGET_UNTAGGED_SUBDIR,
                 "Run on untagged in subdirectory",
                 "Tag images in the active subdirectory that haven't been "
                 "tagged before (image_processing_state.tagged_at IS NULL)."),
                (RUN_TARGET_ALL_LOADED, "Run on all loaded",
                 "Tag every image in every currently-loaded subdirectory."),
                (RUN_TARGET_UNTAGGED_DATASET,
                 "Run on untagged in dataset",
                 "Tag every loaded image that hasn't been tagged before."),
            ):
                act = QAction(label, self.run_btn)
                act.setData(target)
                act.setToolTip(tip)
                act.triggered.connect(
                    lambda _checked=False, t=target: self._emit_target(t)
                )
                menu.addAction(act)
                self._run_actions[target] = act
            self.run_btn.setMenu(menu)
            self.run_btn.setDefaultAction(self._run_actions[RUN_TARGET_SELECTION])
            layout.addWidget(self.run_btn)
        else:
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

    def _on_harmonize_toggled(self, checked: bool):
        # When harmonize is OFF, hide-unmatched is meaningless — gray it out.
        if self.hide_unmatched_chk is not None:
            self.hide_unmatched_chk.setEnabled(checked)
        self.harmonize_changed.emit(checked)

    # -- Slots --
    def _on_run(self):
        model = self.model_combo.currentText()
        prompt = self.prompt_combo.currentText() if self.prompt_combo else ""
        self.run_signal.emit(model, prompt)

    def _emit_target(self, target_key: str):
        """Tagger-only: dropdown menu item activated. The QToolButton's
        defaultAction-click also routes here via the 'selection' default,
        so this is the single emit point."""
        model = self.model_combo.currentText()
        self.run_target_signal.emit(model, target_key)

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
