import json

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QComboBox, QLabel, QFrame, QTextEdit, QProgressBar,
    QListWidget, QAbstractItemView, QListWidgetItem,
    QCheckBox, QFileDialog,
)
from PyQt6.QtCore import Qt, pyqtSignal, QSettings
from PyQt6.QtGui import QBrush, QColor


# Item-data role: the canonical subdir name. Display text is `"name  (N)"`
# once counts are pushed via set_subdir_counts; the bare name lives here so
# selection / captioned-highlight lookups don't have to parse counts back out.
ROLE_SUBDIR_NAME = Qt.ItemDataRole.UserRole + 1


def _display(
    name: str,
    count: int | None,
    *,
    visible_count: int | None = None,
    chip: object | None = None,
) -> str:
    """`name`, `name  (N)`, `name  (visible / total)`, optionally with
    `  [MAC]` appended. Empty subdirs (count == 0) get no chip."""
    if count is None:
        return name
    if visible_count is not None and visible_count != count:
        body = f"{name}  ({visible_count} / {count})"
    else:
        body = f"{name}  ({count})"
    if chip is not None and count > 0:
        body = f"{body}  {chip}"
    return body


class BulkCaptionerView(QWidget):
    run_signal = pyqtSignal()
    stop_signal = pyqtSignal()
    resume_selected = pyqtSignal(str)
    resume_cleared = pyqtSignal()
    output_selected = pyqtSignal(str)
    uncaptioned_filter_toggled = pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self.settings = QSettings("ImagePreprocessing", "BulkCaptioner")
        self._resume_file: str | None = None
        self._init_ui()

    def _init_ui(self):
        main_layout = QHBoxLayout(self)

        # -- Left panel: subdirectory selection --
        left_panel = QFrame()
        left_panel.setFrameShape(QFrame.Shape.StyledPanel)
        left_panel.setMaximumWidth(400)
        left_layout = QVBoxLayout(left_panel)

        left_layout.addWidget(QLabel("<b>Input Selection</b>"))
        left_layout.addWidget(QLabel("Subdirectories (Ctrl+Click to select multiple):"))

        self.dir_list = QListWidget()
        self.dir_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        left_layout.addWidget(self.dir_list)

        main_layout.addWidget(left_panel)

        # -- Right panel: config + logs --
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        # Config
        config_frame = QFrame()
        config_frame.setFrameShape(QFrame.Shape.StyledPanel)
        config_layout = QVBoxLayout(config_frame)

        config_layout.addWidget(QLabel("<b>Configuration</b>"))

        # Model
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(250)
        self.model_combo.setSizePolicy(self.model_combo.sizePolicy().horizontalPolicy(), self.model_combo.sizePolicy().verticalPolicy())
        model_row.addWidget(self.model_combo, stretch=1)
        config_layout.addLayout(model_row)

        # Settings checkboxes
        settings_row = QHBoxLayout()
        self.delete_chk = QCheckBox("Delete remote files on completion")
        self.delete_chk.setChecked(self.settings.value("delete_on_completion", False, type=bool))
        self.delete_chk.toggled.connect(lambda c: self.settings.setValue("delete_on_completion", c))
        settings_row.addWidget(self.delete_chk)
        self.fallback_only_chk = QCheckBox("Only caption images with fallback captions")
        self.fallback_only_chk.setChecked(False)
        settings_row.addWidget(self.fallback_only_chk)
        self.only_uncaptioned_chk = QCheckBox("Only caption uncaptioned images")
        self.only_uncaptioned_chk.setChecked(
            self.settings.value("only_uncaptioned", False, type=bool)
        )
        self.only_uncaptioned_chk.toggled.connect(
            lambda c: self.settings.setValue("only_uncaptioned", c)
        )
        self.only_uncaptioned_chk.toggled.connect(
            self.uncaptioned_filter_toggled.emit
        )
        settings_row.addWidget(self.only_uncaptioned_chk)
        settings_row.addStretch()
        config_layout.addLayout(settings_row)

        # Prompts
        config_layout.addWidget(QLabel("Prompts (select and reorder):"))

        prompt_container = QHBoxLayout()
        self.prompt_list = QListWidget()
        self.prompt_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.prompt_list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.prompt_list.setFixedHeight(150)
        prompt_container.addWidget(self.prompt_list, alignment=Qt.AlignmentFlag.AlignTop)

        reorder_layout = QVBoxLayout()
        self.btn_up = QPushButton("\u25b2")
        self.btn_up.setFixedWidth(30)
        self.btn_up.clicked.connect(self._move_prompt_up)
        reorder_layout.addWidget(self.btn_up)
        self.btn_down = QPushButton("\u25bc")
        self.btn_down.setFixedWidth(30)
        self.btn_down.clicked.connect(self._move_prompt_down)
        reorder_layout.addWidget(self.btn_down)
        reorder_layout.addStretch()
        prompt_container.addLayout(reorder_layout)

        config_layout.addLayout(prompt_container)

        # Output directory
        output_row = QHBoxLayout()
        self.output_btn = QPushButton("Select Output Directory")
        self.output_btn.clicked.connect(self._select_output)
        output_row.addWidget(self.output_btn)
        self.output_label = QLabel("Not selected")
        self.output_label.setWordWrap(True)
        output_row.addWidget(self.output_label)
        config_layout.addLayout(output_row)

        # Resume
        resume_row = QHBoxLayout()
        self.resume_btn = QPushButton("Select Job to Resume")
        self.resume_btn.clicked.connect(self._select_resume)
        resume_row.addWidget(self.resume_btn)
        self.resume_clear_btn = QPushButton("Clear Resume")
        self.resume_clear_btn.setEnabled(False)
        self.resume_clear_btn.clicked.connect(self._clear_resume)
        resume_row.addWidget(self.resume_clear_btn)
        self.resume_label = QLabel("No resume file selected")
        self.resume_label.setWordWrap(True)
        resume_row.addWidget(self.resume_label)
        config_layout.addLayout(resume_row)

        right_layout.addWidget(config_frame)

        # Run / Stop buttons
        btn_layout = QHBoxLayout()
        self.run_btn = QPushButton("RUN JOB")
        self.run_btn.setStyleSheet("font-weight: bold; font-size: 14px; padding: 10px;")
        self.run_btn.clicked.connect(self.run_signal.emit)
        btn_layout.addWidget(self.run_btn, stretch=3)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setStyleSheet(
            "background-color: #ffcccc; color: red; font-weight: bold; font-size: 12px; padding: 10px;"
        )
        self.stop_btn.clicked.connect(self.stop_signal.emit)
        btn_layout.addWidget(self.stop_btn, stretch=1)

        right_layout.addLayout(btn_layout)

        # Logs
        right_layout.addWidget(QLabel("<b>Logs</b>"))
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        right_layout.addWidget(self.log_view)

        # Status
        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("font-weight: bold; color: blue;")
        right_layout.addWidget(self.status_label)

        # Progress
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        right_layout.addWidget(self.progress)

        main_layout.addWidget(right_panel)

    # -- Prompt reorder --
    def _move_prompt_up(self):
        row = self.prompt_list.currentRow()
        if row > 0:
            item = self.prompt_list.takeItem(row)
            self.prompt_list.insertItem(row - 1, item)
            self.prompt_list.setCurrentRow(row - 1)
            item.setSelected(True)

    def _move_prompt_down(self):
        row = self.prompt_list.currentRow()
        if 0 <= row < self.prompt_list.count() - 1:
            item = self.prompt_list.takeItem(row)
            self.prompt_list.insertItem(row + 1, item)
            self.prompt_list.setCurrentRow(row + 1)
            item.setSelected(True)

    # -- Output / Resume --
    def _select_output(self):
        path = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if path:
            self.output_label.setText(path)
            self.output_selected.emit(path)

    def _select_resume(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Job State", "", "JSON Files (*.json)")
        if path:
            self._resume_file = path
            self.resume_label.setText(path)
            self.resume_clear_btn.setEnabled(True)
            self.dir_list.setEnabled(False)
            self.fallback_only_chk.setChecked(False)
            self.fallback_only_chk.setEnabled(False)
            self.only_uncaptioned_chk.setChecked(False)
            self.only_uncaptioned_chk.setEnabled(False)
            self.resume_selected.emit(path)

    def _clear_resume(self):
        self._resume_file = None
        self.resume_label.setText("No resume file selected")
        self.resume_clear_btn.setEnabled(False)
        self.dir_list.setEnabled(True)
        self.fallback_only_chk.setEnabled(True)
        self.only_uncaptioned_chk.setEnabled(True)
        self.resume_cleared.emit()

    # -- Prompt state persistence --
    def _save_prompt_state(self):
        items_state = []
        for i in range(self.prompt_list.count()):
            item = self.prompt_list.item(i)
            items_state.append({
                "name": item.text(),
                "selected": item.isSelected(),
            })
        self.settings.setValue("prompt_state", json.dumps(items_state))

    def _restore_prompt_state(self):
        saved_json = self.settings.value("prompt_state")
        if not saved_json:
            return
        try:
            saved_state = json.loads(saved_json)
        except (json.JSONDecodeError, TypeError):
            return

        saved_map = {s["name"]: s["selected"] for s in saved_state}
        saved_order = [s["name"] for s in saved_state]

        current_items = {}
        for i in range(self.prompt_list.count()):
            item = self.prompt_list.item(i)
            current_items[item.text()] = item.data(Qt.ItemDataRole.UserRole)

        ordered = []
        for name in saved_order:
            if name in current_items:
                ordered.append((name, saved_map.get(name, True), current_items.pop(name)))

        for name in sorted(current_items.keys()):
            ordered.append((name, True, current_items[name]))

        self.prompt_list.clear()
        for name, selected, content in ordered:
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, content)
            self.prompt_list.addItem(item)
            item.setSelected(selected)

    def showEvent(self, event):
        super().showEvent(event)

    def hideEvent(self, event):
        self._save_prompt_state()
        super().hideEvent(event)

    def save_state(self):
        self._save_prompt_state()

    # -- Public API --
    def set_subdirectories(self, names: list[str]):
        self.dir_list.clear()
        self._counts: dict[str, int] = getattr(self, "_counts", {})
        self._visible_counts: dict[str, int] = getattr(self, "_visible_counts", {})
        self._chips: dict[str, object | None] = getattr(self, "_chips", {})
        self._chip_tooltips: dict[str, str] = getattr(self, "_chip_tooltips", {})
        for name in names:
            item = QListWidgetItem(name)
            item.setData(ROLE_SUBDIR_NAME, name)
            self.dir_list.addItem(item)
        self._reapply_display()
        self._apply_captioned_highlight()

    def set_subdir_counts(
        self,
        counts: dict[str, int],
        *,
        visible_counts: dict[str, int] | None = None,
    ):
        """Push image counts; each row's display text becomes `"name  (N)"`,
        or `"name  (visible / total)"` when `visible_counts` is supplied
        and differs (used by the "Only caption uncaptioned images"
        filter). Subdirs missing from `counts` show `(0)`. Full text is
        mirrored to the per-item tooltip so elided rows are readable
        on hover."""
        self._counts = dict(counts or {})
        self._visible_counts = dict(visible_counts or {})
        self._reapply_display()

    def set_subdir_chips(
        self,
        chips: dict[str, object | None],
        *,
        tooltips: dict[str, str] | None = None,
    ):
        """Push per-subdir aggregate `[MAC]` chips. Pass `None` (or
        omit) to drop the chip from a row — used for empty subdirs.
        `tooltips` is the human-readable form from
        `state_chip.chip_tooltip(...)` and is appended below the
        display text in the tooltip."""
        self._chips = dict(chips or {})
        self._chip_tooltips = dict(tooltips or {})
        self._reapply_display()

    def _reapply_display(self):
        counts    = getattr(self, "_counts", {})
        visibles  = getattr(self, "_visible_counts", {})
        chips     = getattr(self, "_chips", {})
        chip_tips = getattr(self, "_chip_tooltips", {})
        # Show `(0)` when a subdir is missing from `counts` but counts
        # have been pushed at all — same convention as the manual pane.
        # Before counts are pushed (initial `set_subdirectories`), render
        # the bare name.
        default = 0 if counts else None
        for i in range(self.dir_list.count()):
            item = self.dir_list.item(i)
            if item is None:
                continue
            name = self._name_of(item)
            count = counts.get(name, default)
            vis   = visibles.get(name)
            chip  = chips.get(name)
            text = _display(name, count, visible_count=vis, chip=chip)
            item.setText(text)
            tip = text
            if chip is not None and name in chip_tips:
                tip = f"{text}\n{chip_tips[name]}"
            item.setToolTip(tip)

    def _name_of(self, item: QListWidgetItem) -> str:
        """Return the canonical subdir name for a row, falling back to
        the raw text for rows added before set_subdirectories was
        updated to populate the role."""
        name = item.data(ROLE_SUBDIR_NAME)
        return name if isinstance(name, str) else item.text()

    def set_captioned_subdirs(self, names):
        """Mark these subdir names (all-captioned) with the captioned color."""
        self._captioned_subdirs = set(names or [])
        self._apply_captioned_highlight()

    def set_captioned_highlight_color(self, color):
        c = color if isinstance(color, QColor) else QColor(color)
        if c.isValid():
            self._captioned_color = c
            self._apply_captioned_highlight()

    def _apply_captioned_highlight(self):
        # Lazy-init defaults so this works regardless of call order.
        if not hasattr(self, "_captioned_subdirs"):
            self._captioned_subdirs = set()
        if not hasattr(self, "_captioned_color"):
            self._captioned_color = QColor("#2E7D32")
        brush = QBrush(self._captioned_color)
        for i in range(self.dir_list.count()):
            item = self.dir_list.item(i)
            if item is None:
                continue
            if self._name_of(item) in self._captioned_subdirs:
                item.setForeground(brush)
            else:
                item.setData(Qt.ItemDataRole.ForegroundRole, None)

    def set_models(self, models: list[str]):
        self.model_combo.clear()
        self.model_combo.addItems(models)

    def set_prompts(self, prompts: list[dict]):
        self.prompt_list.clear()
        for p in prompts:
            item = QListWidgetItem(p["name"])
            item.setData(Qt.ItemDataRole.UserRole, p["content"])
            self.prompt_list.addItem(item)
            item.setSelected(True)
        self._restore_prompt_state()

    def append_log(self, message: str):
        self.log_view.append(message)

    def set_job_status(self, state: str, update_time: str):
        failed_states = ("JOB_STATE_FAILED", "JOB_STATE_EXPIRED", "POLL_ERROR")
        if state in failed_states:
            label_map = {
                "JOB_STATE_FAILED": "FAILED",
                "JOB_STATE_EXPIRED": "EXPIRED",
                "POLL_ERROR": "POLL ERROR",
            }
            label = label_map.get(state, state)
            extra = f" ({update_time})" if update_time else ""
            self.status_label.setText(f"Job: {label}{extra}")
            self.status_label.setStyleSheet("font-weight: bold; color: red;")
        elif state == "JOB_STATE_SUCCEEDED":
            self.status_label.setText("Job: SUCCEEDED")
            self.status_label.setStyleSheet("font-weight: bold; color: green;")
        else:
            from datetime import datetime
            time_str = update_time.split(".")[0].split(" ")[-1] if update_time else "?"
            checked_str = datetime.now().strftime("%H:%M:%S")
            self.status_label.setText(
                f"Job: {state.replace('JOB_STATE_', '')} | Last update: {time_str} | Checked: {checked_str}"
            )
            self.status_label.setStyleSheet("font-weight: bold; color: blue;")
            self.progress.setRange(0, 0)
            self.progress.show()

    def set_progress(self, current: int, total: int):
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(current)
        else:
            self.progress.setRange(0, 0)

    def get_selected_subdirectories(self) -> list[str]:
        return [self._name_of(item) for item in self.dir_list.selectedItems()]

    def get_selected_model(self) -> str:
        return self.model_combo.currentText()

    def get_selected_prompts_in_order(self) -> list[dict]:
        prompts = []
        for i in range(self.prompt_list.count()):
            item = self.prompt_list.item(i)
            if item.isSelected():
                prompts.append({
                    "name": item.text(),
                    "content": item.data(Qt.ItemDataRole.UserRole) or "",
                })
        return prompts

    def get_output_directory(self) -> str:
        text = self.output_label.text()
        return text if text != "Not selected" else ""

    def get_resume_file(self) -> str | None:
        return self._resume_file

    def is_delete_on_completion(self) -> bool:
        return self.delete_chk.isChecked()

    def is_fallback_only(self) -> bool:
        return self.fallback_only_chk.isChecked()

    def is_only_uncaptioned(self) -> bool:
        return self.only_uncaptioned_chk.isChecked()

    def set_running(self, running: bool):
        self.run_btn.setEnabled(not running)
        if running:
            self.progress.show()
            self.log_view.clear()
        else:
            self.progress.hide()
