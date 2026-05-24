from PyQt6.QtWidgets import (
    QDialog, QTabWidget, QVBoxLayout, QHBoxLayout, QWidget,
    QLineEdit, QListWidget, QPushButton, QLabel, QPlainTextEdit,
    QMenu, QInputDialog, QSplitter, QAbstractItemView,
)
from PyQt6.QtCore import pyqtSignal, Qt, QTimer


class SettingsDialog(QDialog):
    settings_changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setModal(True)
        # Tall by default so the Tag Harmonization tab's two sub-tabs
        # (Mappings + Ignore list) and their tree/table widgets have
        # room to breathe without immediate scrolling.
        self.resize(800, 900)

        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        self._build_gemini_tab()
        self._build_hf_tab()
        self._build_harmonization_tab()
        self._build_gemini_prompts_tab()
        self._build_hf_prompts_tab()

        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        ok_btn = QPushButton("OK")
        ok_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(ok_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)

    # -- Tab 1: Gemini Settings --
    refresh_gemini_models_requested = pyqtSignal()

    def _build_gemini_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        layout.addWidget(QLabel("API Key:"))
        self.gemini_api_key_edit = QLineEdit()
        self.gemini_api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        layout.addWidget(self.gemini_api_key_edit)

        layout.addSpacing(16)
        refresh_row = QHBoxLayout()
        self.gemini_refresh_btn = QPushButton("Refresh models now")
        self.gemini_refresh_btn.clicked.connect(self.refresh_gemini_models_requested.emit)
        refresh_row.addWidget(self.gemini_refresh_btn)
        self.gemini_refresh_status = QLabel("")
        self.gemini_refresh_status.setStyleSheet("color: gray;")
        refresh_row.addWidget(self.gemini_refresh_status, stretch=1)
        layout.addLayout(refresh_row)

        layout.addSpacing(16)
        layout.addWidget(QLabel("Extra models (manually added — for preview / unreleased models):"))
        self.gemini_extras_list = QListWidget()
        layout.addWidget(self.gemini_extras_list)

        extras_row = QHBoxLayout()
        self.gemini_extras_entry = QLineEdit()
        self.gemini_extras_entry.setPlaceholderText("Model name...")
        extras_row.addWidget(self.gemini_extras_entry)
        add_btn = QPushButton("Add")
        add_btn.clicked.connect(self._add_gemini_extra_model)
        extras_row.addWidget(add_btn)
        remove_btn = QPushButton("Remove")
        remove_btn.clicked.connect(self._remove_gemini_extra_model)
        extras_row.addWidget(remove_btn)
        layout.addLayout(extras_row)

        self.tabs.addTab(tab, "Gemini Settings")

    def set_gemini_refresh_status(self, text: str, kind: str = "info"):
        self.gemini_refresh_status.setText(text)
        if kind == "error":
            self.gemini_refresh_status.setStyleSheet("color: red;")
        elif kind == "ok":
            self.gemini_refresh_status.setStyleSheet("color: green;")
        else:
            self.gemini_refresh_status.setStyleSheet("color: gray;")

    def _add_gemini_extra_model(self):
        name = self.gemini_extras_entry.text().strip()
        if name:
            self.gemini_extras_list.addItem(name)
            self.gemini_extras_entry.clear()

    def _remove_gemini_extra_model(self):
        row = self.gemini_extras_list.currentRow()
        if row >= 0:
            self.gemini_extras_list.takeItem(row)

    # -- Tab 2: HuggingFace Settings --
    def _build_hf_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        layout.addWidget(QLabel("API Key:"))
        self.hf_api_key_entry = QLineEdit()
        self.hf_api_key_entry.setEchoMode(QLineEdit.EchoMode.Password)
        self.hf_api_key_entry.setPlaceholderText("hf_...")
        layout.addWidget(self.hf_api_key_entry)

        layout.addSpacing(16)
        layout.addWidget(QLabel("Caption Models:"))
        self.hf_caption_model_list = QListWidget()
        layout.addWidget(self.hf_caption_model_list)

        cap_row = QHBoxLayout()
        self.hf_caption_model_entry = QLineEdit()
        self.hf_caption_model_entry.setPlaceholderText("Model name...")
        cap_row.addWidget(self.hf_caption_model_entry)
        add_cap_btn = QPushButton("Add")
        add_cap_btn.clicked.connect(self._add_hf_caption_model)
        cap_row.addWidget(add_cap_btn)
        remove_cap_btn = QPushButton("Remove")
        remove_cap_btn.clicked.connect(self._remove_hf_caption_model)
        cap_row.addWidget(remove_cap_btn)
        layout.addLayout(cap_row)

        layout.addSpacing(16)
        layout.addWidget(QLabel("Tag Models:"))
        self.hf_tag_model_list = QListWidget()
        layout.addWidget(self.hf_tag_model_list)

        tag_row = QHBoxLayout()
        self.hf_tag_model_entry = QLineEdit()
        self.hf_tag_model_entry.setPlaceholderText("Model name...")
        tag_row.addWidget(self.hf_tag_model_entry)
        add_tag_btn = QPushButton("Add")
        add_tag_btn.clicked.connect(self._add_hf_tag_model)
        tag_row.addWidget(add_tag_btn)
        remove_tag_btn = QPushButton("Remove")
        remove_tag_btn.clicked.connect(self._remove_hf_tag_model)
        tag_row.addWidget(remove_tag_btn)
        layout.addLayout(tag_row)

        self.tabs.addTab(tab, "HuggingFace Settings")

    def _add_hf_caption_model(self):
        name = self.hf_caption_model_entry.text().strip()
        if name:
            self.hf_caption_model_list.addItem(name)
            self.hf_caption_model_entry.clear()

    def _remove_hf_caption_model(self):
        row = self.hf_caption_model_list.currentRow()
        if row >= 0:
            self.hf_caption_model_list.takeItem(row)

    def _add_hf_tag_model(self):
        name = self.hf_tag_model_entry.text().strip()
        if name:
            self.hf_tag_model_list.addItem(name)
            self.hf_tag_model_entry.clear()

    def _remove_hf_tag_model(self):
        row = self.hf_tag_model_list.currentRow()
        if row >= 0:
            self.hf_tag_model_list.takeItem(row)

    # -- Tab 3: Tag Harmonization (now a nested QTabWidget with Mappings + Ignore list)
    def _build_harmonization_tab(self):
        from src.views.settings_harmonization_tab import HarmonizationTab
        from src.views.settings_ignore_tab import IgnoreListTab

        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(0, 0, 0, 0)

        sub_tabs = QTabWidget()
        self.harmonization_tab = HarmonizationTab()
        self.ignore_tab = IgnoreListTab()
        sub_tabs.addTab(self.harmonization_tab, "Mappings")
        sub_tabs.addTab(self.ignore_tab, "Ignore list")
        container_layout.addWidget(sub_tabs)

        # Keep a reference for tests that want to reach the wrapper.
        self.harmonization_subtabs = sub_tabs

        self.tabs.addTab(container, "Tag Harmonization")

    # -- Tab 3: Gemini Prompts --
    def _build_gemini_prompts_tab(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)

        left = QVBoxLayout()
        self.gemini_prompt_list = QListWidget()
        self.gemini_prompt_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.gemini_prompt_list.customContextMenuRequested.connect(self._gemini_prompt_context_menu)
        self.gemini_prompt_list.currentRowChanged.connect(self._on_gemini_prompt_selected)
        left.addWidget(self.gemini_prompt_list)

        btn_row = QHBoxLayout()
        add_btn = QPushButton("+")
        add_btn.clicked.connect(self._add_gemini_prompt)
        btn_row.addWidget(add_btn)
        del_btn = QPushButton("-")
        del_btn.clicked.connect(self._delete_gemini_prompt)
        btn_row.addWidget(del_btn)
        left.addLayout(btn_row)
        layout.addLayout(left, 1)

        self.gemini_prompt_editor = QPlainTextEdit()
        self._gemini_prompt_debounce = QTimer()
        self._gemini_prompt_debounce.setSingleShot(True)
        self._gemini_prompt_debounce.setInterval(500)
        self._gemini_prompt_debounce.timeout.connect(self._save_gemini_prompt_content)
        self.gemini_prompt_editor.textChanged.connect(self._gemini_prompt_debounce.start)
        layout.addWidget(self.gemini_prompt_editor, 2)

        self._gemini_prompts_data: dict[str, str] = {}
        self.tabs.addTab(tab, "Gemini Prompts")

    def _on_gemini_prompt_selected(self, row):
        if row < 0:
            return
        name = self.gemini_prompt_list.item(row).text()
        self.gemini_prompt_editor.blockSignals(True)
        self.gemini_prompt_editor.setPlainText(self._gemini_prompts_data.get(name, ""))
        self.gemini_prompt_editor.blockSignals(False)

    def _save_gemini_prompt_content(self):
        item = self.gemini_prompt_list.currentItem()
        if item:
            self._gemini_prompts_data[item.text()] = self.gemini_prompt_editor.toPlainText()

    def _add_gemini_prompt(self):
        name, ok = QInputDialog.getText(self, "New Prompt", "Prompt name:")
        if ok and name.strip():
            name = name.strip()
            self._gemini_prompts_data[name] = ""
            self.gemini_prompt_list.addItem(name)
            self.gemini_prompt_list.setCurrentRow(self.gemini_prompt_list.count() - 1)

    def _delete_gemini_prompt(self):
        row = self.gemini_prompt_list.currentRow()
        if row >= 0:
            name = self.gemini_prompt_list.item(row).text()
            self._gemini_prompts_data.pop(name, None)
            self.gemini_prompt_list.takeItem(row)

    def _gemini_prompt_context_menu(self, pos):
        item = self.gemini_prompt_list.itemAt(pos)
        if not item:
            return
        menu = QMenu(self)
        rename_action = menu.addAction("Rename")
        delete_action = menu.addAction("Delete")
        action = menu.exec(self.gemini_prompt_list.mapToGlobal(pos))
        if action == rename_action:
            old_name = item.text()
            new_name, ok = QInputDialog.getText(self, "Rename Prompt", "New name:", text=old_name)
            if ok and new_name.strip() and new_name.strip() != old_name:
                new_name = new_name.strip()
                content = self._gemini_prompts_data.pop(old_name, "")
                self._gemini_prompts_data[new_name] = content
                item.setText(new_name)
        elif action == delete_action:
            self._delete_gemini_prompt()

    # -- Tab 4: HuggingFace Prompts --
    def _build_hf_prompts_tab(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)

        left = QVBoxLayout()
        self.hf_prompt_list = QListWidget()
        self.hf_prompt_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.hf_prompt_list.customContextMenuRequested.connect(self._hf_prompt_context_menu)
        self.hf_prompt_list.currentRowChanged.connect(self._on_hf_prompt_selected)
        left.addWidget(self.hf_prompt_list)

        btn_row = QHBoxLayout()
        add_btn = QPushButton("+")
        add_btn.clicked.connect(self._add_hf_prompt)
        btn_row.addWidget(add_btn)
        del_btn = QPushButton("-")
        del_btn.clicked.connect(self._delete_hf_prompt)
        btn_row.addWidget(del_btn)
        left.addLayout(btn_row)
        layout.addLayout(left, 1)

        self.hf_prompt_editor = QPlainTextEdit()
        self._hf_prompt_debounce = QTimer()
        self._hf_prompt_debounce.setSingleShot(True)
        self._hf_prompt_debounce.setInterval(500)
        self._hf_prompt_debounce.timeout.connect(self._save_hf_prompt_content)
        self.hf_prompt_editor.textChanged.connect(self._hf_prompt_debounce.start)
        layout.addWidget(self.hf_prompt_editor, 2)

        self._hf_prompts_data: dict[str, str] = {}
        self.tabs.addTab(tab, "HuggingFace Prompts")

    def _on_hf_prompt_selected(self, row):
        if row < 0:
            return
        name = self.hf_prompt_list.item(row).text()
        self.hf_prompt_editor.blockSignals(True)
        self.hf_prompt_editor.setPlainText(self._hf_prompts_data.get(name, ""))
        self.hf_prompt_editor.blockSignals(False)

    def _save_hf_prompt_content(self):
        item = self.hf_prompt_list.currentItem()
        if item:
            self._hf_prompts_data[item.text()] = self.hf_prompt_editor.toPlainText()

    def _add_hf_prompt(self):
        name, ok = QInputDialog.getText(self, "New Prompt", "Prompt name:")
        if ok and name.strip():
            name = name.strip()
            self._hf_prompts_data[name] = ""
            self.hf_prompt_list.addItem(name)
            self.hf_prompt_list.setCurrentRow(self.hf_prompt_list.count() - 1)

    def _delete_hf_prompt(self):
        row = self.hf_prompt_list.currentRow()
        if row >= 0:
            name = self.hf_prompt_list.item(row).text()
            self._hf_prompts_data.pop(name, None)
            self.hf_prompt_list.takeItem(row)

    def _hf_prompt_context_menu(self, pos):
        item = self.hf_prompt_list.itemAt(pos)
        if not item:
            return
        menu = QMenu(self)
        rename_action = menu.addAction("Rename")
        delete_action = menu.addAction("Delete")
        action = menu.exec(self.hf_prompt_list.mapToGlobal(pos))
        if action == rename_action:
            old_name = item.text()
            new_name, ok = QInputDialog.getText(self, "Rename Prompt", "New name:", text=old_name)
            if ok and new_name.strip() and new_name.strip() != old_name:
                new_name = new_name.strip()
                content = self._hf_prompts_data.pop(old_name, "")
                self._hf_prompts_data[new_name] = content
                item.setText(new_name)
        elif action == delete_action:
            self._delete_hf_prompt()

    # -- Public API --
    def set_settings(self, settings_dict: dict):
        self.gemini_api_key_edit.setText(settings_dict.get("gemini_api_key", ""))

        self.gemini_extras_list.clear()
        for m in settings_dict.get("gemini_extra_models", []):
            self.gemini_extras_list.addItem(m)

        cache_size = len(settings_dict.get("gemini_models_cache", []) or [])
        fetched_at = settings_dict.get("gemini_models_cache_fetched_at")
        if fetched_at:
            self.set_gemini_refresh_status(
                f"Cached {cache_size} models — last refreshed {fetched_at}"
            )
        elif cache_size:
            self.set_gemini_refresh_status(f"Cached {cache_size} models")
        else:
            self.set_gemini_refresh_status("No cached models — click Refresh.")

        self.hf_caption_model_list.clear()
        for m in settings_dict.get("hf_caption_models", []):
            self.hf_caption_model_list.addItem(m)

        self.hf_tag_model_list.clear()
        for m in settings_dict.get("hf_tag_models", []):
            self.hf_tag_model_list.addItem(m)

        self.hf_api_key_entry.setText(settings_dict.get("hf_api_key", ""))

        self._gemini_prompts_data = dict(settings_dict.get("gemini_prompts", {}))
        self.gemini_prompt_list.clear()
        for name in self._gemini_prompts_data:
            self.gemini_prompt_list.addItem(name)
        if self.gemini_prompt_list.count() > 0:
            self.gemini_prompt_list.setCurrentRow(0)

        self._hf_prompts_data = dict(settings_dict.get("hf_prompts", {}))
        self.hf_prompt_list.clear()
        for name in self._hf_prompts_data:
            self.hf_prompt_list.addItem(name)
        if self.hf_prompt_list.count() > 0:
            self.hf_prompt_list.setCurrentRow(0)

    def get_settings(self) -> dict:
        self._save_gemini_prompt_content()
        self._save_hf_prompt_content()

        gemini_extras = [
            self.gemini_extras_list.item(i).text()
            for i in range(self.gemini_extras_list.count())
        ]
        hf_caption_models = [
            self.hf_caption_model_list.item(i).text()
            for i in range(self.hf_caption_model_list.count())
        ]
        hf_tag_models = [
            self.hf_tag_model_list.item(i).text()
            for i in range(self.hf_tag_model_list.count())
        ]
        return {
            "gemini_api_key": self.gemini_api_key_edit.text(),
            "gemini_extra_models": gemini_extras,
            "hf_caption_models": hf_caption_models,
            "hf_tag_models": hf_tag_models,
            "hf_api_key": self.hf_api_key_entry.text(),
            "gemini_prompts": dict(self._gemini_prompts_data),
            "hf_prompts": dict(self._hf_prompts_data),
        }
