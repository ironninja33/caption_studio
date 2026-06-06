"""Q7 — per-image default-state dialog shown on dataset Open / Refresh.

Asks the user how to classify tags in `.txt` files belonging to images
that don't yet have a database record. Existing images keep their saved
per-tag state regardless of this choice.

See docs/plans/claude_tag_state_refactor_impl.md §7.11.1.
"""
from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QVBoxLayout,
)


_STATE_OPTIONS = [
    ("manual", "Manual (default — recommended)"),
    ("whitelist", "Whitelist (auto-accept on autotagger runs)"),
    ("unmatched", "Unmatched (don't write to .txt)"),
]


class DefaultTagStateDialog(QDialog):
    """Modal dialog returning one of {'manual','whitelist','unmatched'}
    or None if the user cancelled.

    Construct with an integer `new_count` (informational) and the user's
    previously-chosen state (used as the initial dropdown selection).
    """

    def __init__(self, *, new_count: int | None = None,
                 initial_state: str = "manual", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Tag classification for new images")
        self.setModal(True)
        self._chosen: str | None = None

        layout = QVBoxLayout(self)

        if new_count is None:
            intro = (
                "Some images in this directory don't have database entries "
                "yet. Existing tags in their .txt files will be assigned the "
                "following state:"
            )
        else:
            noun = "image" if new_count == 1 else "images"
            intro = (
                f"{new_count} {noun} in this directory don't have database "
                "entries yet. The existing tags in their .txt files will "
                "be assigned the following state:"
            )
        intro_label = QLabel(intro)
        intro_label.setWordWrap(True)
        layout.addWidget(intro_label)

        row = QHBoxLayout()
        row.addWidget(QLabel("Assign tags without database entries as:"))
        self._combo = QComboBox()
        for state, label in _STATE_OPTIONS:
            self._combo.addItem(label, state)
        initial_idx = 0
        for i, (state, _label) in enumerate(_STATE_OPTIONS):
            if state == initial_state:
                initial_idx = i
                break
        self._combo.setCurrentIndex(initial_idx)
        row.addWidget(self._combo, stretch=1)
        layout.addLayout(row)

        note = QLabel(
            "Existing images already in the database keep their saved "
            "tag states regardless of this choice."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: gray;")
        layout.addWidget(note)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.resize(500, 200)

    def _on_accept(self) -> None:
        self._chosen = self._combo.currentData(role=Qt.ItemDataRole.UserRole)
        self.accept()

    @property
    def chosen_state(self) -> str | None:
        return self._chosen

    @staticmethod
    def prompt(
        parent=None, *, new_count: int | None = None,
        initial_state: str = "manual",
    ) -> str | None:
        """Convenience: show the dialog modally and return the chosen
        state or None on Cancel."""
        dlg = DefaultTagStateDialog(
            new_count=new_count, initial_state=initial_state, parent=parent,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted:
            return dlg.chosen_state
        return None
