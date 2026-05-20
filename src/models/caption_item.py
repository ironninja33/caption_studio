import re
from pathlib import Path

from PyQt6.QtCore import QObject, QCoreApplication, pyqtSignal

_TAG_PREFIX = re.compile(r'^([a-z0-9][a-z0-9, ]*[a-z0-9]),\s+')


class CaptionItem(QObject):
    """A single image + its parsed tag/caption text.

    Mutations go through the setters / mutator methods, which rewrite the
    on-disk `.txt` and emit `changed`. The signal lets a DB-sync layer (added
    in a later phase) observe writes without every controller having to
    cooperate.
    """

    changed = pyqtSignal()

    def __init__(self, image_path: Path, subdirectory: str):
        super().__init__()
        # CaptionItems are routinely constructed on a worker thread (see
        # DirectoryLoadWorker). Move them to the application thread immediately
        # so that signal emissions don't get queued to a worker thread that has
        # already exited.
        app = QCoreApplication.instance()
        if app is not None and self.thread() is not app.thread():
            self.moveToThread(app.thread())

        self.image_path = image_path
        self.subdirectory = subdirectory
        self._tags: list[str] = []
        self._caption: str = ""
        self._load()

    @property
    def caption_path(self) -> Path:
        return self.image_path.with_suffix(".txt")

    def _load(self):
        if self.caption_path.exists():
            text = self.caption_path.read_text(encoding="utf-8").strip()
            self._tags, self._caption = self._parse_text(text)

    def _parse_text(self, text: str) -> tuple[list[str], str]:
        if not text:
            return [], ""
        m = _TAG_PREFIX.match(text)
        if m:
            tag_portion = m.group(1)
            caption = text[m.end():]
            tags = [t.strip() for t in tag_portion.split(",") if t.strip()]
            return tags, caption
        # No tag prefix found
        if text[0].isupper():
            return [], text  # entire text is caption
        # All tags, no caption
        tags = [t.strip() for t in text.split(",") if t.strip()]
        return tags, ""

    @property
    def tags(self) -> list[str]:
        return list(self._tags)

    @tags.setter
    def tags(self, new_tags: list[str]):
        self._tags = list(new_tags)
        self._serialize_and_save()

    @property
    def caption(self) -> str:
        return self._caption

    @caption.setter
    def caption(self, val: str):
        self._caption = val
        self._serialize_and_save()

    @property
    def raw_text(self) -> str:
        parts = list(self._tags)
        if self._caption:
            parts.append(self._caption)
        return ", ".join(parts)

    @property
    def name(self) -> str:
        return self.image_path.name

    @property
    def thumbnail_preview(self) -> str:
        text = self.raw_text.strip()
        return (text[:47] + "...") if len(text) > 50 else text

    def has_tag(self, tag: str) -> bool:
        normalized = tag.strip().lower()
        return any(t.lower() == normalized for t in self._tags)

    def add_tag(self, tag: str) -> bool:
        if self.has_tag(tag):
            return False
        self._tags.append(tag.strip())
        self._serialize_and_save()
        return True

    def remove_tag(self, index: int) -> str:
        removed = self._tags.pop(index)
        self._serialize_and_save()
        return removed

    def rename_tag(self, index: int, new_name: str) -> str:
        old = self._tags[index]
        self._tags[index] = new_name.strip()
        self._serialize_and_save()
        return old

    def reorder_tag(self, from_index: int, to_index: int):
        tag = self._tags.pop(from_index)
        self._tags.insert(to_index, tag)
        self._serialize_and_save()

    def replace_caption(self, new_caption: str):
        self._caption = new_caption.strip()
        self._serialize_and_save()

    def _serialize_and_save(self):
        parts = list(self._tags)
        if self._caption:
            parts.append(self._caption)
        text = ", ".join(parts)
        self.caption_path.write_text(text, encoding="utf-8")
        self.changed.emit()
