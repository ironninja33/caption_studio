from collections import Counter

from PyQt6.QtCore import QObject, QStringListModel, pyqtSignal


class TagVocabulary(QObject):
    vocabulary_changed = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._counter = Counter()
        self._completer_model = QStringListModel()

    def rebuild(self, all_items):
        self._counter.clear()
        for item in all_items:
            for tag in item.tags:
                t = tag.strip()
                if t:
                    self._counter[t] += 1
        self._update_model()

    def add_tag(self, tag: str):
        t = tag.strip()
        if t:
            self._counter[t] += 1
            self._update_model()

    def remove_tag(self, tag: str):
        t = tag.strip()
        if t and self._counter[t] > 0:
            self._counter[t] -= 1
            if self._counter[t] <= 0:
                del self._counter[t]
            self._update_model()

    def rename_tag(self, old: str, new: str):
        old_count = self._counter.get(old.strip(), 0)
        if old_count > 0:
            del self._counter[old.strip()]
            self._counter[new.strip()] += old_count
            self._update_model()

    def get_suggestions(self, prefix: str = "") -> list[str]:
        if prefix:
            p = prefix.lower()
            return [tag for tag, _ in self._counter.most_common() if p in tag.lower()]
        return [tag for tag, _ in self._counter.most_common()]

    def get_completer_model(self) -> QStringListModel:
        return self._completer_model

    def _update_model(self):
        tags = [tag for tag, _ in self._counter.most_common()]
        self._completer_model.setStringList(tags)
        self.vocabulary_changed.emit()
