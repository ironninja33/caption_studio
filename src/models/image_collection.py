import re
from pathlib import Path

from PyQt6.QtCore import QObject, pyqtSignal

from src.models.caption_item import CaptionItem
from src.utils.config import IMAGE_EXTENSIONS


class ImageCollectionModel(QObject):
    items_changed = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._all_items: dict[str, list[CaptionItem]] = {}
        self._displayed_items: list[CaptionItem] = []
        self._active_query: str | None = None
        self._active_subdirectory: str | None = None

    def load_subdirectory(self, path: Path, subdirectory: str):
        items = []
        if path.is_dir():
            for f in sorted(path.iterdir()):
                if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
                    items.append(CaptionItem(f, subdirectory))
        self._all_items[subdirectory] = items

    def load_all_subdirectories(self, paths: list[tuple[str, Path]]):
        self._all_items.clear()
        for name, path in paths:
            self.load_subdirectory(path, name)

    def set_all_items(self, data: dict[str, list[CaptionItem]]):
        self._all_items = data
        self._displayed_items = []
        self._active_query = None
        self._active_subdirectory = None

    def select_subdirectory(self, name: str) -> list[CaptionItem]:
        self._active_subdirectory = name
        self._active_query = None
        self._displayed_items = list(self._all_items.get(name, []))
        self.items_changed.emit()
        return self._displayed_items

    def select_subdirectories(self, names: list[str]) -> list[CaptionItem]:
        """Multi-subdir selection: union of items from `names`, sorted by
        filename. Clears `active_subdirectory` because no single subdir is
        active. Importantly, this updates `_displayed_items` so position-
        based lookups (`get_item(i)`, `_get_selected_items` in the
        controller) match what the thumbnail pane is showing.
        """
        target = set(names)
        items = []
        for subdir, subdir_items in self._all_items.items():
            if subdir in target:
                items.extend(subdir_items)
        items.sort(key=lambda it: it.image_path.name.lower())
        self._displayed_items = items
        self._active_subdirectory = None
        self._active_query = None
        self.items_changed.emit()
        return items

    def select_single_directory(self, path: Path) -> list[CaptionItem]:
        name = path.name
        self.load_subdirectory(path, name)
        return self.select_subdirectory(name)

    def search(
        self,
        regex_pattern: str,
        restrict_to_subdirectory: bool = False,
        *,
        search_writeable: bool = True,
        search_non_writeable: bool = True,
        search_captions: bool = True,
    ) -> list[CaptionItem]:
        regex = re.compile(regex_pattern, re.IGNORECASE)

        if restrict_to_subdirectory and self._active_subdirectory:
            pool = self._all_items.get(self._active_subdirectory, [])
        else:
            pool = self.get_all_items_flat()

        self._displayed_items = [
            item for item in pool
            if regex.search(item.search_text_for(
                writeable=search_writeable,
                non_writeable=search_non_writeable,
                captions=search_captions,
            ))
        ]
        self._active_query = regex_pattern
        if not restrict_to_subdirectory:
            self._active_subdirectory = None
        self.items_changed.emit()
        return self._displayed_items

    def clear_search(self):
        self._active_query = None
        if self._active_subdirectory:
            self._displayed_items = list(self._all_items.get(self._active_subdirectory, []))
        else:
            self._displayed_items = self.get_all_items_flat()
        self.items_changed.emit()

    def get_displayed_items(self) -> list[CaptionItem]:
        return self._displayed_items

    def get_item(self, index: int) -> CaptionItem | None:
        if 0 <= index < len(self._displayed_items):
            return self._displayed_items[index]
        return None

    def get_all_items_flat(self) -> list[CaptionItem]:
        items = []
        for subdir_items in self._all_items.values():
            items.extend(subdir_items)
        items.sort(key=lambda item: item.image_path.name.lower())
        return items

    def remove_items(self, items: list[CaptionItem]):
        """Remove items from all internal lists."""
        to_remove = set(id(item) for item in items)
        for key in self._all_items:
            self._all_items[key] = [i for i in self._all_items[key] if id(i) not in to_remove]
        self._displayed_items = [i for i in self._displayed_items if id(i) not in to_remove]
        self.items_changed.emit()

    def move_item(self, item: CaptionItem, new_subdir_name: str):
        """Rebucket `item` to `new_subdir_name` after a disk move. The
        caller is responsible for updating `item.subdirectory` and
        `item.image_path` first (the move service does this). If the
        target bucket does not exist yet (e.g. a brand-new subdir not
        previously loaded), create it. Idempotent if the item is already
        in the target bucket."""
        for key, bucket in self._all_items.items():
            for i, existing in enumerate(bucket):
                if existing is item:
                    if key == new_subdir_name:
                        return  # already there
                    bucket.pop(i)
                    break
            else:
                continue
            break
        self._all_items.setdefault(new_subdir_name, []).append(item)
        # If the item was being displayed and its old subdir is no longer
        # in the displayed scope, drop it from the displayed list. We do
        # the simplest correct thing: leave _displayed_items alone (the
        # controller pushes a fresh thumbnail list after the move).
        self.items_changed.emit()

    def get_total_image_count(self) -> int:
        return sum(len(v) for v in self._all_items.values())

    @property
    def active_query(self) -> str | None:
        return self._active_query

    @property
    def active_subdirectory(self) -> str | None:
        return self._active_subdirectory
