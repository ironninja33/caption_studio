from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal

from src.models.caption_item import CaptionItem
from src.utils.config import IMAGE_EXTENSIONS


class DirectoryLoadWorker(QThread):
    progress = pyqtSignal(int, int)  # current_subdir_index, total_subdirs
    load_complete = pyqtSignal(dict)  # {subdir_name: list[CaptionItem]}

    def __init__(
        self,
        paths: list[tuple[str, Path]],
        *,
        default_new_image_state: str = "manual",
    ):
        super().__init__()
        self.paths = paths
        # Q7 — applied per image during reconcile; only affects images
        # whose `image_record` is being created for the first time in
        # this load.
        self.default_new_image_state = default_new_image_state

    def run(self):
        # Open ONE session for the entire load. Each subdir is committed as a
        # batch — partial progress is durable. If the DB isn't available yet
        # (e.g. unit tests that don't init it), reconcile silently no-ops.
        session = None
        try:
            from src.db.engine import get_session_factory
            session = get_session_factory()()
        except Exception:
            session = None

        result = {}
        total = len(self.paths)
        for i, (name, path) in enumerate(self.paths):
            items = []
            if path.is_dir():
                for f in sorted(path.iterdir()):
                    if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
                        items.append(CaptionItem(f, name))
            result[name] = items

            if session is not None:
                try:
                    from src.services import image_sync_service
                    image_sync_service.reconcile_items(
                        session, items,
                        default_new_image_state=self.default_new_image_state,
                    )
                    session.commit()
                except Exception:
                    session.rollback()

            self.progress.emit(i + 1, total)

        if session is not None:
            session.close()
        self.load_complete.emit(result)


class SearchWorker(QThread):
    search_complete = pyqtSignal(list, str, object)  # results, pattern, restrict_flag

    def __init__(self, all_items: list[CaptionItem], pattern: str,
                 restrict_to_subdirectory: bool, active_subdirectory: str | None,
                 items_in_subdirectory: list[CaptionItem] | None,
                 *,
                 search_writeable: bool = True,
                 search_non_writeable: bool = True,
                 search_captions: bool = True):
        super().__init__()
        self.all_items = all_items
        self.pattern = pattern
        self.restrict = restrict_to_subdirectory
        self.active_subdirectory = active_subdirectory
        self.items_in_subdirectory = items_in_subdirectory
        self.search_writeable = search_writeable
        self.search_non_writeable = search_non_writeable
        self.search_captions = search_captions

    def run(self):
        import re
        try:
            regex = re.compile(self.pattern, re.IGNORECASE)
        except re.error:
            self.search_complete.emit([], self.pattern, self.restrict)
            return

        if self.restrict and self.items_in_subdirectory is not None:
            pool = self.items_in_subdirectory
        else:
            pool = self.all_items

        # Scope dictates which name groups go into the search haystack.
        # `search_text_for(...)` builds the concatenated string per item.
        # When all three scope flags are off the haystack is empty and
        # nothing matches — which is the same as "no scope means no
        # results," consistent with the dropdown's checkbox semantics.
        w = self.search_writeable
        nw = self.search_non_writeable
        c = self.search_captions
        results = [
            item for item in pool
            if regex.search(
                item.search_text_for(
                    writeable=w, non_writeable=nw, captions=c,
                )
            )
        ]
        self.search_complete.emit(results, self.pattern, self.restrict)
