"""Walk a directory tree and upsert every tag found in `.txt` captions into
the `user_tag` repository. Idempotent via case-insensitive UNIQUE.
"""
from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal

# We reuse the same `_TAG_PREFIX` regex / `_parse_text` semantics as
# CaptionItem so the scan agrees with what the manual UI considers a tag.
from src.models.caption_item import CaptionItem, _TAG_PREFIX


class UserTagScanWorker(QThread):
    progress = pyqtSignal(int, int)  # files_scanned, files_total
    done = pyqtSignal(int, int)      # new_tags, already_known
    error = pyqtSignal(str)

    def __init__(self, root: Path, parent=None):
        super().__init__(parent)
        self.root = Path(root)

    def run(self):
        try:
            from src.db.engine import get_session_factory
            from src.repositories import user_tag_repo
        except Exception as e:
            self.error.emit(f"DB unavailable: {e}")
            return

        # Collect all .txt files.
        txt_files = [p for p in self.root.rglob("*.txt") if p.is_file()]
        total = len(txt_files)

        new_tags = 0
        already_known = 0
        session = get_session_factory()()
        try:
            for i, f in enumerate(txt_files):
                try:
                    text = f.read_text(encoding="utf-8").strip()
                except OSError:
                    continue
                for raw_tag in _extract_tags(text):
                    name = raw_tag.strip()
                    if not name or "," in name:
                        continue
                    existing = user_tag_repo.get_by_name(session, name)
                    if existing is None:
                        user_tag_repo.upsert(session, name)
                        new_tags += 1
                    else:
                        already_known += 1
                if i % 50 == 0:
                    session.commit()
                self.progress.emit(i + 1, total)
            session.commit()
        except Exception as e:
            session.rollback()
            self.error.emit(str(e))
            return
        finally:
            session.close()

        self.done.emit(new_tags, already_known)


def _extract_tags(text: str) -> list[str]:
    """Parse a `.txt` body using the same conventions as CaptionItem."""
    if not text:
        return []
    m = _TAG_PREFIX.match(text)
    if m:
        return [t.strip() for t in m.group(1).split(",") if t.strip()]
    # No tag prefix => either pure caption or all-tags-no-caption.
    if text[0].isupper():
        return []
    return [t.strip() for t in text.split(",") if t.strip()]
