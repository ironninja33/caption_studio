import shutil
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal

from src.utils.config import IMAGE_EXTENSIONS


class MergeWorker(QThread):
    progress = pyqtSignal(int, int)
    merge_complete = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(
        self,
        source_dirs: list[Path],
        output_root: Path,
        conflict_mode: str,
        delete_source: bool,
    ):
        super().__init__()
        self.source_dirs = source_dirs
        self.output_root = output_root
        self.conflict_mode = conflict_mode
        self.delete_source = delete_source

    def run(self):
        try:
            self._do_merge()
        except Exception as e:
            self.error.emit(str(e))

    def _do_merge(self):
        # Count total image files
        total = 0
        for src_dir in self.source_dirs:
            for f in src_dir.iterdir():
                if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
                    total += 1

        # Copy files
        current = 0
        for src_dir in self.source_dirs:
            target_dir = self.output_root / src_dir.name
            target_dir.mkdir(parents=True, exist_ok=True)

            image_files = sorted(
                f for f in src_dir.iterdir()
                if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            )

            for image_file in image_files:
                target_image = target_dir / image_file.name
                caption_file = image_file.with_suffix(".txt")
                target_caption = target_image.with_suffix(".txt")

                if target_image.exists() and self.conflict_mode == "keep":
                    current += 1
                    self.progress.emit(current, total)
                    continue

                shutil.copy2(image_file, target_image)
                if caption_file.exists():
                    shutil.copy2(caption_file, target_caption)

                current += 1
                self.progress.emit(current, total)

        # Delete source if requested
        if self.delete_source:
            for src_dir in self.source_dirs:
                for f in src_dir.iterdir():
                    if f.is_file():
                        f.unlink()
                try:
                    src_dir.rmdir()
                except OSError:
                    pass

        self.merge_complete.emit()
