from pathlib import Path

from PyQt6.QtCore import QObject, pyqtSignal

from src.utils.config import IMAGE_EXTENSIONS


class DirectoryModel(QObject):
    directory_changed = pyqtSignal(str)
    subdirectories_changed = pyqtSignal(list)

    def __init__(self):
        super().__init__()
        self.root_directory: Path | None = None
        self.subdirectories: list[str] = []
        self.mode: str = "root"

    def load_root(self, path: str):
        p = Path(path)
        if not p.is_dir():
            return
        self.root_directory = p

        has_images = any(
            f.suffix.lower() in IMAGE_EXTENSIONS
            for f in p.iterdir()
            if f.is_file()
        )
        subdirs = sorted([
            d.name for d in p.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        ])

        if has_images and not subdirs:
            self.mode = "single"
            self.subdirectories = []
        else:
            self.mode = "root"
            self.subdirectories = subdirs

        self.directory_changed.emit(str(p))
        self.subdirectories_changed.emit(self.subdirectories)

    def get_subdirectory_path(self, name: str) -> Path:
        return self.root_directory / name

    def get_all_subdirectory_paths(self) -> list[Path]:
        if self.mode == "single":
            return [self.root_directory]
        return [self.root_directory / name for name in self.subdirectories]
