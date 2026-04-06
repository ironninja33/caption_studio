import re
import shutil
from pathlib import Path

_TAG_CAPTION_BOUNDARY = re.compile(r'([a-z]),\s+([A-Z])')


class CaptionFileService:
    @staticmethod
    def read_caption(image_path: Path) -> str:
        txt = image_path.with_suffix('.txt')
        if txt.exists():
            try:
                return txt.read_text(encoding='utf-8')
            except Exception:
                return ""
        return ""

    @staticmethod
    def write_caption(image_path: Path, text: str):
        txt = image_path.with_suffix('.txt')
        txt.write_text(text, encoding='utf-8')

    @staticmethod
    def parse_tags_and_caption(text: str) -> tuple[list[str], str]:
        text = text.strip()
        if not text:
            return ([], "")
        m = _TAG_CAPTION_BOUNDARY.search(text)
        if m:
            tag_portion = text[:m.start() + 1]
            caption = text[m.start() + 2:].lstrip(", ")
            tags = [t.strip() for t in tag_portion.split(",") if t.strip()]
            return (tags, caption)
        if text[0].isupper():
            return ([], text)
        tags = [t.strip() for t in text.split(",") if t.strip()]
        return (tags, "")

    @staticmethod
    def serialize_tags_and_caption(tags: list[str], caption: str) -> str:
        parts = list(tags)
        if caption:
            parts.append(caption)
        return ", ".join(parts)

    @staticmethod
    def copy_image(src: Path, dest_dir: Path):
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / src.name
        shutil.copy2(src, dest)
