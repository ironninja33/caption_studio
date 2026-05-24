"""Move `CaptionItem`s between subdirectories.

Pure-logic service: the caller decides which items to move (e.g. from a
drag-and-drop confirmation flow); this module performs the physical move
on disk, updates `CaptionItem.image_path` / `subdirectory` so subsequent
`_serialize_and_save()` writes to the new location, and bumps
`image_record.last_path` so the DB reflects the new location.

Hazards baked in:
    1. `CaptionItem.caption_path` is derived from `image_path`. Path-set
       MUST happen *after* the physical move; subdirectory-set after that.
    2. The image hash is content-based; a move does not change it, so we
       do an in-place `UPDATE` on `image_record.last_path` rather than
       re-keying child tables.
    3. If a file with the same name already exists in the target dir, the
       move is skipped for that item and reported as a collision. No
       overwrites — the user can rename and retry.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.models.caption_item import CaptionItem
from src.repositories import image_record_repo


@dataclass
class MoveResult:
    moved: list[CaptionItem] = field(default_factory=list)
    # (item, attempted_destination) — file already existed at the target.
    collisions: list[tuple[CaptionItem, Path]] = field(default_factory=list)
    # (item, error message) — shutil.move (or DB write) raised.
    failed: list[tuple[CaptionItem, str]] = field(default_factory=list)

    def summary(self) -> str:
        lines = []
        if self.moved:
            lines.append(f"Moved: {len(self.moved)}")
        if self.collisions:
            lines.append(f"Skipped (name collision): {len(self.collisions)}")
            for item, dst in self.collisions[:10]:
                lines.append(f"  - {item.image_path.name} → {dst}")
            if len(self.collisions) > 10:
                lines.append(f"  …and {len(self.collisions) - 10} more")
        if self.failed:
            lines.append(f"Failed: {len(self.failed)}")
            for item, reason in self.failed[:10]:
                lines.append(f"  - {item.image_path.name}: {reason}")
            if len(self.failed) > 10:
                lines.append(f"  …and {len(self.failed) - 10} more")
        return "\n".join(lines) or "No moves performed."


def move_items(
    items: list[CaptionItem],
    target_dir: Path,
    target_subdir_name: str,
    session=None,
) -> MoveResult:
    """Move `items` (image file + .txt sidecar if present) into
    `target_dir`. Mutates each successfully-moved item's `image_path` and
    `subdirectory` fields. If `session` is provided, also updates
    `image_record.last_path` for items that have a `record_id`.

    The caller is responsible for:
      - filtering out items that are already in `target_subdir_name`,
      - committing the DB session after this returns (if it owns it),
      - rebucketing the in-memory `ImageCollectionModel`.
    """
    result = MoveResult()
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    for item in items:
        dst_img = target_dir / item.image_path.name
        if dst_img.exists():
            result.collisions.append((item, dst_img))
            continue

        old_caption = item.caption_path
        dst_txt = dst_img.with_suffix(".txt")

        try:
            shutil.move(str(item.image_path), str(dst_img))
        except OSError as e:
            result.failed.append((item, str(e)))
            continue

        # Move the .txt sidecar if it exists. A missing sidecar is normal
        # for newly-tagged images; a failure here is *not* fatal because
        # the image already moved — best to leave the .txt as orphaned
        # for the user to investigate rather than try to roll back the
        # image move.
        if old_caption.exists():
            try:
                shutil.move(str(old_caption), str(dst_txt))
            except OSError as e:
                result.failed.append((item, f".txt move failed: {e}"))
                # Image already moved; continue with the path mutation so
                # state stays consistent.

        # CRITICAL: image_path drives caption_path. Update it before any
        # future serialize.
        item.image_path = dst_img
        item.subdirectory = target_subdir_name

        # DB: in-place last_path update (no re-key — same hash).
        if session is not None and item.record_id is not None:
            try:
                image_record_repo.update_path_by_id(
                    session, item.record_id, dst_img,
                )
            except Exception as e:
                # Don't roll back the disk move on DB failure — the user
                # would lose data. Surface the warning instead.
                result.failed.append((item, f"DB update failed: {e}"))

        result.moved.append(item)

    return result
