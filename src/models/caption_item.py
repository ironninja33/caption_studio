import re
from pathlib import Path

from PyQt6.QtCore import QObject, QCoreApplication, pyqtSignal

# Widened per §4.6 of the design plan. Tag characters now include underscore,
# hyphen, apostrophe, and parentheses to round-trip real autotagger output
# (e.g. `cat_ears`, `looking_at_viewer`, `cat_(animal)`, `o'clock`).
# Uppercase letters are intentionally NOT in the tag class so the existing
# "first uppercase letter = caption boundary" heuristic still works.
#
# The middle-and-end portion is wrapped in `(?:...)?` so a single-character
# first tag is also accepted (e.g. `u, A caption.`); without this the regex
# requires ≥2 chars in the tag prefix and short tags fall through to the
# "all-tags-no-caption" branch.
_TAG_PREFIX = re.compile(
    r"^([a-z0-9_()'\-](?:[a-z0-9_()'\-, ]*[a-z0-9_()'\-])?),\s+"
)


class CaptionItem(QObject):
    """A single image + its parsed tag/caption text.

    Internally, tags are tracked in two ordered lists:

    - `_user_tags` — tags added manually by the user (or carried over from
      disk on first load; we can't tell them apart by reading the .txt).
    - `_autotag_tags` — matched autotags from the most recent tagger run,
      sorted by descending confidence. Wiped and re-populated whenever the
      user runs the tagger again on this image.

    The `.txt` on disk is `[user tags, matched autotags (DESC conf), caption]`,
    so a downstream training pipeline reading the file gets the same order
    as the UI. The `tags` property exposes the combined list in disk order
    for back-compat with code that doesn't care about origin.

    Mutations rewrite the `.txt` and emit `changed`. The signal lets a DB
    sync layer mirror the new state (origin + confidence per tag) into the
    `image_tag` table.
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
        self._user_tags: list[str] = []
        # (name, confidence) sorted DESC by confidence.
        self._autotag_tags: list[tuple[str, float]] = []
        self._caption: str = ""
        self._record_id: int | None = None
        # Raw autotag candidates (raw_tag, confidence) from the most recent
        # autotagger run that did NOT match the harmonization table. Visible
        # in the UI when `hide_unmatched` is off; NEVER written to .txt.
        # Sorted DESC by confidence (highest probability first).
        self._unmatched_autotags: list[tuple[str, float | None]] = []
        self._load()

    # ----- DB record linkage --------------------------------------------
    @property
    def record_id(self) -> int | None:
        return self._record_id

    def set_record_id(self, rec_id: int | None) -> None:
        self._record_id = rec_id

    @property
    def caption_path(self) -> Path:
        return self.image_path.with_suffix(".txt")

    def _load(self):
        if self.caption_path.exists():
            text = self.caption_path.read_text(encoding="utf-8").strip()
            parsed_tags, self._caption = self._parse_text(text)
            # On reload from disk we can't tell user vs autotag — everything
            # goes into _user_tags. Re-running the tagger will populate
            # _autotag_tags with confidences; the controller's DB-sync hook
            # will then update image_tag.origin/confidence for those rows.
            self._user_tags = parsed_tags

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
        """Combined view: user tags first, then matched autotags in DESC
        confidence order. This is the order written to the `.txt`."""
        return list(self._user_tags) + [n for n, _ in self._autotag_tags]

    @tags.setter
    def tags(self, new_tags: list[str]):
        """Bulk-replace the tag list. Treats everything as user-origin since
        the caller doesn't carry confidence info."""
        self._user_tags = list(new_tags)
        self._autotag_tags = []
        self._serialize_and_save()

    @property
    def user_tags(self) -> list[str]:
        return list(self._user_tags)

    @property
    def autotag_tags(self) -> list[tuple[str, float]]:
        return list(self._autotag_tags)

    def tag_metadata(self) -> dict[str, tuple[str, float | None]]:
        """Map of tag-name-lower → (origin, confidence). Used by the DB-sync
        layer to populate `image_tag.origin` and `image_tag.confidence`."""
        out: dict[str, tuple[str, float | None]] = {}
        for name in self._user_tags:
            out[name.lower()] = ("user", None)
        for name, conf in self._autotag_tags:
            # Autotag-origin overrides if the name appears in both lists
            # (shouldn't happen because we dedup in replace_autotag_section,
            # but be defensive).
            out[name.lower()] = ("autotag-harmonized", conf)
        return out

    @property
    def caption(self) -> str:
        return self._caption

    @caption.setter
    def caption(self, val: str):
        self._caption = val
        self._serialize_and_save()

    @property
    def raw_text(self) -> str:
        parts = self.tags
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
        for t in self._user_tags:
            if t.lower() == normalized:
                return True
        for n, _ in self._autotag_tags:
            if n.lower() == normalized:
                return True
        return False

    def add_tag(self, tag: str) -> bool:
        """Append a user-origin tag (post-autotag section). Dedups against
        both user and autotag lists case-insensitively."""
        if self.has_tag(tag):
            return False
        self._user_tags.append(tag.strip())
        self._serialize_and_save()
        return True

    def remove_tag(self, index: int) -> str:
        """Remove the tag at `index` from the combined `tags` view. Pops
        from whichever underlying list it lives in."""
        if index < 0:
            raise IndexError(index)
        if index < len(self._user_tags):
            removed = self._user_tags.pop(index)
        else:
            j = index - len(self._user_tags)
            if j >= len(self._autotag_tags):
                raise IndexError(index)
            removed, _ = self._autotag_tags.pop(j)
        self._serialize_and_save()
        return removed

    def rename_tag(self, index: int, new_name: str) -> str:
        """Rename the tag at `index` in the combined view, preserving its
        origin (user or autotag) and confidence."""
        if index < 0:
            raise IndexError(index)
        if index < len(self._user_tags):
            old = self._user_tags[index]
            self._user_tags[index] = new_name.strip()
        else:
            j = index - len(self._user_tags)
            if j >= len(self._autotag_tags):
                raise IndexError(index)
            old, conf = self._autotag_tags[j]
            self._autotag_tags[j] = (new_name.strip(), conf)
        self._serialize_and_save()
        return old

    def reorder_tag(self, from_index: int, to_index: int):
        """Drag-reorder over the combined view. Since the user is now
        explicitly controlling the order, we collapse everything into
        `_user_tags` — autotag origin and confidences are lost. Re-running
        the tagger restores them."""
        combined = self.tags
        tag = combined.pop(from_index)
        combined.insert(to_index, tag)
        self._user_tags = combined
        self._autotag_tags = []
        self._serialize_and_save()

    def replace_caption(self, new_caption: str):
        self._caption = new_caption.strip()
        self._serialize_and_save()

    # ----- Autotag results (tagger run) ---------------------------------

    def replace_autotag_section(
        self,
        matched_with_conf: list[tuple[str, float]],
        unmatched_with_conf: list[tuple[str, float | None]],
    ):
        """After a tagger run, replace the matched-autotag section of the
        saved tag list (sorted DESC by confidence) and update the in-memory
        unmatched list (also sorted DESC). User tags are untouched.

        - Matched tags whose name already exists in `_user_tags` (case-
          insensitive) are skipped — keeping the user's manual entry.
        - Within the matched set, names are deduped (case-insensitive); the
          highest-confidence entry wins.
        - Writes the `.txt` and emits `changed` once at the end.
        """
        user_lower = {t.lower() for t in self._user_tags}
        # Sort by confidence DESC first so dedup keeps the highest-conf row.
        sorted_matched = sorted(
            list(matched_with_conf), key=lambda x: -(x[1] or 0.0)
        )
        seen: set[str] = set()
        deduped: list[tuple[str, float]] = []
        for name, conf in sorted_matched:
            name = name.strip()
            key = name.lower()
            if not name or key in user_lower or key in seen:
                continue
            seen.add(key)
            deduped.append((name, float(conf or 0.0)))
        self._autotag_tags = deduped
        self._unmatched_autotags = sorted(
            list(unmatched_with_conf), key=lambda x: -((x[1] or 0))
        )
        self._serialize_and_save()

    # ----- Unmatched autotags (in-memory only) --------------------------
    @property
    def unmatched_autotags(self) -> list[tuple[str, float | None]]:
        return list(self._unmatched_autotags)

    def set_unmatched_autotags(
        self, raw_tags: list[tuple[str, float | None]],
    ) -> None:
        """Replace the unmatched list. Sorts DESC by confidence so the UI
        renders highest-probability first."""
        self._unmatched_autotags = sorted(
            list(raw_tags), key=lambda x: -((x[1] or 0))
        )

    def add_unmatched_autotag(self, raw: str, conf: float | None = None) -> None:
        if any(r == raw for r, _ in self._unmatched_autotags):
            return
        self._unmatched_autotags.append((raw, conf))
        # Keep DESC-by-conf invariant.
        self._unmatched_autotags.sort(key=lambda x: -((x[1] or 0)))

    def remove_unmatched_autotag(self, raw: str) -> bool:
        """Case-insensitive removal: a user-typed `cat` will match a stored
        unmatched `Cat` from a tagger model that emits capitalized tokens."""
        target = (raw or "").lower()
        for i, (r, _) in enumerate(self._unmatched_autotags):
            if r.lower() == target:
                self._unmatched_autotags.pop(i)
                return True
        return False

    def has_unmatched_autotag(self, raw: str) -> bool:
        target = (raw or "").lower()
        return any(r.lower() == target for r, _ in self._unmatched_autotags)

    def promote_unmatched_to_user_tag(self, raw: str, user_tag_name: str) -> bool:
        """Move a raw unmatched tag onto the canonical (user) tag list.
        Removes the unmatched entry. Returns True if the promotion happened.
        """
        removed = self.remove_unmatched_autotag(raw)
        if not removed:
            return False
        # Skip duplicates against either internal list (case-insensitive).
        if not self.has_tag(user_tag_name):
            self._user_tags.append(user_tag_name.strip())
            self._serialize_and_save()
        return True

    def _serialize_and_save(self):
        parts = self.tags  # already user-then-autotag in DESC conf order
        if self._caption:
            parts.append(self._caption)
        text = ", ".join(parts)
        self.caption_path.write_text(text, encoding="utf-8")
        self.changed.emit()
