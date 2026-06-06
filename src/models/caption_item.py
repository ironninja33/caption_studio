from dataclasses import dataclass, replace as dc_replace
from pathlib import Path

from PyQt6.QtCore import QObject, QCoreApplication, pyqtSignal


# Caption detector for the .txt parser. A `.txt` body is `tag, tag, ..., [caption]`
# where the caption is just another comma-separated element. We distinguish
# tags from caption by inspecting each token left-to-right and stopping at
# the first one that looks like prose.
#
# A token is "caption-like" iff:
#   - it starts with an uppercase letter (English sentence start), OR
#   - it ends with sentence-terminating punctuation (`.`, `!`, `?`).
#
# This replaces the older `_TAG_PREFIX` regex which incorrectly required
# the captured tag run to end with `,\s+`, causing the LAST tag of an
# all-tags `.txt` (no trailing comma) to be misclassified as a caption.
_CAPTION_END_PUNCT = (".", "!", "?")


def _is_caption_like(s: str) -> bool:
    if not s:
        return False
    if s[0].isupper():
        return True
    return s.endswith(_CAPTION_END_PUNCT)


def parse_caption_text(text: str) -> tuple[list[str], str]:
    """Split a `.txt` body into (tags, caption).

    Walks comma-separated tokens left-to-right; the first caption-like
    token marks the boundary. Everything from there is the caption (with
    internal commas preserved via `", ".join`). Used by both
    `CaptionItem._parse_text` and `_extract_tags` in the user-tag scanner
    so the two stay in lockstep.
    """
    text = text.strip()
    if not text:
        return [], ""
    parts = [p.strip() for p in text.split(",")]
    parts = [p for p in parts if p]
    if not parts:
        return [], ""
    for i, p in enumerate(parts):
        if _is_caption_like(p):
            return parts[:i], ", ".join(parts[i:])
    return parts, ""


# Backwards-compat alias for `from src.models.caption_item import _TAG_PREFIX`
# imports elsewhere. Kept as `None` so a NameError if anything still tries
# to call `.match` on it (vs silently returning the wrong split).
_TAG_PREFIX = None


# State constants — kept in sync with src/repositories/image_tag_repo.py.
# Duplicated here to avoid a hard import dependency from the model layer
# onto the repo (the repo imports SQLAlchemy at module load).
STATE_MANUAL = "manual"
STATE_WHITELIST = "whitelist"
STATE_INDIV_ACCEPTED = "individually_accepted"
STATE_INDIV_BLOCKED = "individually_blocked"
STATE_UNMATCHED = "unmatched"

WRITEABLE_STATES = (STATE_MANUAL, STATE_WHITELIST, STATE_INDIV_ACCEPTED)

# Lower = higher rank. Used by `_dedup_tags` to pick the survivor when two
# rows would have the same lower(tag_text).
_STATE_RANK = {
    STATE_MANUAL: 1,
    STATE_WHITELIST: 2,
    STATE_INDIV_ACCEPTED: 3,
}

# state → legacy origin string, returned by `tag_metadata` for back-compat
# with consumers (chiefly `image_sync_service._reconcile_tags`) that still
# branch on origin strings.
_STATE_TO_ORIGIN = {
    STATE_MANUAL: "user",
    STATE_WHITELIST: "autotag-harmonized",
    STATE_INDIV_ACCEPTED: "autotag",
}


@dataclass(frozen=True)
class TagInstance:
    """One writeable tag instance on one image.

    Frozen so callers cannot mutate a row in place — use `dataclasses.replace`
    to produce a modified copy. Position in `CaptionItem._tags` is the row's
    position in the writeable run; there is no `position` field because the
    list index *is* the position.
    """
    tag_text: str
    state: str
    confidence: float | None = None
    raw_tag: str | None = None
    source_model_id: int | None = None
    user_tag_id: int | None = None


class CaptionItem(QObject):
    """A single image + its parsed tag/caption text.

    Tags in the three writeable states (`manual`, `whitelist`,
    `individually_accepted`) are stored as `TagInstance` rows in a single
    ordered list (`_tags`). The list index *is* the writeable position;
    rearranging the list rearranges the on-disk `.txt`. State is preserved
    per row across drag-reorder and across `sync_from_db` cycles.

    Non-writeable rows (`individually_blocked`, `unmatched`) live in
    separate buckets (`_blocked_passthrough_autotags`,
    `_unmatched_autotags`) because they're displayed in their own runs
    after the writeable run, never written to `.txt`, and never participate
    in user-driven drag-reorder.

    Mutations rewrite the `.txt` and emit `changed`. A DB sync layer
    (`image_sync_service`) mirrors the new state into `image_tag` rows,
    preserving per-row state via the `TagInstance.state` field.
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
        # Writeable run — single ordered list of TagInstance, position-true.
        self._tags: list[TagInstance] = []
        self._caption: str = ""
        self._record_id: int | None = None
        # Non-writeable buckets (unchanged shapes).
        # Raw autotag candidates (raw_tag, confidence) from the most recent
        # autotagger run that did NOT match the harmonization table. Visible
        # in the UI when `hide_unmatched` is off; NEVER written to .txt.
        self._unmatched_autotags: list[tuple[str, float | None]] = []
        # Per-image candidates rerouted away from auto-matching by an
        # `individually_blocked` row. Each tuple:
        # (raw_tag, confidence, canonical_user_tag_name). Canonical name is
        # what the UI displays; raw_tag is the original model output.
        # NEVER written to .txt.
        self._blocked_passthrough_autotags: list[
            tuple[str, float | None, str]
        ] = []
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
            # starts as `manual`. `sync_from_db` runs later and overrides
            # state per row from the DB (which is the source of truth for
            # state). On first ingestion (no DB record), the `manual`
            # default + disk position is exactly what we want.
            self._tags = [
                TagInstance(tag_text=t, state=STATE_MANUAL)
                for t in parsed_tags
            ]

    def _parse_text(self, text: str) -> tuple[list[str], str]:
        return parse_caption_text(text)

    def reload_caption_from_disk(self) -> bool:
        """Re-read just the caption portion of the .txt file. Used to
        pick up captions that landed on disk via an external writer
        (bulk captioner finishing a batch). Returns True if the
        caption changed. Does NOT touch `_tags` — DB-backed state
        (whitelist / accepted / blocked) lives there and would be lost
        by a naive `_load()` re-run."""
        if not self.caption_path.exists():
            return False
        try:
            text = self.caption_path.read_text(encoding="utf-8").strip()
        except OSError:
            return False
        _tags, caption = self._parse_text(text)
        if caption == self._caption:
            return False
        self._caption = caption
        return True

    # ----- Public read API ----------------------------------------------

    @property
    def tags(self) -> list[str]:
        """Writeable tag names in position order (the `.txt` write order)."""
        return [t.tag_text for t in self._tags]

    @tags.setter
    def tags(self, new_tags: list[str]):
        """Bulk-replace the writeable run with the given names. All become
        `state='manual'` — confidence/raw/state metadata is lost because
        the caller didn't carry it. State-preserving alternatives:
        `set_writeable_order` (rearrange existing TagInstances) and
        `reorder_tag` (single-position swap)."""
        self._tags = [
            TagInstance(tag_text=t, state=STATE_MANUAL)
            for t in new_tags
        ]
        self._serialize_and_save()

    @property
    def user_tags(self) -> list[str]:
        """Back-compat — writeable rows with `state='manual'`."""
        return [t.tag_text for t in self._tags if t.state == STATE_MANUAL]

    @property
    def autotag_tags(self) -> list[tuple[str, float]]:
        """Back-compat — writeable rows with `state='whitelist'`,
        as `(name, confidence)` tuples. Confidence falls back to 0.0
        for rows missing one (e.g., pre-tagger-run inserts)."""
        return [
            (t.tag_text, float(t.confidence or 0.0))
            for t in self._tags if t.state == STATE_WHITELIST
        ]

    @property
    def individually_accepted_tags(self) -> list[tuple[str, float | None]]:
        """Back-compat — writeable rows with `state='individually_accepted'`."""
        return [
            (t.tag_text, t.confidence)
            for t in self._tags if t.state == STATE_INDIV_ACCEPTED
        ]

    def tag_metadata(self) -> dict[str, tuple[str, float | None]]:
        """Map lower(name) → (legacy origin string, confidence). Used by
        `image_sync_service._reconcile_tags` to populate `image_tag.origin`
        and `image_tag.confidence` for rows reconciled from disk."""
        return {
            t.tag_text.lower(): (_STATE_TO_ORIGIN[t.state], t.confidence)
            for t in self._tags
        }

    def tag_states(self) -> dict[str, str]:
        """Map lower(name) → state for the writeable run. Used by
        `caption_pane` to render each row with the right color +
        annotation."""
        return {t.tag_text.lower(): t.state for t in self._tags}

    def tag_raws(self) -> dict[str, str | None]:
        """Map lower(name) → raw_tag for the writeable run. Used by
        `caption_pane` to render the `(whitelist, mapped from <raw>)`
        annotation on whitelist autotag rows."""
        return {t.tag_text.lower(): t.raw_tag for t in self._tags}

    # ----- Coverage booleans for the [MAC] state chip -------------------
    # Derived from in-memory state (not the DB) so they refresh
    # automatically when `_tags` / `_caption` change. See
    # `docs/plans/claude_state_indicators.md` G1.

    @property
    def is_user_tagged(self) -> bool:
        """At least one tag row is in the `manual` state — i.e. the
        user has typed at least one tag for this image."""
        return any(t.state == STATE_MANUAL for t in self._tags)

    @property
    def is_autotagged(self) -> bool:
        """The image carries autotag output of any flavor — a matched
        whitelist row, an individually-accepted row, an individually-
        blocked passthrough, or a still-unmatched candidate. Mirrors
        the DB's `autotagged_at IS NOT NULL` signal at a coarser
        granularity."""
        if any(
            t.state in (STATE_WHITELIST, STATE_INDIV_ACCEPTED)
            for t in self._tags
        ):
            return True
        return bool(self._blocked_passthrough_autotags) or bool(
            self._unmatched_autotags
        )

    @property
    def is_captioned(self) -> bool:
        return bool(self._caption)

    # ----- DB sync ------------------------------------------------------

    def sync_from_db(self, session) -> None:
        """Repopulate `_tags` and the non-writeable buckets from
        `image_tag` rows. Writeable rows come back in pure `position`
        order (the same order goes into `_tags`). Per-row state is
        preserved from the DB.
        """
        if self._record_id is None or session is None:
            return
        from src.repositories import image_tag_repo
        from src.repositories.image_tag_repo import (
            STATE_INDIV_BLOCKED as _DB_BLOCKED,
            STATE_UNMATCHED as _DB_UNMATCHED,
            WRITEABLE_STATES as _DB_WRITEABLE,
        )

        writeable_rows = image_tag_repo.list_for_image_in_states(
            session, self._record_id, _DB_WRITEABLE,
        )
        self._tags = [
            TagInstance(
                tag_text=r.tag_text,
                state=r.state,
                confidence=r.confidence,
                raw_tag=r.raw_tag,
                source_model_id=r.source_model_id,
                user_tag_id=r.user_tag_id,
            )
            for r in writeable_rows
        ]

        blocked_rows = image_tag_repo.list_for_image_in_states(
            session, self._record_id, (_DB_BLOCKED,),
        )
        unmatched_rows = image_tag_repo.list_for_image_in_states(
            session, self._record_id, (_DB_UNMATCHED,),
        )
        # Blocked/unmatched are stored DESC by confidence in memory.
        # The caption pane re-sorts them alphabetically for display.
        self._blocked_passthrough_autotags = sorted(
            [
                (r.raw_tag or r.tag_text, r.confidence, r.tag_text)
                for r in blocked_rows
            ],
            key=lambda x: -((x[1] or 0.0)),
        )
        self._unmatched_autotags = sorted(
            [(r.raw_tag or r.tag_text, r.confidence) for r in unmatched_rows],
            key=lambda x: -((x[1] or 0.0)),
        )

    # ----- Caption ------------------------------------------------------

    @property
    def caption(self) -> str:
        return self._caption

    @caption.setter
    def caption(self, val: str):
        self._caption = val
        self._serialize_and_save()

    @property
    def raw_text(self) -> str:
        parts = list(self.tags)
        if self._caption:
            parts.append(self._caption)
        return ", ".join(parts)

    @property
    def search_text(self) -> str:
        """All-on form: writeable tags + caption + unmatched +
        blocked. Used by callers that don't have a scope dropdown of
        their own. Distinct from `raw_text` (which describes what's
        written to the .txt file)."""
        return self.search_text_for(
            writeable=True, non_writeable=True, captions=True,
        )

    def search_text_for(
        self, *, writeable: bool, non_writeable: bool, captions: bool,
    ) -> str:
        """Scope-aware version. The search bar's dropdown lets the user
        narrow the haystack to any combination of:
          - writeable tags (manual / whitelist / individually_accepted)
          - non-writeable rows (individually_blocked / unmatched)
          - captions
        Pass all three True to mirror the full `search_text`. When all
        three are False, returns the empty string — equivalent to "the
        search bar has nothing to match against," which the worker
        treats as a no-result query."""
        parts: list[str] = []
        if writeable:
            parts.extend(self.tags)
        if captions and self._caption:
            parts.append(self._caption)
        if non_writeable:
            for raw, _conf in self._unmatched_autotags:
                if raw:
                    parts.append(raw)
            for raw, _conf, canonical in self._blocked_passthrough_autotags:
                if raw:
                    parts.append(raw)
                if canonical and canonical != raw:
                    parts.append(canonical)
        return ", ".join(parts)

    @property
    def name(self) -> str:
        return self.image_path.name

    @property
    def thumbnail_preview(self) -> str:
        text = self.raw_text.strip()
        return (text[:47] + "...") if len(text) > 50 else text

    # ----- Tag query ----------------------------------------------------

    def has_tag(self, tag: str) -> bool:
        normalized = tag.strip().lower()
        for ti in self._tags:
            if ti.tag_text.lower() == normalized:
                return True
        return False

    # ----- Writeable mutations -----------------------------------------

    def add_tag(self, tag: str) -> bool:
        """Append a manual tag to the end of the writeable run. No-op if
        the name (case-insensitive) is already in the writeable run."""
        name = tag.strip()
        if not name or self.has_tag(name):
            return False
        self._tags.append(TagInstance(tag_text=name, state=STATE_MANUAL))
        self._serialize_and_save()
        return True

    def remove_tag(self, index: int) -> str:
        """Remove the writeable tag at `index`. Returns the removed name."""
        if index < 0 or index >= len(self._tags):
            raise IndexError(index)
        removed = self._tags.pop(index)
        self._serialize_and_save()
        return removed.tag_text

    def rename_tag(self, index: int, new_name: str) -> str:
        """Rename the writeable tag at `index`. Preserves state /
        confidence / raw / model / user_tag_id."""
        if index < 0 or index >= len(self._tags):
            raise IndexError(index)
        old = self._tags[index].tag_text
        self._tags[index] = dc_replace(
            self._tags[index], tag_text=new_name.strip()
        )
        self._serialize_and_save()
        return old

    def reorder_tag(self, from_index: int, to_index: int):
        """Drag-reorder within the writeable run. State is preserved per
        row — only position (list index) changes."""
        if from_index == to_index:
            return
        if from_index < 0 or from_index >= len(self._tags):
            raise IndexError(from_index)
        if to_index < 0 or to_index > len(self._tags):
            raise IndexError(to_index)
        ti = self._tags.pop(from_index)
        self._tags.insert(to_index, ti)
        self._serialize_and_save()

    def set_writeable_order(self, names: list[str]) -> None:
        """Rearrange `_tags` so the writeable names appear in `names`-order.
        State / confidence / raw / model / user_tag_id are preserved per
        TagInstance — only position changes.

        Used by the multi-image common-tag reorder path so each per-image
        list rearranges without flattening state via the `tags` setter.

        Defensive: any TagInstance in `_tags` whose name doesn't appear in
        `names` is appended at the end of `new_order` in current relative
        order, so callers that pass an incomplete list don't lose rows."""
        by_lower: dict[str, TagInstance] = {}
        for ti in self._tags:
            # First occurrence wins on duplicates (dedup is enforced
            # separately by `_dedup_tags`).
            by_lower.setdefault(ti.tag_text.lower(), ti)
        used: set[str] = set()
        new_order: list[TagInstance] = []
        for n in names:
            key = (n or "").strip().lower()
            if not key or key in used:
                continue
            ti = by_lower.get(key)
            if ti is None:
                continue
            # If casing in `names` differs, propagate the new casing.
            if ti.tag_text != n.strip():
                ti = dc_replace(ti, tag_text=n.strip())
            new_order.append(ti)
            used.add(key)
        for ti in self._tags:
            if ti.tag_text.lower() not in used:
                new_order.append(ti)
        self._tags = new_order
        self._serialize_and_save()

    def replace_caption(self, new_caption: str):
        self._caption = new_caption.strip()
        self._serialize_and_save()

    # ----- Autotag results (tagger run) ---------------------------------

    def replace_autotag_section(
        self,
        matched_with_conf: list[tuple[str, float]],
        unmatched_with_conf: list[tuple[str, float | None]],
        blocked_passthrough_with_conf: list[
            tuple[str, float | None, str]
        ] | None = None,
    ):
        """After a tagger run, update the writeable run + unmatched +
        blocked buckets in-memory. Position-preserving for surviving
        whitelist names (the row updates in place; confidence refreshes;
        position is the list index, unchanged). New whitelist names append
        at the end of the writeable run in DESC-confidence order.

        - `manual` rows untouched (rank rule: rank 1 > rank 2).
        - `individually_accepted` rows untouched (user already curated
          them per-image — preserved across runs).
        - Whitelist rows whose name is NOT in the new run are removed.
        - Within `matched_with_conf`, dedup keeps the highest-confidence
          entry per name.
        - `blocked_passthrough_with_conf` entries whose canonical name is
          already a `manual` tag are skipped (the user already accepted
          the tag, so the "review" row would be redundant).
        """
        manual_lower = {
            t.tag_text.lower() for t in self._tags
            if t.state == STATE_MANUAL
        }
        accepted_lower = {
            t.tag_text.lower() for t in self._tags
            if t.state == STATE_INDIV_ACCEPTED
        }

        # Sort matched DESC by conf, dedupe case-insensitively (keep highest).
        sorted_matched = sorted(
            list(matched_with_conf), key=lambda x: -(x[1] or 0.0)
        )
        seen_keys: set[str] = set()
        matched_dedup: list[tuple[str, float]] = []
        for name, conf in sorted_matched:
            name = name.strip()
            key = name.lower()
            if not name:
                continue
            if key in manual_lower or key in accepted_lower:
                continue
            if key in seen_keys:
                continue
            seen_keys.add(key)
            matched_dedup.append((name, float(conf or 0.0)))

        new_meta = {n.lower(): (n, c) for n, c in matched_dedup}

        # Walk _tags. Keep manual + accepted as-is; for whitelist, update
        # in place if name still emitted; drop otherwise.
        result: list[TagInstance] = []
        placed: set[str] = set()
        for ti in self._tags:
            if ti.state == STATE_WHITELIST:
                key = ti.tag_text.lower()
                if key in new_meta:
                    new_name, new_conf = new_meta[key]
                    result.append(dc_replace(
                        ti,
                        tag_text=new_name,
                        confidence=new_conf,
                        raw_tag=new_name,
                    ))
                    placed.add(key)
                # else: whitelist name no longer emitted — drop.
            else:
                result.append(ti)

        # Append truly-new whitelist names (not previously in _tags) at
        # the end, in DESC-conf order (matched_dedup is already sorted).
        for name, conf in matched_dedup:
            key = name.lower()
            if key not in placed:
                result.append(TagInstance(
                    tag_text=name, state=STATE_WHITELIST,
                    confidence=conf, raw_tag=name,
                ))

        self._tags = result

        # Unmatched + blocked buckets (separate runs; not in .txt).
        self._unmatched_autotags = sorted(
            list(unmatched_with_conf), key=lambda x: -((x[1] or 0))
        )
        blocked: list[tuple[str, float | None, str]] = []
        for raw, conf, canon in (blocked_passthrough_with_conf or []):
            if canon.lower() in manual_lower:
                continue
            blocked.append((raw, conf, canon))
        blocked.sort(key=lambda x: -((x[1] or 0)))
        self._blocked_passthrough_autotags = blocked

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
        self._unmatched_autotags.sort(key=lambda x: -((x[1] or 0)))

    def remove_unmatched_autotag(self, raw: str) -> bool:
        """Case-insensitive removal: a user-typed `cat` matches a stored
        unmatched `Cat`. Emits `changed` on success."""
        target = (raw or "").lower()
        for i, (r, _) in enumerate(self._unmatched_autotags):
            if r.lower() == target:
                self._unmatched_autotags.pop(i)
                self.changed.emit()
                return True
        return False

    def has_unmatched_autotag(self, raw: str) -> bool:
        target = (raw or "").lower()
        return any(r.lower() == target for r, _ in self._unmatched_autotags)

    def promote_unmatched_to_user_tag(self, raw: str, user_tag_name: str) -> bool:
        """Move a raw unmatched tag onto the writeable manual list.
        Returns True if the promotion happened."""
        removed = self.remove_unmatched_autotag(raw)
        if not removed:
            return False
        if not self.has_tag(user_tag_name):
            self._tags.append(TagInstance(
                tag_text=user_tag_name.strip(),
                state=STATE_MANUAL,
            ))
            self._serialize_and_save()
        return True

    # ----- Blocked-passthrough autotags (in-memory only) ----------------
    @property
    def blocked_passthrough_autotags(
        self,
    ) -> list[tuple[str, float | None, str]]:
        return list(self._blocked_passthrough_autotags)

    def set_blocked_passthrough_autotags(
        self,
        entries: list[tuple[str, float | None, str]],
    ) -> None:
        self._blocked_passthrough_autotags = sorted(
            list(entries), key=lambda x: -((x[1] or 0)),
        )

    def has_blocked_passthrough(self, raw_or_name: str) -> bool:
        target = (raw_or_name or "").lower()
        return any(
            r.lower() == target or canon.lower() == target
            for r, _, canon in self._blocked_passthrough_autotags
        )

    def remove_blocked_passthrough(self, raw_or_name: str) -> bool:
        """Remove the matching entry (raw OR canonical). Emits `changed`."""
        target = (raw_or_name or "").lower()
        for i, (r, _c, canon) in enumerate(self._blocked_passthrough_autotags):
            if r.lower() == target or canon.lower() == target:
                self._blocked_passthrough_autotags.pop(i)
                self.changed.emit()
                return True
        return False

    def move_autotag_to_blocked(
        self, user_tag_name: str,
    ) -> tuple[str, float | None] | None:
        """Find a writeable `whitelist` row whose name matches and move it
        into `_blocked_passthrough_autotags`. Returns `(name, conf)` of
        the moved entry or None if no match.
        """
        target = (user_tag_name or "").lower()
        for i, ti in enumerate(self._tags):
            if ti.state == STATE_WHITELIST and ti.tag_text.lower() == target:
                self._tags.pop(i)
                self._blocked_passthrough_autotags.append(
                    (ti.tag_text, ti.confidence, user_tag_name),
                )
                self._blocked_passthrough_autotags.sort(
                    key=lambda x: -((x[1] or 0)),
                )
                self._serialize_and_save()
                return (ti.tag_text, ti.confidence)
        return None

    def rename_tag_by_name(self, old: str, new: str) -> bool:
        """Rename every occurrence of `old` in `_tags` (case-insensitive),
        preserving state / confidence / raw / model. Returns True if
        anything changed."""
        old_lower = (old or "").strip().lower()
        new_name = (new or "").strip()
        if not old_lower or not new_name:
            return False
        changed = False
        for i, ti in enumerate(self._tags):
            if ti.tag_text.lower() == old_lower:
                self._tags[i] = dc_replace(ti, tag_text=new_name)
                changed = True
        if changed:
            self._serialize_and_save()
        return changed

    def demote_matched_to_unmatched(
        self, tag_name: str,
    ) -> tuple[str, float | None] | None:
        """Move a writeable `whitelist` row to the unmatched bucket.
        Returns `(name, conf)` of the demoted row or None if no match."""
        target = (tag_name or "").lower()
        for i, ti in enumerate(self._tags):
            if ti.state == STATE_WHITELIST and ti.tag_text.lower() == target:
                removed = self._tags.pop(i)
                already_unmatched = any(
                    r.lower() == target for r, _ in self._unmatched_autotags
                )
                if not already_unmatched:
                    self._unmatched_autotags.append(
                        (removed.tag_text, removed.confidence)
                    )
                    self._unmatched_autotags.sort(
                        key=lambda x: -((x[1] or 0)),
                    )
                self._serialize_and_save()
                return (removed.tag_text, removed.confidence)
        return None

    def accept_blocked_passthrough_to_user_tag(
        self, user_tag_name: str,
    ) -> bool:
        """`a`-key path for a blocked row: drop the blocked entry, append
        the canonical name as a manual row. Returns True on success."""
        removed = self.remove_blocked_passthrough(user_tag_name)
        if not removed:
            return False
        if not self.has_tag(user_tag_name):
            self._tags.append(TagInstance(
                tag_text=user_tag_name.strip(),
                state=STATE_MANUAL,
            ))
            self._serialize_and_save()
        return True

    # ----- Serialization ------------------------------------------------

    def _dedup_tags(self) -> None:
        """Enforce one row per lower(tag_text) in `_tags`. Survivor =
        lowest STATE_RANK (manual > whitelist > accepted). Position of
        survivor preserved (its list index). Other instances dropped."""
        if len(self._tags) < 2:
            return
        seen_index: dict[str, int] = {}
        keep: list[bool] = [True] * len(self._tags)
        for i, ti in enumerate(self._tags):
            key = ti.tag_text.lower()
            prev = seen_index.get(key)
            if prev is None:
                seen_index[key] = i
                continue
            prev_rank = _STATE_RANK.get(self._tags[prev].state, 99)
            this_rank = _STATE_RANK.get(ti.state, 99)
            if this_rank < prev_rank:
                # New row outranks the prior survivor — drop the old one.
                keep[prev] = False
                seen_index[key] = i
            else:
                keep[i] = False
        if not all(keep):
            self._tags = [ti for ti, k in zip(self._tags, keep) if k]

    # Back-compat alias — some tests / older internal callers may still
    # reach for the old name.
    _dedup_lists = _dedup_tags

    def _serialize_and_save(self):
        self._dedup_tags()
        parts = [t.tag_text for t in self._tags]
        if self._caption:
            parts.append(self._caption)
        text = ", ".join(parts)
        self.caption_path.write_text(text, encoding="utf-8")
        self.changed.emit()
