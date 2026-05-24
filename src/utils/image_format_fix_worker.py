"""Bulk image-format fix worker.

Phase 1: walk the directory + Tier-1 sniff. Cheap, per-file progress.
Phase 2: fix every problematic file in a process pool (CPU-bound decode +
re-encode). Each fix commits its DB-sync transaction inside the worker so
a mid-batch crash leaves earlier fixes durable.

Signals:
    scan_progress(done, total, current_path)
    fix_progress(done, total, current_path)
    image_fixed(original_path, final_path, status, reason)
    error(path, reason)              # never raised by the worker — exposed
                                     # if a future caller wants it
    finished_summary(dict)           # {status_label: count, ...}
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import QThread, pyqtSignal

from src.utils.image_format_fixer import (
    FixResult, ImageDiagnosis, _detect, fix_image, iter_images,
    move_db_record,
)


def _fix_one(path_str: str, dry_run: bool) -> dict:
    """Top-level (picklable) function for the process pool worker."""
    res = fix_image(Path(path_str), dry_run=dry_run)
    return {
        "original_path": str(res.original_path),
        "final_path": str(res.final_path),
        "status": res.status,
        "reason": res.reason,
        "old_image_hash": res.old_image_hash,
        "new_image_hash": res.new_image_hash,
    }


def _max_workers() -> int:
    cpu = os.cpu_count() or 4
    return max(1, min(8, cpu))


class ImageFormatFixWorker(QThread):
    scan_progress = pyqtSignal(int, int, str)   # done, total, current_path
    fix_progress = pyqtSignal(int, int, str)
    image_fixed = pyqtSignal(str, str, str, str)  # original, final, status, reason
    error = pyqtSignal(str, str)
    finished_summary = pyqtSignal(dict)

    def __init__(
        self,
        root: Path,
        *,
        recursive: bool = True,
        dry_run: bool = False,
        deep_verify: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self.root = Path(root)
        self.recursive = recursive
        self.dry_run = dry_run
        self.deep_verify = deep_verify
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    # ------------------------------------------------------------------
    # Phase 1: walk + sniff
    # ------------------------------------------------------------------

    def _scan(self) -> list[tuple[Path, ImageDiagnosis]]:
        # Materialize the full path list first so we can show a determinate
        # progress bar. rglob() over typical datasets is fast enough.
        paths = list(iter_images(self.root, recursive=self.recursive))
        total = len(paths)
        problematic: list[tuple[Path, ImageDiagnosis]] = []
        for i, p in enumerate(paths):
            if self._stop.is_set():
                break
            diag = _detect(p, deep=self.deep_verify)
            if diag.status != "ok":
                problematic.append((p, diag))
            self.scan_progress.emit(i + 1, total, str(p))
        return problematic

    # ------------------------------------------------------------------
    # Phase 2: fix in process pool
    # ------------------------------------------------------------------

    def _fix_all(self, candidates: list[tuple[Path, ImageDiagnosis]]) -> dict:
        summary: dict = {
            "scanned": 0, "ok_unchanged": 0, "reencoded_in_place": 0,
            "renamed": 0, "converted_webp": 0, "would_fix": 0, "failed": 0,
        }
        if not candidates:
            return summary

        path_strs = [str(p) for p, _ in candidates]
        total = len(path_strs)
        done = 0

        try:
            with ProcessPoolExecutor(max_workers=_max_workers()) as pool:
                futures = {
                    pool.submit(_fix_one, p, self.dry_run): p for p in path_strs
                }
                for fut in as_completed(futures):
                    if self._stop.is_set():
                        # Best-effort: signal pool shutdown, drop pending
                        # work. cancel_futures=True (3.9+) refuses pending
                        # submissions.
                        pool.shutdown(wait=False, cancel_futures=True)
                        break
                    src = futures[fut]
                    try:
                        result = fut.result()
                    except Exception as e:
                        summary["failed"] += 1
                        done += 1
                        self.image_fixed.emit(src, src, "failed", str(e))
                        self.fix_progress.emit(done, total, src)
                        continue

                    status = result["status"]
                    summary[status] = summary.get(status, 0) + 1
                    self.image_fixed.emit(
                        result["original_path"], result["final_path"],
                        status, result["reason"],
                    )
                    # Re-key DB rows from the old hash to the new on
                    # successful rename / webp conversion. The main process
                    # owns the DB session — the worker emits the hashes and
                    # the main thread does the move (we do it here for
                    # simplicity since this thread is in the main process).
                    if not self.dry_run and status in (
                        "converted_webp", "renamed",
                    ):
                        move_db_record(
                            result.get("old_image_hash"),
                            result.get("new_image_hash"),
                            Path(result["final_path"]),
                        )
                    done += 1
                    self.fix_progress.emit(done, total, result["final_path"])
        except Exception as e:
            # Surfaced via the `error` signal so the dialog can log it.
            self.error.emit(str(self.root), f"pool failed: {e}")

        return summary

    # ------------------------------------------------------------------
    # run()
    # ------------------------------------------------------------------

    def run(self):
        candidates = self._scan()
        if self._stop.is_set():
            self.finished_summary.emit({"cancelled": True})
            return
        summary = self._fix_all(candidates)
        summary["scanned"] = sum(1 for _ in iter_images(
            self.root, recursive=self.recursive,
        ))
        summary["candidates"] = len(candidates)
        summary["dry_run"] = self.dry_run
        self.finished_summary.emit(summary)
