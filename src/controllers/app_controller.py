import os
from pathlib import Path

from PyQt6.QtWidgets import QFileDialog

from src.models.settings import AppSettings
from src.models.directory_model import DirectoryModel
from src.models.image_collection import ImageCollectionModel
from src.models.tag_vocabulary import TagVocabulary
from src.views.main_window import MainWindow
from src.views.manual.manual_view import ManualCaptionerView
from src.views.bulk.bulk_view import BulkCaptionerView
from src.controllers.manual_controller import ManualCaptionerController
from src.controllers.bulk_controller import BulkCaptionerController
from src.controllers.settings_controller import SettingsController


class AppController:
    def __init__(self, main_window: MainWindow):
        self.main_window = main_window

        # Shared models
        self.settings = AppSettings.instance()
        self.directory_model = DirectoryModel()
        self.collection_model = ImageCollectionModel()
        self.tag_vocabulary = TagVocabulary()

        # Create tab views and replace placeholders
        self.manual_view = ManualCaptionerView()
        self.bulk_view = BulkCaptionerView()

        self.main_window.set_manual_view(self.manual_view)
        self.main_window.set_bulk_view(self.bulk_view)

        # SettingsController owns the Gemini model cache and the shared
        # populate_gemini_dropdown helper; sub-controllers receive it.
        self.settings_controller = SettingsController(
            self.settings, collection_model=self.collection_model,
        )
        # Route harmonization-tab user-tag renames into the open dataset so
        # .txt files on disk reflect the new name (and the in-memory
        # vocabulary updates).
        self.settings_controller.user_tag_renamed.connect(
            self._on_user_tag_renamed
        )
        # Auto-promote: a new (raw_tag → user_tag) mapping added in the
        # harmonization tab must immediately update any pre-existing
        # unmatched rows on loaded images.
        self.settings_controller.mapping_added.connect(
            self._on_mapping_added
        )

        self.manual_controller = ManualCaptionerController(
            self.manual_view,
            self.collection_model,
            self.tag_vocabulary,
            self.directory_model,
            self.settings,
            main_window=self.main_window,
            settings_controller=self.settings_controller,
        )
        self.bulk_controller = BulkCaptionerController(
            self.bulk_view,
            self.directory_model,
            self.settings,
            settings_controller=self.settings_controller,
        )
        # When a bulk caption job finishes, autocaptioned_at gets bumped
        # for every reconciled image — that invalidates any prior review
        # state. Refresh the manual pane's review badges so the user can
        # see which images need another look.
        self.bulk_controller.caption_reconcile_done.connect(
            self.manual_controller._refresh_review_badges_for_displayed
        )

        # Kick off a background Gemini-models refresh if the cache is stale.
        self.settings_controller.refresh_gemini_models(force=False)

        # Wire main-window signals
        self.main_window.open_directory_signal.connect(self.open_directory)
        self.main_window.refresh_signal.connect(self.refresh)
        self.main_window.merge_signal.connect(self.open_merge_dialog)
        self.main_window.upload_hf_signal.connect(self.open_hf_upload_dialog)
        self.main_window.open_settings_signal.connect(self.open_settings)
        self.main_window.select_untagged_signal.connect(
            lambda: self.manual_controller.on_select_untagged("all")
        )
        self.main_window.select_untagged_current_signal.connect(
            lambda: self.manual_controller.on_select_untagged("current_subdir")
        )
        self.main_window.select_uncaptioned_signal.connect(
            lambda: self.bulk_controller.on_select_uncaptioned()
        )
        self.main_window.fix_formats_signal.connect(self.open_fix_formats_dialog)
        self.main_window.unmatched_dashboard_signal.connect(
            self.open_unmatched_dashboard
        )
        self.main_window.reset_reviews_signal.connect(self.on_reset_all_reviews)
        # Hold a ref so the modeless dialog isn't GC'd while open.
        self._unmatched_dashboard = None
        self._unmatched_dashboard_ctrl = None

        # Restore last session directory if available and still exists
        last = self.settings.last_root_directory
        if last and os.path.isdir(last):
            self._load_directory(last)

        # First-run onboarding (§3.7).
        self._maybe_prompt_user_tag_onboarding()

    # ------------------------------------------------------------------
    # Directory handling
    # ------------------------------------------------------------------

    def refresh(self):
        root = self.directory_model.root_directory
        if not root:
            return
        if self.manual_controller.is_busy():
            return
        self.directory_model.load_root(str(root))
        self.manual_controller.refresh()
        self.bulk_controller.on_directory_loaded()

    def open_directory(self):
        start = self.settings.last_root_directory or ""
        path = QFileDialog.getExistingDirectory(
            self.main_window, "Open Directory", start
        )
        if path:
            self._load_directory(path)

    def _load_directory(self, path: str):
        self.directory_model.load_root(path)
        self.settings.last_root_directory = path
        self.settings.save()
        self.main_window.setWindowTitle(f"Caption Studio: {path}")

        self.manual_controller.on_directory_loaded()
        self.bulk_controller.on_directory_loaded()

        # §3.5 — pop the auto-populate-from-history dialog if any image hash
        # in the freshly-loaded directory matches a prior `image_record`.
        # We defer it via QTimer so it runs after the directory-load worker
        # has finished and reconciliation populated image_record.
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(500, self._maybe_prompt_history_autopopulate)

    def _maybe_prompt_history_autopopulate(self):
        """§3.5 auto-populate prompt. Walks images on disk, checks DB for
        prior hash matches that have stored tags or captions which are NOT
        present on disk. If any exist, offer to restore."""
        from src.db.engine import get_session_factory
        from src.services import image_sync_service
        from src.repositories import image_record_repo
        from src.utils.image_hash import image_hash
        from src.db.schema import ImageTag, ImageCaptionCurrent
        from sqlalchemy import select, exists

        # Collect ALL CaptionItems freshly loaded.
        items = []
        for subdir_items in self.collection_model._all_items.values():
            items.extend(subdir_items)
        if not items:
            return

        candidates: list[tuple] = []  # (item, rec_id, has_tags, has_caption)
        try:
            session_factory = get_session_factory()
        except Exception:
            return
        session = session_factory()
        try:
            for item in items:
                # Only offer to restore if the on-disk .txt is MISSING.
                if item.caption_path.exists():
                    continue
                if not item.image_path.exists():
                    continue
                try:
                    h = image_hash(item.image_path)
                except Exception:
                    continue
                rec = image_record_repo.get_by_hash(session, h)
                if rec is None:
                    continue
                has_tags = session.execute(
                    select(exists().where(ImageTag.image_id == rec.id))
                ).scalar_one()
                has_caption = session.execute(
                    select(exists().where(ImageCaptionCurrent.image_id == rec.id))
                ).scalar_one()
                if has_tags or has_caption:
                    candidates.append((item, rec.id, bool(has_tags), bool(has_caption)))
        finally:
            session.close()

        if not candidates:
            return

        from PyQt6.QtWidgets import QMessageBox
        n_tagged = sum(1 for _, _, t, _ in candidates if t)
        n_captioned = sum(1 for _, _, _, c in candidates if c)
        reply = QMessageBox.question(
            self.main_window,
            "Restore from history?",
            f"{len(candidates)} image(s) in this directory match prior records "
            f"({n_tagged} already tagged, {n_captioned} already captioned). "
            f"Auto-populate the missing .txt files from history?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        # Apply: write the prior tags/caption to disk via the existing
        # CaptionItem setters so the .txt + signal fire normally.
        session = session_factory()
        try:
            from src.repositories import image_tag_repo, image_caption_repo
            for item, rec_id, _t, _c in candidates:
                tags = [r.tag_text for r in image_tag_repo.list_for_image(session, rec_id)]
                cap = image_caption_repo.get(session, rec_id)
                if tags or cap is not None:
                    # Apply atomically — setters fire the signal which the
                    # sync service then mirrors back. Tags first so position
                    # is established, then caption.
                    item.set_record_id(rec_id)
                    if tags:
                        item.tags = tags
                    if cap is not None and cap.text:
                        item.replace_caption(cap.text)
        finally:
            session.close()

        # Refresh the manual UI so restored content is visible.
        self.manual_controller._render_active_item() if (
            hasattr(self.manual_controller, "_render_active_item")
            and self.manual_controller._primary_index >= 0
        ) else None

    def _on_user_tag_renamed(self, old_name: str, new_name: str):
        """Apply a user_tag rename to the open dataset: every CaptionItem
        that carries `old_name` (case-insensitive) gets its tag updated to
        `new_name`. If `new_name` is already present on an item (merge case),
        the duplicate is deduped to a single entry."""
        if not old_name or not new_name:
            return
        old_lower = old_name.strip().lower()
        new_lower = new_name.strip().lower()
        for item in self.collection_model.get_all_items_flat():
            tags = item.tags
            changed = False
            new_tags: list[str] = []
            seen_lower: set[str] = set()
            for tag in tags:
                if tag.strip().lower() == old_lower:
                    candidate = new_name
                    changed = True
                else:
                    candidate = tag
                if candidate.lower() in seen_lower:
                    # Merge dedupe — drop the second occurrence.
                    changed = True
                    continue
                seen_lower.add(candidate.lower())
                new_tags.append(candidate)
            if changed:
                item.tags = new_tags
        # In-memory vocabulary follows suit.
        self.tag_vocabulary.rename_tag(old_name, new_name)
        # Refresh the manual UI to pick up the new name on the active item.
        if hasattr(self.manual_controller, "_render_active_item"):
            self.manual_controller._render_active_item()

    def open_fix_formats_dialog(self):
        """File menu → Fix image formats... Opens the dialog rooted at the
        current dataset (or asks the user to pick one if no directory is
        loaded). After the dialog closes — only if any file was actually
        rewritten — runs the existing refresh path so the manual + bulk
        views pick up renamed files."""
        from pathlib import Path
        from PyQt6.QtWidgets import QFileDialog, QMessageBox
        from src.views.dialogs.image_format_fix_dialog import ImageFormatFixDialog

        root = self.directory_model.root_directory
        if root is None:
            picked = QFileDialog.getExistingDirectory(
                self.main_window, "Choose a directory to scan",
                str(Path.home()),
            )
            if not picked:
                return
            root = Path(picked)

        dialog = ImageFormatFixDialog(Path(root), parent=self.main_window)
        dialog.exec()
        if dialog.was_dirty() and self.directory_model.root_directory is not None:
            # Reload the current directory so renamed files appear with
            # their new extensions and reconciliation picks up new
            # image_record rows.
            self.refresh()

    def open_unmatched_dashboard(self):
        """File menu → Unmatched tags… Opens (or focuses) the modeless
        dashboard. A single instance is reused per AppController so
        clicking the menu repeatedly doesn't spawn duplicates."""
        from src.views.dialogs.unmatched_dashboard import (
            UnmatchedDashboardDialog,
        )
        from src.controllers.unmatched_dashboard_controller import (
            UnmatchedDashboardController,
        )

        if self._unmatched_dashboard is not None and self._unmatched_dashboard.isVisible():
            self._unmatched_dashboard.raise_()
            self._unmatched_dashboard.activateWindow()
            # Refresh on every menu click in case the dataset state moved.
            if self._unmatched_dashboard_ctrl is not None:
                self._unmatched_dashboard_ctrl.refresh()
            return

        dlg = UnmatchedDashboardDialog(parent=self.main_window)
        ctrl = UnmatchedDashboardController(
            dlg, self.manual_controller,
            open_session=self.manual_controller._open_db_session,
        )
        self._unmatched_dashboard = dlg
        self._unmatched_dashboard_ctrl = ctrl

        def _on_close():
            self._unmatched_dashboard = None
            self._unmatched_dashboard_ctrl = None
        dlg.finished.connect(lambda _r: _on_close())
        dlg.show()

    def on_reset_all_reviews(self):
        """File menu → Reset all reviews. Asks confirmation, then delegates
        to ManualCaptionerController which clears reviewed_at for every
        loaded image and refreshes badges."""
        from PyQt6.QtWidgets import QMessageBox
        n = len([
            it for it in self.collection_model.get_all_items_flat()
            if it.record_id is not None
        ])
        if n == 0:
            return
        reply = QMessageBox.question(
            self.main_window, "Reset all reviews",
            f"Clear the 'reviewed' badge from {n} image(s)?\n\n"
            "This does not change tags or captions — only the review state.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self.manual_controller.on_reset_all_reviews()

    def _on_mapping_added(self, raw_tag: str, user_tag_name: str):
        """Forward to the manual controller's helper which walks every
        loaded CaptionItem and promotes any matching unmatched row."""
        if hasattr(self.manual_controller, "promote_raw_across_dataset"):
            self.manual_controller.promote_raw_across_dataset(
                raw_tag, user_tag_name,
            )

    def _maybe_prompt_user_tag_onboarding(self):
        """§3.7 first-run prompt. Skipped if the user has dismissed it or if
        `user_tag` is non-empty."""
        if self.settings.user_tag_onboarding_dismissed:
            return
        try:
            from src.db.engine import get_session_factory
            from src.repositories import user_tag_repo
            session = get_session_factory()()
        except Exception:
            return
        try:
            if user_tag_repo.count(session) > 0:
                return
        finally:
            session.close()

        # Show the dialog after the main window is visible. Defer with QTimer.
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(300, self._show_user_tag_onboarding_dialog)

    def _show_user_tag_onboarding_dialog(self):
        from PyQt6.QtWidgets import QMessageBox, QFileDialog
        msg = QMessageBox(self.main_window)
        msg.setWindowTitle("Welcome to Caption Studio")
        msg.setText(
            "You haven't pointed Caption Studio at your tag taxonomy yet.\n\n"
            "Want to scan a gold-copy directory to seed your user-tag "
            "repository? You can always do this later in "
            "Settings → Tag Harmonization."
        )
        msg.setIcon(QMessageBox.Icon.Question)
        choose_btn = msg.addButton(
            "Choose directory…", QMessageBox.ButtonRole.AcceptRole
        )
        skip_btn = msg.addButton(
            "Skip for now", QMessageBox.ButtonRole.RejectRole
        )
        never_btn = msg.addButton(
            "Don't ask again", QMessageBox.ButtonRole.DestructiveRole
        )
        msg.exec()

        clicked = msg.clickedButton()
        if clicked is choose_btn:
            path = QFileDialog.getExistingDirectory(
                self.main_window, "Choose a directory to scan for user tags",
            )
            if path:
                from src.utils.user_tag_scan_worker import UserTagScanWorker
                self._onboarding_scan_worker = UserTagScanWorker(path)
                self._onboarding_scan_worker.start()
        elif clicked is never_btn:
            self.settings.user_tag_onboarding_dismissed = True
            self.settings.save()
        # "Skip for now" → no-op; the prompt will return on next launch.

    # ------------------------------------------------------------------
    # Merge
    # ------------------------------------------------------------------

    def open_merge_dialog(self):
        from src.views.merge_dialog import MergeDialog
        from src.utils.merge_worker import MergeWorker

        root = self.directory_model.root_directory
        if not root:
            return
        subdirs = self.directory_model.subdirectories
        if not subdirs:
            return

        subdir_paths = {
            name: self.directory_model.get_subdirectory_path(name)
            for name in subdirs
        }

        dialog = MergeDialog(subdirs, subdir_paths, self.settings,
                             parent=self.main_window)

        def on_merge_requested():
            selected = dialog.get_selected_subdirectories()
            source_dirs = [subdir_paths[name] for name in selected]
            output_dir = Path(dialog.get_output_directory())

            worker = MergeWorker(
                source_dirs, output_dir,
                dialog.get_conflict_mode(),
                dialog.is_delete_source(),
            )
            worker.progress.connect(dialog._on_merge_progress)
            worker.merge_complete.connect(dialog._on_merge_complete)
            worker.error.connect(dialog._on_merge_error)
            dialog._worker = worker
            worker.start()

        dialog.merge_requested.connect(on_merge_requested)

        if dialog.exec():
            self.refresh()

    # ------------------------------------------------------------------
    # HuggingFace Upload
    # ------------------------------------------------------------------

    def open_hf_upload_dialog(self):
        from src.views.hf_upload_dialog import HfUploadDialog
        from src.utils.hf_upload_worker import HfUploadWorker

        root = self.directory_model.root_directory
        if not root:
            return

        token = self.settings.hf_api_key
        if not token:
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.warning(
                self.main_window, "Upload",
                "HuggingFace API key not set. Configure it in Settings.",
            )
            return

        dialog = HfUploadDialog(str(root), self.settings,
                                parent=self.main_window)

        def on_upload_requested():
            worker = HfUploadWorker(
                repo_id=dialog.get_repo_id(),
                folder_path=root,
                token=token,
                private=dialog.is_private(),
                num_workers=dialog.get_num_workers(),
            )
            worker.log_message.connect(dialog._on_log_message)
            worker.upload_complete.connect(dialog._on_upload_complete)
            worker.error.connect(dialog._on_upload_error)
            dialog._worker = worker
            worker.start()

        dialog.upload_requested.connect(on_upload_requested)
        dialog.exec()

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    def open_settings(self):
        changed = self.settings_controller.open_dialog(self.main_window)
        if changed:
            self.manual_controller.refresh_settings()
            self.bulk_controller.refresh_settings()
