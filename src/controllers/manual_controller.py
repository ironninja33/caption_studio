import os
import re

from PyQt6.QtWidgets import QMessageBox, QProgressDialog
from PyQt6.QtCore import Qt

from src.models.settings import AppSettings
from src.models.image_collection import ImageCollectionModel
from src.models.tag_vocabulary import TagVocabulary
from src.models.directory_model import DirectoryModel
from src.views.manual.manual_view import ManualCaptionerView
from src.services.gemini_service import GeminiService
from src.services.hf_captioner_service import HuggingFaceCaptionerService
from src.utils.workers import (
    GeminiCaptionWorker,
    HuggingFaceCaptionWorker,
)
from src.utils.loading_worker import DirectoryLoadWorker, SearchWorker


class ManualCaptionerController:
    def __init__(
        self,
        view: ManualCaptionerView,
        collection: ImageCollectionModel,
        tag_vocab: TagVocabulary,
        directory: DirectoryModel,
        settings: AppSettings,
        main_window=None,
    ):
        self.view = view
        self.collection = collection
        self.tag_vocab = tag_vocab
        self.directory = directory
        self.settings = settings
        self.main_window = main_window

        self._selected_indices: list[int] = []
        self._primary_index: int = -1
        self._active_worker = None
        self._dir_load_worker = None
        self._pending_restore = None

        # Services (Gemini is lazily initialized when API key is available)
        self._gemini_service: GeminiService | None = None
        self._hf_service = HuggingFaceCaptionerService()

        self._connect_signals()
        self._refresh_model_dropdowns()

    # ------------------------------------------------------------------
    # Signal wiring
    # ------------------------------------------------------------------

    def _connect_signals(self):
        # Subdirectory pane
        self.view.subdirectory_pane.subdirectory_selected.connect(
            self.on_subdirectory_selected
        )

        # Thumbnail selection and deletion
        self.view.thumbnail_pane.selection_changed.connect(self.on_selection_changed)
        self.view.thumbnail_pane.delete_requested.connect(self.on_delete_images)

        # Search
        self.view.search_signal.connect(self.on_search)
        self.view.reset_search_signal.connect(self.on_search_reset)

        # Tags
        self.view.caption_pane.tag_added.connect(self.on_tag_added)
        self.view.caption_pane.tag_removed.connect(self.on_tag_removed)
        self.view.caption_pane.tag_renamed.connect(self.on_tag_renamed)
        self.view.caption_pane.tag_rename_all.connect(self.on_tag_rename_all)
        self.view.caption_pane.tag_reordered.connect(self.on_tag_reordered)

        # Caption
        self.view.caption_pane.caption_changed.connect(self.on_caption_changed)

        # Model pane -- Gemini
        self.view.model_pane.gemini_run_signal.connect(self.on_gemini_run)
        self.view.model_pane.gemini_stop_signal.connect(self.on_gemini_stop)

        # Model pane -- HuggingFace
        self.view.model_pane.hf_run_signal.connect(self.on_hf_run)
        self.view.model_pane.hf_stop_signal.connect(self.on_hf_stop)

        # HuggingFace service status signals
        self._hf_service.model_loaded.connect(
            lambda name: self.view.model_pane.set_hf_model_status(
                f"Loaded: {name}", True
            )
        )
        self._hf_service.model_unloaded.connect(
            lambda: self.view.model_pane.set_hf_model_status("Not loaded", False)
        )
        self._hf_service.load_error.connect(
            lambda err: self.view.model_pane.set_hf_model_status(
                f"Error: {err}", False
            )
        )

    # ------------------------------------------------------------------
    # Service helpers
    # ------------------------------------------------------------------

    def _get_gemini_service(self) -> GeminiService:
        key = self.settings.gemini_api_key
        if not key:
            raise RuntimeError("Gemini API key not configured. Check Settings.")
        # Always recreate so a changed key is picked up immediately.
        self._gemini_service = GeminiService(key)
        return self._gemini_service

    def _refresh_model_dropdowns(self):
        self.view.model_pane.set_gemini_models(self.settings.gemini_models)
        self.view.model_pane.set_hf_models(self.settings.hf_caption_models)
        gemini_prompts = [p["name"] for p in self.settings.list_gemini_prompts()]
        hf_prompts = [p["name"] for p in self.settings.list_huggingface_prompts()]
        self.view.model_pane.set_gemini_prompts(gemini_prompts)
        self.view.model_pane.set_hf_prompts(hf_prompts)

    # ------------------------------------------------------------------
    # Public API (called by AppController)
    # ------------------------------------------------------------------

    def refresh_settings(self):
        """Called by AppController when settings change."""
        self._refresh_model_dropdowns()
        self.view.caption_pane.set_completer_model(
            self.tag_vocab.get_completer_model()
        )

    def is_busy(self) -> bool:
        if self._active_worker is not None:
            return True
        if self._dir_load_worker is not None and self._dir_load_worker.isRunning():
            return True
        return False

    def refresh(self):
        """Reload directory while preserving active subdirectory and query."""
        self._pending_restore = (
            self.collection.active_subdirectory,
            self.collection.active_query,
        )
        self.on_directory_loaded()

    def on_directory_loaded(self):
        """Called by AppController after a directory is loaded."""
        if self.directory.mode == "single":
            items = self.collection.select_single_directory(
                self.directory.root_directory
            )
            self.view.subdirectory_pane.set_subdirectories([])
            self._finish_directory_load(items)
        else:
            subdirs = self.directory.subdirectories
            self.view.subdirectory_pane.set_subdirectories(subdirs)
            if not subdirs:
                self._finish_directory_load([])
                return

            paths = [
                (name, self.directory.get_subdirectory_path(name))
                for name in subdirs
            ]

            # Show progress dialog
            self._load_progress = QProgressDialog(
                "Loading captions...", None, 0, len(subdirs), self.view
            )
            self._load_progress.setWindowTitle("Loading")
            self._load_progress.setWindowModality(Qt.WindowModality.WindowModal)
            self._load_progress.setMinimumDuration(0)
            self._load_progress.setValue(0)

            self._dir_load_worker = DirectoryLoadWorker(paths)
            self._dir_load_worker.progress.connect(
                lambda cur, total: self._load_progress.setValue(cur)
            )
            self._dir_load_worker.load_complete.connect(self._on_directory_load_finished)
            self._dir_load_worker.finished.connect(self._on_dir_load_thread_finished)
            self._dir_load_worker.start()

    def _on_dir_load_thread_finished(self):
        self._dir_load_worker = None

    def _on_directory_load_finished(self, data: dict):
        self._load_progress.close()
        self.collection.set_all_items(data)
        subdirs = self.directory.subdirectories

        restore = self._pending_restore
        self._pending_restore = None

        if restore:
            saved_subdir, saved_query = restore
            if saved_subdir and saved_subdir in subdirs:
                items = self.collection.select_subdirectory(saved_subdir)
            elif subdirs:
                items = self.collection.select_subdirectory(subdirs[0])
            else:
                items = []
            self._finish_directory_load(items)
            if saved_query:
                self.on_search(saved_query, restrict=saved_subdir is not None)
        else:
            if subdirs:
                items = self.collection.select_subdirectory(subdirs[0])
            else:
                items = []
            self._finish_directory_load(items)

    def _finish_directory_load(self, items):
        self.tag_vocab.rebuild(self.collection.get_all_items_flat())
        self.view.caption_pane.set_completer_model(
            self.tag_vocab.get_completer_model()
        )
        self.view.thumbnail_pane.set_items(items)
        self._selected_indices = []
        self._primary_index = -1
        self.view.caption_pane.clear()
        self.view.caption_pane.set_caption_enabled(True)
        if items:
            index = self.view.thumbnail_pane.list_view.model().index(0, 0)
            self.view.thumbnail_pane.list_view.selectionModel().select(
                index, self.view.thumbnail_pane.list_view.selectionModel().SelectionFlag.ClearAndSelect
            )
        self._update_stats()

    # ------------------------------------------------------------------
    # Subdirectory / selection
    # ------------------------------------------------------------------

    def on_subdirectory_selected(self, name: str):
        items = self.collection.select_subdirectory(name)
        self.view.search_bar.clear()
        self.view.thumbnail_pane.set_search_mode(False)
        self.view.thumbnail_pane.set_items(items)
        self._selected_indices = []
        self._primary_index = -1
        self.view.caption_pane.clear()
        if items:
            index = self.view.thumbnail_pane.list_view.model().index(0, 0)
            self.view.thumbnail_pane.list_view.selectionModel().select(
                index, self.view.thumbnail_pane.list_view.selectionModel().SelectionFlag.ClearAndSelect
            )
        self._update_stats()

    def _is_multi_select(self) -> bool:
        return len(self._selected_indices) > 1

    def _get_selected_items(self):
        displayed = self.collection.get_displayed_items()
        return [displayed[i] for i in self._selected_indices if 0 <= i < len(displayed)]

    def _get_common_tags(self, items: list) -> list[str]:
        if not items:
            return []
        tag_sets = [{t.lower() for t in item.tags} for item in items]
        common_lower = tag_sets[0]
        for s in tag_sets[1:]:
            common_lower &= s
        return [t for t in items[0].tags if t.lower() in common_lower]

    def _refresh_common_tags(self):
        items = self._get_selected_items()
        common = self._get_common_tags(items)
        self.view.caption_pane.set_tags(common)

    def on_selection_changed(self, indices: list[int]):
        self.view.caption_pane.tag_entry.clear()
        self._selected_indices = indices
        if indices:
            self._primary_index = indices[0]
            item = self.collection.get_item(self._primary_index)
            if item:
                self.view.display_image(item.image_path)
            if self._is_multi_select():
                items = self._get_selected_items()
                common = self._get_common_tags(items)
                self.view.caption_pane.set_tags(common)
                self.view.caption_pane.set_caption("")
                self.view.caption_pane.set_caption_enabled(False)
            elif item:
                self.view.caption_pane.set_tags(item.tags)
                self.view.caption_pane.set_caption(item.caption)
                self.view.caption_pane.set_caption_enabled(True)
        else:
            self._primary_index = -1
            self.view.display_image(None)
            self.view.caption_pane.clear()
            self.view.caption_pane.set_caption_enabled(True)
        self._update_stats()

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def on_search(self, pattern: str, restrict: bool):
        if not pattern:
            self.on_search_reset()
            return
        # Validate regex before launching worker
        try:
            re.compile(pattern)
        except re.error:
            return

        active_sub = self.collection.active_subdirectory
        sub_items = (
            self.collection._all_items.get(active_sub, [])
            if restrict and active_sub else None
        )

        self._search_progress = QProgressDialog(
            "Searching...", None, 0, 0, self.view
        )
        self._search_progress.setWindowTitle("Search")
        self._search_progress.setWindowModality(Qt.WindowModality.WindowModal)
        self._search_progress.setMinimumDuration(200)

        self._search_worker = SearchWorker(
            self.collection.get_all_items_flat(),
            pattern, restrict, active_sub, sub_items,
        )
        self._search_worker.search_complete.connect(self._on_search_finished)
        self._search_worker.start()

    def _on_search_finished(self, results: list, pattern: str, restrict):
        self._search_progress.close()
        self.collection._displayed_items = results
        self.collection._active_query = pattern
        if not restrict:
            self.collection._active_subdirectory = None
        self.collection.items_changed.emit()

        self.view.thumbnail_pane.set_search_mode(not restrict)
        self.view.thumbnail_pane.set_items(results)
        self._selected_indices = []
        self._primary_index = -1
        self.view.caption_pane.clear()
        self._update_stats()

    def on_search_reset(self):
        self.collection.clear_search()
        items = self.collection.get_displayed_items()
        self.view.thumbnail_pane.set_search_mode(False)
        self.view.thumbnail_pane.set_items(items)
        self._update_stats()

    # ------------------------------------------------------------------
    # Delete images
    # ------------------------------------------------------------------

    def on_delete_images(self, indices: list[int]):
        displayed = self.collection.get_displayed_items()
        items = [displayed[i] for i in indices if 0 <= i < len(displayed)]
        if not items:
            return

        count = len(items)
        msg = f"Delete {count} image{'s' if count > 1 else ''} and associated caption file{'s' if count > 1 else ''}?\n\nThis cannot be undone."
        reply = QMessageBox.question(
            self.view, "Confirm Delete", msg,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        for item in items:
            try:
                os.remove(item.image_path)
            except OSError:
                pass
            try:
                if item.caption_path.exists():
                    os.remove(item.caption_path)
            except OSError:
                pass
            for tag in item.tags:
                self.tag_vocab.remove_tag(tag)

        self.collection.remove_items(items)
        self.view.thumbnail_pane.set_items(self.collection.get_displayed_items())
        self._selected_indices = []
        self._primary_index = -1
        self.view.display_image(None)
        self.view.caption_pane.clear()
        self._update_stats()

    # ------------------------------------------------------------------
    # Tag editing
    # ------------------------------------------------------------------

    def on_tag_added(self, tag: str):
        if self._primary_index < 0:
            return
        if self._is_multi_select():
            added_any = False
            displayed = self.collection.get_displayed_items()
            for idx in self._selected_indices:
                item = self.collection.get_item(idx)
                if item and item.add_tag(tag):
                    added_any = True
                    self.view.thumbnail_pane.update_preview(idx, item.thumbnail_preview)
            if added_any:
                self.tag_vocab.add_tag(tag)
            self._refresh_common_tags()
        else:
            item = self.collection.get_item(self._primary_index)
            if item is None:
                return
            if not item.add_tag(tag):
                return
            self.tag_vocab.add_tag(tag)
            self.view.caption_pane.set_tags(item.tags)
            self.view.thumbnail_pane.update_preview(
                self._primary_index, item.thumbnail_preview
            )

    def on_tag_removed(self, index: int):
        if self._primary_index < 0:
            return
        if self._is_multi_select():
            common = self._get_common_tags(self._get_selected_items())
            if index < 0 or index >= len(common):
                return
            tag_to_remove = common[index].lower()
            for idx in self._selected_indices:
                item = self.collection.get_item(idx)
                if item is None:
                    continue
                for i, t in enumerate(item.tags):
                    if t.lower() == tag_to_remove:
                        item.remove_tag(i)
                        self.tag_vocab.remove_tag(t)
                        self.view.thumbnail_pane.update_preview(idx, item.thumbnail_preview)
                        break
            self._refresh_common_tags()
        else:
            item = self.collection.get_item(self._primary_index)
            if item is None:
                return
            removed = item.remove_tag(index)
            self.tag_vocab.remove_tag(removed)
            self.view.caption_pane.set_tags(item.tags)
            self.view.thumbnail_pane.update_preview(
                self._primary_index, item.thumbnail_preview
            )

    def on_tag_renamed(self, index: int, new_name: str):
        if self._primary_index < 0:
            return
        if self._is_multi_select():
            common = self._get_common_tags(self._get_selected_items())
            if index < 0 or index >= len(common):
                return
            old_tag_lower = common[index].lower()
            for idx in self._selected_indices:
                item = self.collection.get_item(idx)
                if item is None:
                    continue
                for i, t in enumerate(item.tags):
                    if t.lower() == old_tag_lower:
                        item.rename_tag(i, new_name)
                        self.view.thumbnail_pane.update_preview(idx, item.thumbnail_preview)
                        break
            self.tag_vocab.rename_tag(common[index], new_name)
            self._refresh_common_tags()
        else:
            item = self.collection.get_item(self._primary_index)
            if item is None:
                return
            old = item.rename_tag(index, new_name)
            self.tag_vocab.remove_tag(old)
            self.tag_vocab.add_tag(new_name)
            self.view.caption_pane.set_tags(item.tags)
            self.view.thumbnail_pane.update_preview(
                self._primary_index, item.thumbnail_preview
            )

    def on_tag_rename_all(self, old_name: str, new_name: str):
        """Rename a tag across every item in the collection."""
        old_lower = old_name.strip().lower()
        for item in self.collection.get_all_items_flat():
            tags = item.tags
            changed = False
            for i, tag in enumerate(tags):
                if tag.strip().lower() == old_lower:
                    tags[i] = new_name
                    changed = True
            if changed:
                item.tags = tags
        self.tag_vocab.rename_tag(old_name, new_name)
        # Refresh the caption pane if something is selected.
        if self._primary_index >= 0:
            item = self.collection.get_item(self._primary_index)
            if item:
                self.view.caption_pane.set_tags(item.tags)

    def on_tag_reordered(self, from_idx: int, to_idx: int):
        if self._primary_index < 0:
            return
        if self._is_multi_select():
            old_common = self._get_common_tags(self._get_selected_items())
            if from_idx < 0 or from_idx >= len(old_common):
                return
            # Compute new common order after the drag
            new_common = list(old_common)
            tag = new_common.pop(from_idx)
            new_common.insert(to_idx, tag)
            new_common_lower = [t.lower() for t in new_common]

            for idx in self._selected_indices:
                item = self.collection.get_item(idx)
                if item is None:
                    continue
                tags = item.tags
                # Find slots that hold common tags
                common_set = {t.lower() for t in old_common}
                common_slots = [i for i, t in enumerate(tags) if t.lower() in common_set]
                # Place new common order into those slots
                for slot, new_tag in zip(common_slots, new_common):
                    tags[slot] = new_tag
                item.tags = tags
                self.view.thumbnail_pane.update_preview(idx, item.thumbnail_preview)
            self._refresh_common_tags()
        else:
            item = self.collection.get_item(self._primary_index)
            if item is None:
                return
            item.reorder_tag(from_idx, to_idx)
            self.view.thumbnail_pane.update_preview(
                self._primary_index, item.thumbnail_preview
            )

    # ------------------------------------------------------------------
    # Caption editing
    # ------------------------------------------------------------------

    def on_caption_changed(self, text: str):
        if self._primary_index < 0 or self._is_multi_select():
            return
        item = self.collection.get_item(self._primary_index)
        if item is None:
            return
        item.caption = text
        self.view.thumbnail_pane.update_preview(
            self._primary_index, item.thumbnail_preview
        )
        self._update_stats()

    # ------------------------------------------------------------------
    # Gemini captioning
    # ------------------------------------------------------------------

    def on_gemini_run(self, model_name: str, prompt_name: str):
        items = self._get_selected_items()
        if not items:
            return
        try:
            service = self._get_gemini_service()
        except RuntimeError:
            return

        prompt_text = self._resolve_prompt("gemini", prompt_name)
        if not prompt_text:
            return

        self.view.model_pane.set_loading("gemini", True)
        self._active_worker = GeminiCaptionWorker(
            service, items, model_name, prompt_text, parent=self.view
        )
        self._active_worker.image_completed.connect(self._on_caption_result)
        self._active_worker.progress.connect(
            lambda current, total: self.view.model_pane.set_loading(
                "gemini", True, current, total
            )
        )
        self._active_worker.error.connect(
            lambda idx, msg: self._on_caption_error("gemini", idx, msg)
        )
        self._active_worker.finished.connect(
            lambda: self._on_captioning_done("gemini")
        )
        self._active_worker.start()

    def on_gemini_stop(self):
        if self._active_worker is not None:
            self._active_worker.stop()

    # ------------------------------------------------------------------
    # HuggingFace captioning
    # ------------------------------------------------------------------

    def on_hf_run(self, model_name: str, prompt_name: str):
        items = self._get_selected_items()
        if not items:
            return

        prompt_text = self._resolve_prompt("huggingface", prompt_name)
        if not prompt_text:
            return

        needs_load = (
            not self._hf_service.is_loaded()
            or self._hf_service.get_loaded_model_name() != model_name
        )
        if needs_load:
            self.view.model_pane.set_hf_model_status("Loading...", False)

        self.view.model_pane.set_loading("hf", True)
        self._active_worker = HuggingFaceCaptionWorker(
            self._hf_service,
            items,
            prompt_text,
            model_name=model_name if needs_load else None,
            parent=self.view,
        )
        self._active_worker.image_completed.connect(self._on_caption_result)
        self._active_worker.progress.connect(
            lambda current, total: self.view.model_pane.set_loading(
                "hf", True, current, total
            )
        )
        self._active_worker.error.connect(
            lambda idx, msg: self._on_caption_error("hf", idx, msg)
        )
        self._active_worker.model_load_failed.connect(self._on_hf_load_failed)
        self._active_worker.finished.connect(
            lambda: self._on_captioning_done("hf")
        )
        self._active_worker.start()

    def _on_hf_load_failed(self, error_msg: str):
        self.view.model_pane.set_hf_model_status(f"Error: {error_msg}", False)

    def _on_caption_error(self, provider: str, index_in_selection: int, error_msg: str):
        items = self._get_selected_items()
        if 0 <= index_in_selection < len(items):
            name = items[index_in_selection].image_path.name
        else:
            name = f"image {index_in_selection}"
        self.view.model_pane.set_caption_error(provider, f"Error on {name}: {error_msg}")

    def on_hf_stop(self):
        if self._active_worker is not None:
            self._active_worker.stop()

    # ------------------------------------------------------------------
    # Shared captioning helpers
    # ------------------------------------------------------------------

    def _resolve_prompt(self, provider: str, prompt_name: str) -> str:
        """Look up prompt content by provider and name. Returns empty string on miss."""
        if provider == "gemini":
            prompts = self.settings.list_gemini_prompts()
        else:
            prompts = self.settings.list_huggingface_prompts()
        lookup = {p["name"]: p["content"] for p in prompts}
        return lookup.get(prompt_name, "")

    def _get_selected_items(self):
        """Return CaptionItems corresponding to the current thumbnail selection."""
        displayed = self.collection.get_displayed_items()
        items = []
        for idx in self._selected_indices:
            if 0 <= idx < len(displayed):
                items.append(displayed[idx])
        return items

    def _on_caption_result(self, index_in_selection: int, caption: str):
        """Handle a single completed caption from a worker."""
        items = self._get_selected_items()
        if not (0 <= index_in_selection < len(items)):
            return
        item = items[index_in_selection]
        item.replace_caption(caption)

        # Update the thumbnail preview for this item in the displayed list.
        displayed = self.collection.get_displayed_items()
        try:
            disp_idx = displayed.index(item)
            self.view.thumbnail_pane.update_preview(disp_idx, item.thumbnail_preview)
        except ValueError:
            pass

        # If this is the currently-viewed primary item, refresh the caption pane.
        if self._primary_index >= 0:
            primary_item = self.collection.get_item(self._primary_index)
            if primary_item is item:
                self.view.caption_pane.set_tags(item.tags)
                self.view.caption_pane.set_caption(item.caption)

    def _on_captioning_done(self, provider: str):
        self.view.model_pane.set_loading(provider, False)
        self._active_worker = None
        self._update_stats()

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def _update_stats(self):
        total = self.collection.get_total_image_count()
        displayed = len(self.collection.get_displayed_items())
        selected = len(self._selected_indices)
        char_count = 0
        if self._primary_index >= 0:
            item = self.collection.get_item(self._primary_index)
            if item:
                char_count = len(item.caption)
        if self.main_window:
            self.main_window.update_status_bar(total, displayed, selected, char_count)
