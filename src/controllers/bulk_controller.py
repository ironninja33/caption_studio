from src.models.settings import AppSettings
from src.models.directory_model import DirectoryModel
from src.views.bulk.bulk_view import BulkCaptionerView
from src.services.gemini_batch_service import GeminiBatchService
from src.utils.workers import BatchWorker
from src.utils.config import DEFAULT_JOBS_DIR


class BulkCaptionerController:
    def __init__(
        self,
        view: BulkCaptionerView,
        directory: DirectoryModel,
        settings: AppSettings,
    ):
        self.view = view
        self.directory = directory
        self.settings = settings
        self._worker = None

        self._connect_signals()
        self.refresh_settings()
        self._restore_last_selections()

    def _connect_signals(self):
        self.view.run_signal.connect(self.on_run)
        self.view.stop_signal.connect(self.on_stop)
        self.view.output_selected.connect(self._on_output_selected)

    def _restore_last_selections(self):
        last_model = self.settings.last_bulk_model
        if last_model:
            idx = self.view.model_combo.findText(last_model)
            if idx >= 0:
                self.view.model_combo.setCurrentIndex(idx)

        last_output = self.settings.last_output_directory
        if last_output:
            self.view.output_label.setText(last_output)

    def _on_output_selected(self, path: str):
        self.settings.last_output_directory = path
        self.settings.save()

    # ------------------------------------------------------------------
    # Public API (called by AppController)
    # ------------------------------------------------------------------

    def refresh_settings(self):
        """Re-populate the view dropdowns after a settings change."""
        self.view.set_models(self.settings.gemini_models)
        self.view.set_prompts(self.settings.list_gemini_prompts())

    def on_directory_loaded(self):
        """Update the subdirectory list after a new root is opened."""
        self.view.set_subdirectories(self.directory.subdirectories)

    # ------------------------------------------------------------------
    # Run / stop
    # ------------------------------------------------------------------

    def on_run(self):
        api_key = self.settings.gemini_api_key
        if not api_key:
            self.view.append_log("Error: Gemini API key not configured.")
            return

        model = self.view.get_selected_model()
        self.settings.last_bulk_model = model
        self.settings.save()
        resume_file = self.view.get_resume_file()

        if resume_file:
            # When resuming, input dirs come from the saved job state.
            input_dirs = []
        else:
            selected_subdirs = self.view.get_selected_subdirectories()
            if not selected_subdirs:
                self.view.append_log("Error: No subdirectories selected.")
                return
            input_dirs = [
                str(self.directory.get_subdirectory_path(name))
                for name in selected_subdirs
            ]

        selected_prompts = self.view.get_selected_prompts_in_order()
        if not selected_prompts:
            self.view.append_log("Error: No prompts selected.")
            return

        output_dir = self.view.get_output_directory()
        if not output_dir:
            self.view.append_log("Error: No output directory set.")
            return

        batch_service = GeminiBatchService(api_key, model)
        workflow = batch_service.create_workflow()

        self.view.set_running(True)

        self._worker = BatchWorker(
            workflow,
            input_dirs,
            output_dir,
            selected_prompts,
            resume_file,
            DEFAULT_JOBS_DIR,
            True,  # merge_captions
            self.view.is_delete_on_completion(),
            self.view.is_fallback_only(),
        )
        self._worker.log_signal.connect(self.view.append_log)
        self._worker.progress_signal.connect(self.view.set_progress)
        self._worker.status_signal.connect(self.view.set_job_status)
        self._worker.finished_signal.connect(self._on_finished)
        self._worker.start()

    def on_stop(self):
        self.view.append_log("Stop requested. Waiting for current operation...")
        # The batch workflow does not expose a clean cancel mechanism mid-run;
        # the UI will re-enable once the current step finishes.

    def _on_finished(self):
        self._worker = None
        self.view.set_running(False)
        self.view.append_log("Job finished.")
