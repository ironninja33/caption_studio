from PyQt6.QtCore import QObject, pyqtSignal

from src.models.settings import AppSettings
from src.models.directory_model import DirectoryModel
from src.views.bulk.bulk_view import BulkCaptionerView
from src.services.gemini_batch_service import GeminiBatchService
from src.utils.workers import BatchWorker
from src.utils.config import DEFAULT_JOBS_DIR


class BulkCaptionerController(QObject):
    # Fired after _reconcile_output_directory finishes. The AppController
    # routes this to ManualCaptionerController._refresh_review_badges so
    # newly-autocaptioned images show as needing review.
    caption_reconcile_done = pyqtSignal()

    def __init__(
        self,
        view: BulkCaptionerView,
        directory: DirectoryModel,
        settings: AppSettings,
        settings_controller=None,
    ):
        super().__init__()
        self.view = view
        self.directory = directory
        self.settings = settings
        self.settings_controller = settings_controller
        self._worker = None
        self._output_explicit = False

        self._connect_signals()
        if self.settings_controller is not None:
            self.settings_controller.gemini_models_changed.connect(
                lambda _models: self.refresh_settings()
            )
            self.settings_controller.captioned_color_changed.connect(
                self._on_captioned_color_changed
            )
        # Push initial color into the view.
        self.view.set_captioned_highlight_color(
            self.settings.captioned_highlight_color
        )
        self.refresh_settings()
        self._restore_last_selections()

    def _on_captioned_color_changed(self, hex_color: str):
        self.view.set_captioned_highlight_color(hex_color)

    def _connect_signals(self):
        self.view.run_signal.connect(self.on_run)
        self.view.stop_signal.connect(self.on_stop)
        self.view.output_selected.connect(self._on_output_selected)
        self.view.uncaptioned_filter_toggled.connect(
            lambda _checked: self._refresh_subdir_counts()
        )

    def _restore_last_selections(self):
        # last_bulk_gemini_model is restored centrally by populate_gemini_dropdown
        # (in settings_controller); nothing to do here unless that helper was
        # bypassed.
        last_output = self.settings.last_output_directory
        if last_output:
            self.view.output_label.setText(last_output)
            self._output_explicit = True

    def _on_output_selected(self, path: str):
        self.settings.last_output_directory = path
        self.settings.save()
        self._output_explicit = True

    # ------------------------------------------------------------------
    # Public API (called by AppController)
    # ------------------------------------------------------------------

    def refresh_settings(self):
        """Re-populate the view dropdowns after a settings change."""
        if self.settings_controller is not None:
            self.settings_controller.populate_gemini_dropdown(
                self.view.model_combo, "bulk"
            )
        else:
            cache = list(self.settings.gemini_models_cache or [])
            extras = list(self.settings.gemini_extra_models or [])
            self.view.set_models(sorted(set(cache) | set(extras)))
        self.view.set_prompts(self.settings.list_gemini_prompts())

    def on_select_uncaptioned(self):
        """Highlight subdirs that contain at least one image whose
        image_processing_state.captioned_at IS NULL."""
        if self.directory.root_directory is None:
            return
        try:
            from src.db.engine import get_session_factory
            from src.repositories import image_state_repo, image_record_repo
            from src.utils.image_hash import image_hash
        except Exception:
            return
        from src.utils.config import IMAGE_EXTENSIONS

        session = get_session_factory()()
        uncaptioned_subdirs = []
        try:
            for sub in self.directory.subdirectories:
                p = self.directory.get_subdirectory_path(sub)
                any_uncaptioned = False
                for f in p.iterdir():
                    if not f.is_file() or f.suffix.lower() not in IMAGE_EXTENSIONS:
                        continue
                    try:
                        h = image_hash(f)
                    except Exception:
                        continue
                    rec = image_record_repo.get_by_hash(session, h)
                    if rec is None or not image_state_repo.is_captioned(session, rec.id):
                        any_uncaptioned = True
                        break
                if any_uncaptioned:
                    uncaptioned_subdirs.append(sub)
        finally:
            session.close()

        # Multi-select the subdirs in the bulk view.
        self.view.dir_list.clearSelection()
        for i in range(self.view.dir_list.count()):
            item = self.view.dir_list.item(i)
            if self.view._name_of(item) in uncaptioned_subdirs:
                item.setSelected(True)

    def on_directory_loaded(self):
        """Update the subdirectory list after a new root is opened. Output
        auto-tracks the input root unless the user has explicitly chosen one
        during the current session."""
        self.view.set_subdirectories(self.directory.subdirectories)
        self._refresh_subdir_counts()
        self._output_explicit = False
        if self.directory.root_directory is not None:
            self.view.output_label.setText(str(self.directory.root_directory))
        self._refresh_captioned_highlight()

    def _refresh_subdir_counts(self):
        """Push per-subdir image counts so each row reads `"name  (N)"`,
        mirroring the manual captioner's subdirectory pane. When the
        "Only caption uncaptioned images" checkbox is on, the count
        slot becomes `(uncaptioned / total)`. Also computes per-subdir
        `[MAC]` coverage chips in the same DB walk."""
        if self.directory.root_directory is None:
            self.view.set_subdir_counts({})
            if hasattr(self.view, "set_subdir_chips"):
                self.view.set_subdir_chips({})
            return
        uncaptioned_only = (
            hasattr(self.view, "is_only_uncaptioned")
            and self.view.is_only_uncaptioned()
        )
        from src.db.engine import get_session_factory
        from src.utils.config import IMAGE_EXTENSIONS
        from src.utils.image_hash import image_hash
        from src.repositories import image_record_repo, image_state_repo
        from src.utils import state_chip
        totals:    dict[str, int] = {}
        visibles:  dict[str, int] = {}
        chips:     dict[str, object | None] = {}
        tooltips:  dict[str, str] = {}
        session = get_session_factory()()
        try:
            for sub in self.directory.subdirectories:
                p = self.directory.get_subdirectory_path(sub)
                n = 0
                m_c = a_c = c_c = 0
                uncap = 0
                try:
                    files = list(p.iterdir())
                except OSError:
                    files = []
                for f in files:
                    if (not f.is_file()
                            or f.suffix.lower() not in IMAGE_EXTENSIONS):
                        continue
                    n += 1
                    try:
                        h = image_hash(f)
                    except Exception:
                        # Hash failure → conservatively treated as
                        # uncaptioned (same rule as the upload filter).
                        uncap += 1
                        continue
                    rec = image_record_repo.get_by_hash(session, h)
                    if rec is None:
                        uncap += 1
                        continue
                    row = image_state_repo.get(session, rec.id)
                    if row.user_tagged_at is not None: m_c += 1
                    if row.autotagged_at is not None:  a_c += 1
                    if row.captioned_at  is not None:  c_c += 1
                    else:                              uncap += 1
                totals[sub] = n
                if uncaptioned_only:
                    visibles[sub] = uncap
                if n > 0:
                    chip = state_chip.format_aggregate_chip(
                        m_all=(m_c == n), m_some=(m_c > 0),
                        a_all=(a_c == n), a_some=(a_c > 0),
                        c_all=(c_c == n), c_some=(c_c > 0),
                    )
                    chips[sub] = chip
                    tooltips[sub] = state_chip.chip_tooltip(
                        chip, aggregate=True,
                    )
                else:
                    chips[sub] = None
        finally:
            session.close()
        if uncaptioned_only:
            self.view.set_subdir_counts(totals, visible_counts=visibles)
        else:
            self.view.set_subdir_counts(totals)
        if hasattr(self.view, "set_subdir_chips"):
            self.view.set_subdir_chips(chips, tooltips=tooltips)

    def _uncaptioned_paths_in_subdir(self, session, subdir_path) -> set[str]:
        """Return absolute paths of every image file in `subdir_path`
        the DB reports as NOT captioned. Hash failures conservatively
        count as uncaptioned (re-captioning a file we couldn't hash is
        safer than silently skipping it). Shared by `_refresh_subdir_counts`
        and `GeminiBatchWorkflow._find_uncaptioned_images` so the count
        the user sees matches what gets uploaded."""
        from src.repositories import image_record_repo, image_state_repo
        from src.utils.image_hash import image_hash
        from src.utils.config import IMAGE_EXTENSIONS
        out: set[str] = set()
        try:
            for f in subdir_path.iterdir():
                if not f.is_file() or f.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                try:
                    h = image_hash(f)
                except Exception:
                    out.add(str(f))
                    continue
                rec = image_record_repo.get_by_hash(session, h)
                if rec is None or not image_state_repo.is_captioned(
                    session, rec.id,
                ):
                    out.add(str(f))
        except OSError:
            pass
        return out

    def _refresh_captioned_highlight(self):
        """Compute which loaded subdirs have ALL images captioned (according
        to image_processing_state.captioned_at) and color them in the left
        pane. Iterates only the currently-listed subdirs, so the cost scales
        with the size of the open root, not the full DB."""
        if self.directory.root_directory is None:
            self.view.set_captioned_subdirs(set())
            return
        try:
            from src.db.engine import get_session_factory
            from src.repositories import image_state_repo, image_record_repo
            from src.utils.image_hash import image_hash
        except Exception:
            return
        from src.utils.config import IMAGE_EXTENSIONS

        session = get_session_factory()()
        all_captioned: set[str] = set()
        try:
            for sub in self.directory.subdirectories:
                p = self.directory.get_subdirectory_path(sub)
                # An empty subdir doesn't count as "all captioned" — that
                # would be misleading.
                images_seen = 0
                missed = False
                for f in p.iterdir():
                    if not f.is_file() or f.suffix.lower() not in IMAGE_EXTENSIONS:
                        continue
                    images_seen += 1
                    try:
                        h = image_hash(f)
                    except Exception:
                        missed = True
                        break
                    rec = image_record_repo.get_by_hash(session, h)
                    if rec is None or not image_state_repo.is_captioned(session, rec.id):
                        missed = True
                        break
                if images_seen > 0 and not missed:
                    all_captioned.add(sub)
        finally:
            session.close()
        self.view.set_captioned_subdirs(all_captioned)

    # ------------------------------------------------------------------
    # Run / stop
    # ------------------------------------------------------------------

    def on_run(self):
        api_key = self.settings.gemini_api_key
        if not api_key:
            self.view.append_log("Error: Gemini API key not configured.")
            return

        model = self.view.get_selected_model()
        if model.startswith("★ "):
            model = model[2:]
        # Selection persistence happens via the shared populate_gemini_dropdown
        # currentIndexChanged wiring; no save needed here.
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
            uncaptioned_only=self.view.is_only_uncaptioned(),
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
        # §3.2 step 6: reconcile the output directory so image_caption_current
        # + image_processing_state.autocaptioned_at land in the DB without the
        # bulk workflow itself having to be DB-aware.
        self._reconcile_output_directory()
        # Reconcile may have flipped captioned_at for many rows; recolor.
        self._refresh_captioned_highlight()
        self.caption_reconcile_done.emit()

    def _reconcile_output_directory(self):
        output_dir = self.view.get_output_directory()
        if not output_dir:
            return
        from pathlib import Path
        out_path = Path(output_dir)
        if not out_path.is_dir():
            return
        try:
            from src.db.engine import get_session_factory
            from src.services import image_sync_service
            from src.models.caption_item import CaptionItem
            from src.repositories import image_state_repo
        except Exception:
            return
        from src.utils.config import IMAGE_EXTENSIONS

        session = get_session_factory()()
        try:
            for subdir in sorted(p for p in out_path.iterdir() if p.is_dir()):
                items = []
                for f in sorted(subdir.iterdir()):
                    if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
                        items.append(CaptionItem(f, subdir.name))
                if items:
                    image_sync_service.reconcile_items(session, items)
                    # Bump autocaptioned_at for every image we just
                    # wrote a caption file for — reconcile_items leaves
                    # `origin="user"` (it can't tell), so we set the auto
                    # marker explicitly here so review-state invalidation
                    # works on the manual side.
                    for it in items:
                        if it.record_id is not None and it.caption:
                            image_state_repo.mark_captioned(
                                session, it.record_id, origin="auto",
                            )
                    session.commit()
        except Exception as e:
            session.rollback()
            self.view.append_log(f"DB reconcile failed: {e}")
        finally:
            session.close()
