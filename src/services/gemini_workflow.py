import os
import json
import time
from pathlib import Path
from src.services.gemini_batch_handler import BatchHandler
from src.utils.config import IMAGE_EXTENSIONS
from src.utils import caption_utils

class GeminiBatchWorkflow:
    def __init__(self, api_key, model_name, log_callback=None):
        self.handler = BatchHandler(api_key=api_key, model_name=model_name)
        self.log_callback = log_callback
        self.status_callback = None

    def log(self, message):
        if self.log_callback:
            self.log_callback(message)
        else:
            print(message)

    def _find_fallback_images(self, input_dirs, output_root):
        """Find images whose output caption is missing, empty, or unchanged
        from input. In §3.6 in-place mode (output_root resolves to the same
        directory as the input root) the comparison is meaningless because
        output and input ARE the same file; we use the DB's
        `image_processing_state.autocaptioned_at IS NULL` query instead."""
        # Detect in-place mode.
        in_place = False
        for input_dir in input_dirs:
            try:
                if Path(input_dir).resolve().parent == Path(output_root).resolve():
                    in_place = True
                    break
            except Exception:
                pass

        fallback_paths = set()
        if in_place:
            # DB-backed query: any image whose autocaptioned_at IS NULL.
            try:
                from src.db.engine import get_session_factory
                from src.repositories import image_record_repo, image_state_repo
                from src.utils.image_hash import image_hash
            except Exception:
                # No DB → conservatively re-caption everything.
                for input_dir in input_dirs:
                    input_path = Path(input_dir)
                    for img_file in input_path.iterdir():
                        if img_file.suffix.lower() in IMAGE_EXTENSIONS:
                            fallback_paths.add(str(img_file))
                return fallback_paths

            session = get_session_factory()()
            try:
                for input_dir in input_dirs:
                    input_path = Path(input_dir)
                    for img_file in input_path.iterdir():
                        if img_file.suffix.lower() not in IMAGE_EXTENSIONS:
                            continue
                        try:
                            h = image_hash(img_file)
                        except Exception:
                            fallback_paths.add(str(img_file))
                            continue
                        rec = image_record_repo.get_by_hash(session, h)
                        if rec is None:
                            fallback_paths.add(str(img_file))
                        elif not image_state_repo.is_captioned(session, rec.id):
                            fallback_paths.add(str(img_file))
            finally:
                session.close()
            return fallback_paths

        # Out-of-place: the existing input-vs-output text comparison.
        for input_dir in input_dirs:
            input_path = Path(input_dir)
            concept_name = input_path.name
            output_concept_dir = Path(output_root) / concept_name

            for img_file in input_path.iterdir():
                if img_file.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                output_caption = output_concept_dir / (img_file.stem + '.txt')
                input_caption = input_path / (img_file.stem + '.txt')

                if not output_caption.exists():
                    fallback_paths.add(str(img_file))
                    continue
                output_text = output_caption.read_text(encoding='utf-8').strip()
                if not output_text:
                    fallback_paths.add(str(img_file))
                    continue
                if input_caption.exists():
                    input_text = input_caption.read_text(encoding='utf-8').strip()
                    if output_text == input_text:
                        fallback_paths.add(str(img_file))

        return fallback_paths

    def _find_uncaptioned_images(self, input_dirs) -> set[str]:
        """Return absolute paths of images that the DB reports as
        uncaptioned (no `image_record` row, or `image_processing_state.captioned_at`
        is NULL). Hash failure → include (re-captioning is safer than
        silently dropping). If the DB layer can't be imported, the filter
        becomes a no-op and every image file is returned."""
        try:
            from src.db.engine import get_session_factory
            from src.repositories import image_record_repo, image_state_repo
            from src.utils.image_hash import image_hash
        except Exception:
            out: set[str] = set()
            for input_dir in input_dirs:
                for f in Path(input_dir).iterdir():
                    if f.suffix.lower() in IMAGE_EXTENSIONS:
                        out.add(str(f))
            return out

        session = get_session_factory()()
        out = set()
        try:
            for input_dir in input_dirs:
                for f in Path(input_dir).iterdir():
                    if f.suffix.lower() not in IMAGE_EXTENSIONS:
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
        finally:
            session.close()
        return out

    def run(self, input_dirs, output_root, prompts, resume_file=None, job_dir="./jobs", merge_captions=True, delete_on_completion=False, fallback_only=False, uncaptioned_only=False):
        if not os.path.exists(job_dir):
            os.makedirs(job_dir)

        start_index = 0
        files_to_process = []
        created_files_to_cleanup = []
        
        # --- RESUME LOGIC ---
        if resume_file:
            self.log(f"Resuming job from state file: {resume_file}")
            with open(resume_file, 'r') as f:
                job_state = json.load(f)
            
            prompt_index = job_state.get("prompt_index", 0)
            
            # Hydrate metadata
            if "file_metadata_subset" in job_state:
                self.handler.file_metadata_map.update(job_state["file_metadata_subset"])
                
            self.log(f"Waiting for resumed job (Prompt Index: {prompt_index})...")
            finished_job = self.handler.wait_for_job(job_state["job_name"], status_callback=self.status_callback)
            if finished_job.state.name == 'JOB_STATE_CANCELLED':
                self.log("Job was cancelled. Stopping workflow.")
                return
            if finished_job.state.name == 'JOB_STATE_FAILED':
                self.log("Job failed. Stopping workflow.")
                return
            if finished_job.state.name == 'JOB_STATE_EXPIRED':
                self.log("Job expired. Stopping workflow.")
                return

            failed_files, successful_results = self.handler.process_finished_job(finished_job, job_state)
            
            if successful_results:
                self.log(f"Saving {len(successful_results)} successful captions from resumed job...")
                for result in successful_results:
                    caption_utils.copy_image(result['metadata'], output_root)
                    caption_utils.save_caption(
                        result['metadata'], 
                        result['text'], 
                        output_root, 
                        merge_captions=merge_captions
                    )

            # Reconstruct next files
            files_to_process = []
            for name in failed_files:
                meta = self.handler.file_metadata_map.get(name)
                if meta:
                    file_obj = meta.copy()
                    file_obj['name'] = name
                    files_to_process.append(file_obj)
            
            start_index = prompt_index + 1
            if "json_filename" in job_state:
                created_files_to_cleanup.append(job_state["json_filename"])

        else:
            # --- NEW RUN LOGIC ---
            if not input_dirs:
                self.log("Error: No input directories provided.")
                return

            file_whitelist = None
            filters: list[set[str]] = []
            if fallback_only:
                fallback_paths = self._find_fallback_images(input_dirs, output_root)
                self.log(f"Found {len(fallback_paths)} images with fallback/missing captions")
                filters.append(fallback_paths)
            if uncaptioned_only:
                uncaptioned_paths = self._find_uncaptioned_images(input_dirs)
                self.log(f"Found {len(uncaptioned_paths)} uncaptioned images")
                filters.append(uncaptioned_paths)
            if filters:
                file_whitelist = set.intersection(*filters)
                self.log(
                    f"{len(file_whitelist)} images survive the filter(s); "
                    "uploading those."
                )
                if not file_whitelist:
                    self.log("No images to caption after filtering.")
                    return

            self.log(f"Processing {len(input_dirs)} directories.")
            uploaded_files = self.handler.upload_files_from_directories(input_dirs, output_root, progress_callback=self.progress_callback, file_whitelist=file_whitelist)
            
            if self.progress_callback:
                self.progress_callback(0, 0) # Reset to indeterminate

            self.log("Copying images to output directory...")
            for client_file in uploaded_files:
                meta = self.handler.file_metadata_map.get(client_file.name)
                if meta:
                    caption_utils.copy_image(meta, output_root)

            files_to_process = uploaded_files
            start_index = 0

        # --- WATERFALL LOOP ---
        for i in range(start_index, len(prompts)):
            prompt = prompts[i]
            
            if not files_to_process:
                self.log("No files left to process!")
                break
                
            self.log(f"\n{'='*20}")
            self.log(f"Starting Batch Round {i+1}/{len(prompts)}")
            self.log(f"Files to process: {len(files_to_process)}")
            self.log(f"Using prompt: {prompt['name']}")
            self.log(f"{'='*20}\n")

            job, job_state = self.handler.create_and_submit_batch(files_to_process, prompt["content"], job_dir, prompt_index=i)
            
            if not job:
                self.log("Failed to create batch job.")
                break
            
            if "json_filename" in job_state:
                created_files_to_cleanup.append(job_state["json_filename"])
            if "state_filename" in job_state:
                created_files_to_cleanup.append(job_state["state_filename"])

            finished_job = self.handler.wait_for_job(job.name, status_callback=self.status_callback)
            if finished_job.state.name == 'JOB_STATE_CANCELLED':
                self.log("Job was cancelled. Stopping workflow.")
                return
            if finished_job.state.name == 'JOB_STATE_FAILED':
                self.log("Job failed. Stopping workflow.")
                return
            if finished_job.state.name == 'JOB_STATE_EXPIRED':
                self.log("Job expired. Stopping workflow.")
                return

            failed_file_names, successful_results = self.handler.process_finished_job(finished_job, job_state)
            
            if successful_results:
                self.log(f"Saving {len(successful_results)} successful captions...")
                for result in successful_results:
                    caption_utils.save_caption(
                        result['metadata'], 
                        result['text'], 
                        output_root, 
                        merge_captions=merge_captions
                    )

            if not failed_file_names:
                self.log("\nAll files processed successfully!")
                files_to_process = []
                break
                
            self.log(f"\nRound {i+1} complete. {len(failed_file_names)} files failed.")
            
            # Prepare next
            next_files = []
            for name in failed_file_names:
                meta = self.handler.file_metadata_map.get(name)
                if meta:
                     file_obj = meta.copy()
                     file_obj['name'] = name
                     next_files.append(file_obj)
            files_to_process = next_files
            
        if files_to_process:
            self.log(f"\nWARNING: {len(files_to_process)} files failed all prompts.")
            self.log("Attempting to fallback to original captions...")
            
            still_failed = []
            for f in files_to_process:
                name = f['name'] if isinstance(f, dict) else f.name
                meta = self.handler.file_metadata_map.get(name)
                
                if not meta:
                    self.log(f" - Missing metadata for {name}")
                    still_failed.append(name)
                    continue

                original_path = meta['original_path']
                # Check for existing txt file
                p = os.path.dirname(original_path)
                f_name = os.path.splitext(os.path.basename(original_path))[0]
                existing_txt_path = os.path.join(p, f_name + ".txt")
                
                if os.path.exists(existing_txt_path):
                    try:
                        with open(existing_txt_path, 'r', encoding='utf-8') as tf:
                            existing_caption = tf.read().strip()
                        
                        if existing_caption:
                            # Save as final caption (no merge needed as we are using the original source)
                            # Actually, save_caption logic handles output directory creation etc.
                            # We might want to pass merge_captions=False to just use this text?
                            # Or if the user wanted merge logic applied to the fallback?
                            # "use that original caption as the final caption" implies exact copy.
                            # But wait, save_caption by default merges if merge_captions=True.
                            # If we want it to be THE caption, we should perhaps just write it?
                            # Using save_caption with merge_captions=False ensures it writes exactly what we pass.
                            caption_utils.save_caption(
                                meta,
                                existing_caption,
                                output_root,
                                merge_captions=False
                            )
                            self.log(f" - Recovered caption for {os.path.basename(original_path)}")
                            continue
                    except Exception as e:
                        self.log(f" - Error reading original caption for {os.path.basename(original_path)}: {e}")
                
                still_failed.append(original_path)

            if still_failed:
                self.log(f"\nTruly failed files ({len(still_failed)}):")
                for path in still_failed:
                    self.log(f" - {path}")

        # --- CLEANUP ---
        if delete_on_completion:
            self.log("\nCleaning up...")
            self.handler.delete_files()
        else:
            self.log("\nSkipping file deletion (preserved).")
        
        for f_path in created_files_to_cleanup:
            if os.path.exists(f_path):
                try:
                    os.remove(f_path)
                    self.log(f"Deleted local job file: {f_path}")
                except Exception as e:
                    self.log(f"Error deleting {f_path}: {e}")