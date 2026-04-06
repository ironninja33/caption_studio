from google import genai
from google.genai import types
import os
import json
import time
import datetime
from tqdm import tqdm
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

from src.utils.config import IMAGE_EXTENSIONS, FAILURE_TERMS, NUM_UPLOAD_WORKERS, get_md5


class BatchHandler:
    def __init__(self, api_key, model_name):
        self.model_name = model_name
        self.client = genai.Client(api_key=api_key)
        # Map client_file.name -> {path, concept_name, output_dir, uri, mime_type}
        self.file_metadata_map = {}
        # Key mapping for current batch: request_key -> client_file.name
        self.key_to_file_name = {}

    def delete_files(self):
        print("Listing files to delete...")
        for client_file in self.client.files.list():
            try:
                self.client.files.delete(name=client_file.name)
                print(f"Deleted {client_file.name}")
            except Exception as e:
                print(f"Error deleting file {client_file.name}: {e}")
        print("All files deleted.")

    def stop_jobs_and_delete_files(self):
        print("Checking for active batch jobs...")
        try:
            for job in self.client.batches.list():
                if job.state.name not in ('JOB_STATE_SUCCEEDED', 'JOB_STATE_FAILED', 'JOB_STATE_CANCELLED'):
                    print(f"Cancelling job {job.name} (State: {job.state.name})...")
                    try:
                        self.client.batches.cancel(name=job.name)
                        print(f"Job {job.name} cancelled.")
                    except Exception as e:
                        print(f"Error cancelling job {job.name}: {e}")
                else:
                    print(f"Job {job.name} is already finished ({job.state.name}).")
        except Exception as e:
             print(f"Error listing jobs: {e}")

        # Wait a moment for cancellations to propagate
        time.sleep(2)
        
        self.delete_files()

    def upload_files_from_directories(self, directories, output_root, progress_callback=None, file_whitelist=None):
        """
        Uploads files from multiple directories concurrently.
        Returns a list of all uploaded client_file objects.
        """
        all_uploaded_files = []
        files_to_upload = []

        # 1. Gather all files
        for input_dir in directories:
            input_path = Path(input_dir)
            if not input_path.exists():
                print(f"Warning: Input directory {input_path} does not exist. Skipping.")
                continue
            
            concept_name = input_path.name
            current_files = [f for f in input_path.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]
            
            for f in current_files:
                if file_whitelist is not None and str(f) not in file_whitelist:
                    continue
                files_to_upload.append((concept_name, f))

        total_files = len(files_to_upload)
        if total_files == 0:
            return []

        print(f"Uploading {total_files} images with {NUM_UPLOAD_WORKERS} workers...")
        if progress_callback:
            progress_callback(0, total_files)

        pbar = tqdm(total=total_files, desc="Uploading Files")
        progress_lock = threading.Lock()
        current_progress = 0

        def upload_single_file(concept_name, full_file_path):
            nonlocal current_progress
            
            file_hash = get_md5(str(full_file_path))
            display_name = f"{full_file_path.stem}_{file_hash}"[:60]
            
            try:
                client_file = self.client.files.upload(
                    file=str(full_file_path),
                    config=types.UploadFileConfig(display_name=display_name)
                )
                
                # Store metadata
                meta = {
                    "original_path": str(full_file_path),
                    "concept_name": concept_name,
                    "display_name": display_name,
                    "uri": client_file.uri,
                    "mime_type": client_file.mime_type
                }
                
                with progress_lock:
                    self.file_metadata_map[client_file.name] = meta
                    current_progress += 1
                    pbar.update(1)
                    if progress_callback:
                        progress_callback(current_progress, total_files)
                        
                return client_file
            except Exception as e:
                print(f"Failed to upload {full_file_path}: {e}")
                with progress_lock:
                    current_progress += 1 # Count failure as progress so bar finishes? Or should we?
                    pbar.update(1)
                    if progress_callback:
                        progress_callback(current_progress, total_files)
                return None

        with ThreadPoolExecutor(max_workers=NUM_UPLOAD_WORKERS) as executor:
            futures = [executor.submit(upload_single_file, c, f) for c, f in files_to_upload]
            
            for future in as_completed(futures):
                result = future.result()
                if result:
                    all_uploaded_files.append(result)

        pbar.close()
        return all_uploaded_files

    def create_and_submit_batch(self, client_files, prompt, job_state_dir, prompt_index=0):
        """
        Creates a batch job for the given files and prompt.
        """
        if not client_files:
            print("No files to process.")
            return None, None

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_id = f"batch_{timestamp}_{get_md5(prompt)[:6]}"
        
        batch_requests = []
        self.key_to_file_name = {} # Reset for this batch

        for i, client_file in enumerate(client_files):
            # client_file can be a real object or a dict (if hydrating from resume)
            # handle both
            if isinstance(client_file, dict):
                cf_name = client_file.get('name') or client_file.get('display_name') # wait, key is .name usually
                # If it's a metadata dict, it doesn't have .name. 
                # We need to ensure we pass something that has name, uri, mime_type.
                # Let's assume input is list of objects with attributes or dicts accessable by .get
                # But typically we pass the original client_file objects.
                # In resume, we will reconstruct objects or pass dicts.
                # Let's normalize access.
                cf_uri = client_file.get('uri')
                cf_mime = client_file.get('mime_type')
                # For name, we rely on the map key? 
                # Actually, self.file_metadata_map is keyed by `name`.
                # If we pass dicts, we need to know the name key.
                # Let's assume we pass objects that implement .name, .uri, .mime_type
                # We can create a simple wrapper class if needed.
                pass
            
            # Simple attribute access wrapper handling
            try:
                cf_name = client_file.name
                cf_uri = client_file.uri
                cf_mime = client_file.mime_type
            except AttributeError:
                # Assume dict-like
                cf_name = client_file['name'] # We need to ensure we populate this for resume
                cf_uri = client_file['uri']
                cf_mime = client_file['mime_type']

            request_key = f"{cf_name}_{i}"
            self.key_to_file_name[request_key] = cf_name
            
            request = {
                "key": request_key,
                "request": {
                    "contents": [
                        {
                            "parts": [
                                {"text": prompt},
                                {"file_data": {"mimeType": cf_mime, "file_uri": cf_uri}},
                            ],
                        }
                    ],
                }
            }
            batch_requests.append(request)

        # Create JSONL
        json_filename = os.path.join(job_state_dir, f"{batch_id}.jsonl")
        with open(json_filename, "w") as json_file:
            for request in batch_requests:
                json_file.write(json.dumps(request) + "\n")

        print(f"Uploading batch config for {len(batch_requests)} requests...")
        request_file = self.client.files.upload(
            file=json_filename,
            config=types.UploadFileConfig(display_name=f"config-{batch_id}", mime_type="application/json")
        )

        print("Submitting batch job...")
        job = self.client.batches.create(
            model=self.model_name,
            src=request_file.name,
            config=types.CreateBatchJobConfig(display_name=batch_id)
        )
        
        print(f"Batch Job Submitted. Name: {job.name}. Status: {job.state}")

        job_state = {
            "job_name": job.name,
            "timestamp": timestamp,
            "model_name": self.model_name,
            "key_to_file_name": self.key_to_file_name,
            "file_metadata_subset": {
                k: self.file_metadata_map[k] for k in self.key_to_file_name.values()
            },
            "json_filename": json_filename,
            "prompt_index": prompt_index
        }
        
        state_filename = os.path.join(job_state_dir, f"job_state_{batch_id}.json")
        with open(state_filename, "w") as f:
            json.dump(job_state, f, indent=2)
        
        job_state["state_filename"] = state_filename
            
        return job, job_state

    def wait_for_job(self, job_name, status_callback=None):
        terminal_states = ('JOB_STATE_SUCCEEDED', 'JOB_STATE_FAILED', 'JOB_STATE_CANCELLED', 'JOB_STATE_EXPIRED')
        while True:
            try:
                batch_job = self.client.batches.get(name=job_name)
                state = batch_job.state.name
                update_time = getattr(batch_job, 'update_time', None)
                if status_callback:
                    status_callback(state, str(update_time) if update_time else '')
                if state in terminal_states:
                    break
            except Exception as e:
                if status_callback:
                    status_callback('POLL_ERROR', str(e))
            time.sleep(30)
        return batch_job

    def process_finished_job(self, job, job_state):
        """
        Downloads results.
        Returns:
            failed_files: list of client_file names (or keys) that failed.
            successful_results: list of dicts {'metadata': ..., 'text': ...}
        """
        failed_files = []
        successful_results = []
        
        if job.state.name != 'JOB_STATE_SUCCEEDED':
            print(f"Job failed or cancelled. All files in this batch are considered failed.")
            return list(job_state["key_to_file_name"].values()), []

        result_file_name = job.dest.file_name
        print(f"Downloading results from: {result_file_name}")
        
        try:
            file_content_bytes = self.client.files.download(file=result_file_name)
            file_content = file_content_bytes.decode('utf-8')
        except Exception as e:
            print(f"Error downloading results: {e}")
            return list(job_state["key_to_file_name"].values()), []

        key_map = job_state["key_to_file_name"]
        metadata_map = job_state["file_metadata_subset"]
        
        processed_keys = set()

        for line in file_content.splitlines():
            if not line: continue
            
            parsed_response = json.loads(line)
            key = parsed_response["key"]
            processed_keys.add(key)
            
            if key not in key_map:
                print(f"Warning: Unknown key {key}")
                continue
                
            client_file_name = key_map[key]
            metadata = metadata_map.get(client_file_name)
            
            if not metadata:
                print(f"Missing metadata for {client_file_name}")
                failed_files.append(client_file_name)
                continue

            try:
                if "error" in parsed_response:
                    print(f"Request failed for {metadata['display_name']}: {parsed_response['error']}")
                    failed_files.append(client_file_name)
                    continue

                candidates = parsed_response.get("response", {}).get("candidates", [])
                if candidates and candidates[0].get("content") and candidates[0]["content"].get("parts"):
                    content = candidates[0]["content"]["parts"][0]["text"]
                    successful_results.append({
                        "metadata": metadata,
                        "text": content
                    })
                else:
                    finish_reason = candidates[0].get("finishReason") if candidates else "UNKNOWN"
                    print(f"No content for {metadata['display_name']}. Finish Reason: {finish_reason}")
                    failed_files.append(client_file_name)
                    
            except Exception as e:
                print(f"Error processing result for {metadata['display_name']}: {e}")
                failed_files.append(client_file_name)

        # Check for missing results
        for k, v in key_map.items():
            if k not in processed_keys:
                print(f"Result missing for {v}")
                failed_files.append(v)
                
        return failed_files, successful_results