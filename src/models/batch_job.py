import json
from pathlib import Path


class BatchJobModel:
    def __init__(self, job_name="", timestamp="", model_name="", prompt_index=0,
                 key_to_file_name=None, file_metadata_subset=None, state_filename=None):
        self.job_name = job_name
        self.timestamp = timestamp
        self.model_name = model_name
        self.prompt_index = prompt_index
        self.key_to_file_name = key_to_file_name or {}
        self.file_metadata_subset = file_metadata_subset or {}
        self.state_filename = state_filename

    @classmethod
    def from_file(cls, path: str) -> "BatchJobModel":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            job_name=data.get("job_name", ""),
            timestamp=data.get("timestamp", ""),
            model_name=data.get("model_name", ""),
            prompt_index=data.get("prompt_index", 0),
            key_to_file_name=data.get("key_to_file_name", {}),
            file_metadata_subset=data.get("file_metadata_subset", {}),
            state_filename=data.get("state_filename"),
        )

    def to_dict(self) -> dict:
        return {
            "job_name": self.job_name,
            "timestamp": self.timestamp,
            "model_name": self.model_name,
            "prompt_index": self.prompt_index,
            "key_to_file_name": self.key_to_file_name,
            "file_metadata_subset": self.file_metadata_subset,
            "state_filename": self.state_filename,
        }
