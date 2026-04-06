import json
from pathlib import Path


class AppSettings:
    _instance = None
    CONFIG_DIR = Path.home() / ".config" / "image_preprocessing"
    SETTINGS_FILE = CONFIG_DIR / "settings.json"
    GEMINI_PROMPTS_DIR = CONFIG_DIR / "prompts" / "gemini"
    HF_PROMPTS_DIR = CONFIG_DIR / "prompts" / "huggingface"

    DEFAULTS = {
        "gemini_api_key": "",
        "gemini_models": [
            "gemini-3-pro-preview",
            "gemini-3.1-pro-preview",
            "gemini-3-flash-preview",
            "gemini-2.5-pro",
        ],
        "hf_models": [
            "fancyfeast/llama-joycaption-beta-one-hf-llava",
        ],
        "last_root_directory": None,
        "last_output_directory": None,
        "last_bulk_model": None,
        "merge_output_directory": None,
        "merge_conflict_mode": "overwrite",
        "merge_delete_source": False,
        "hf_api_key": "",
        "hf_upload_repo_id": "",
        "hf_upload_private": True,
        "hf_upload_workers": 8,
    }

    def __init__(self):
        self._data: dict = {}

    @classmethod
    def instance(cls) -> "AppSettings":
        if cls._instance is None:
            cls._instance = cls()
            cls._instance.load()
        return cls._instance

    def load(self):
        self.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        self.GEMINI_PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
        self.HF_PROMPTS_DIR.mkdir(parents=True, exist_ok=True)

        if self.SETTINGS_FILE.exists():
            with open(self.SETTINGS_FILE, "r", encoding="utf-8") as f:
                self._data = json.load(f)
        else:
            self._data = {}

        for key, default in self.DEFAULTS.items():
            if key not in self._data:
                self._data[key] = default

    def save(self):
        self.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        with open(self.SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2)

    @property
    def gemini_api_key(self) -> str:
        return self._data.get("gemini_api_key", self.DEFAULTS["gemini_api_key"])

    @gemini_api_key.setter
    def gemini_api_key(self, value: str):
        self._data["gemini_api_key"] = value

    @property
    def gemini_models(self) -> list[str]:
        return self._data.get("gemini_models", list(self.DEFAULTS["gemini_models"]))

    @gemini_models.setter
    def gemini_models(self, value: list[str]):
        self._data["gemini_models"] = value

    @property
    def hf_models(self) -> list[str]:
        return self._data.get("hf_models", list(self.DEFAULTS["hf_models"]))

    @hf_models.setter
    def hf_models(self, value: list[str]):
        self._data["hf_models"] = value

    @property
    def last_root_directory(self) -> str | None:
        return self._data.get("last_root_directory", self.DEFAULTS["last_root_directory"])

    @last_root_directory.setter
    def last_root_directory(self, value: str | None):
        self._data["last_root_directory"] = value

    @property
    def last_output_directory(self) -> str | None:
        return self._data.get("last_output_directory", self.DEFAULTS["last_output_directory"])

    @last_output_directory.setter
    def last_output_directory(self, value: str | None):
        self._data["last_output_directory"] = value

    @property
    def last_bulk_model(self) -> str | None:
        return self._data.get("last_bulk_model", self.DEFAULTS["last_bulk_model"])

    @last_bulk_model.setter
    def last_bulk_model(self, value: str | None):
        self._data["last_bulk_model"] = value

    @property
    def merge_output_directory(self) -> str | None:
        return self._data.get("merge_output_directory", self.DEFAULTS["merge_output_directory"])

    @merge_output_directory.setter
    def merge_output_directory(self, value: str | None):
        self._data["merge_output_directory"] = value

    @property
    def merge_conflict_mode(self) -> str:
        return self._data.get("merge_conflict_mode", self.DEFAULTS["merge_conflict_mode"])

    @merge_conflict_mode.setter
    def merge_conflict_mode(self, value: str):
        self._data["merge_conflict_mode"] = value

    @property
    def merge_delete_source(self) -> bool:
        return self._data.get("merge_delete_source", self.DEFAULTS["merge_delete_source"])

    @merge_delete_source.setter
    def merge_delete_source(self, value: bool):
        self._data["merge_delete_source"] = value

    @property
    def hf_api_key(self) -> str:
        return self._data.get("hf_api_key", self.DEFAULTS["hf_api_key"])

    @hf_api_key.setter
    def hf_api_key(self, value: str):
        self._data["hf_api_key"] = value

    @property
    def hf_upload_repo_id(self) -> str:
        return self._data.get("hf_upload_repo_id", self.DEFAULTS["hf_upload_repo_id"])

    @hf_upload_repo_id.setter
    def hf_upload_repo_id(self, value: str):
        self._data["hf_upload_repo_id"] = value

    @property
    def hf_upload_private(self) -> bool:
        return self._data.get("hf_upload_private", self.DEFAULTS["hf_upload_private"])

    @hf_upload_private.setter
    def hf_upload_private(self, value: bool):
        self._data["hf_upload_private"] = value

    @property
    def hf_upload_workers(self) -> int:
        return self._data.get("hf_upload_workers", self.DEFAULTS["hf_upload_workers"])

    @hf_upload_workers.setter
    def hf_upload_workers(self, value: int):
        self._data["hf_upload_workers"] = value

    def list_gemini_prompts(self) -> list[dict]:
        return self._list_prompts(self.GEMINI_PROMPTS_DIR)

    def list_huggingface_prompts(self) -> list[dict]:
        return self._list_prompts(self.HF_PROMPTS_DIR)

    def _list_prompts(self, prompts_dir: Path) -> list[dict]:
        prompts = []
        if prompts_dir.is_dir():
            for f in sorted(prompts_dir.iterdir()):
                if f.suffix == ".txt" and f.is_file():
                    prompts.append({
                        "name": f.stem,
                        "path": f,
                        "content": f.read_text(encoding="utf-8"),
                    })
        return prompts

    def create_prompt(self, provider: str, name: str, content: str) -> Path:
        prompts_dir = self._prompts_dir(provider)
        prompts_dir.mkdir(parents=True, exist_ok=True)
        path = prompts_dir / f"{name}.txt"
        path.write_text(content, encoding="utf-8")
        return path

    def rename_prompt(self, provider: str, old_name: str, new_name: str):
        prompts_dir = self._prompts_dir(provider)
        old_path = prompts_dir / f"{old_name}.txt"
        new_path = prompts_dir / f"{new_name}.txt"
        if old_path.exists():
            old_path.rename(new_path)

    def delete_prompt(self, provider: str, name: str):
        prompts_dir = self._prompts_dir(provider)
        path = prompts_dir / f"{name}.txt"
        if path.exists():
            path.unlink()

    def save_prompt(self, provider: str, name: str, content: str):
        prompts_dir = self._prompts_dir(provider)
        path = prompts_dir / f"{name}.txt"
        path.write_text(content, encoding="utf-8")

    def _prompts_dir(self, provider: str) -> Path:
        if provider == "gemini":
            return self.GEMINI_PROMPTS_DIR
        return self.HF_PROMPTS_DIR
