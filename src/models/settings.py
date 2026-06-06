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
        "gemini_models_cache": [],
        "gemini_models_cache_fetched_at": None,  # ISO 8601 string or None
        "gemini_extra_models": [],
        "hf_caption_models": [
            "fancyfeast/llama-joycaption-beta-one-hf-llava",
        ],
        "hf_tag_models": [
            "SmilingWolf/wd-eva02-large-tagger-v3",
            "pixai-labs/pixai-tagger-v0.9",
            "lodestones/taggerine",
        ],
        "tagger_batch_size": 4,
        "harmonize_autotags": True,
        "hide_unmatched_autotags": False,
        "highlight_unknown_user_tags": False,
        "unmatched_highlight_color": "#B71C1C",
        "captioned_highlight_color": "#2E7D32",
        "passthrough_block_color": "#F57C00",
        "individually_accepted_color": "#2196F3",
        "user_tag_onboarding_dismissed": False,
        # Q7 (tag state refactor) — remembers the user's last choice in
        # the per-image default-state dialog on Open / Refresh. One of:
        # 'manual' (default) | 'whitelist' | 'unmatched'.
        "last_default_new_tag_state": "manual",
        "last_root_directory": None,
        # Manual captioner session state — restored on next launch so the
        # user picks up where they left off (subdir selection + active
        # thumbnail). Search state is intentionally not persisted.
        "last_manual_selected_subdirs": [],         # list[str] canonical names
        "last_manual_active_image": None,           # "subdir/filename.ext"
        "last_output_directory": None,
        "last_manual_gemini_model": None,
        "last_manual_gemini_prompt": None,
        "last_manual_hf_caption_model": None,
        "last_manual_hf_caption_prompt": None,
        "last_manual_hf_tag_model": None,
        "last_bulk_gemini_model": None,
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

        self._migrate()

        for key, default in self.DEFAULTS.items():
            if key not in self._data:
                self._data[key] = default

    def _migrate(self):
        """Apply one-time, idempotent migrations to the loaded settings dict."""
        # hf_models -> hf_caption_models. The legacy field only ever held caption
        # models, so the rename is a safe value copy.
        if "hf_models" in self._data and "hf_caption_models" not in self._data:
            self._data["hf_caption_models"] = self._data["hf_models"]
        self._data.pop("hf_models", None)

        # Phase 0.5: gemini_models (user-edited list) -> gemini_extra_models.
        # Preserve any custom entries the user had added in the old UI.
        if "gemini_models" in self._data:
            legacy = self._data.pop("gemini_models")
            if "gemini_extra_models" not in self._data:
                self._data["gemini_extra_models"] = list(legacy or [])

        # Phase 0.5: last_bulk_model -> last_bulk_gemini_model.
        if "last_bulk_model" in self._data and "last_bulk_gemini_model" not in self._data:
            self._data["last_bulk_gemini_model"] = self._data["last_bulk_model"]
        self._data.pop("last_bulk_model", None)

        # Idempotent: ensure every model name in `hf_tag_models` defaults is
        # also present in the user's stored list. (Existing users upgrading
        # would otherwise miss models we add to the defaults later.)
        if "hf_tag_models" in self._data and isinstance(self._data["hf_tag_models"], list):
            existing_lower = {m.lower() for m in self._data["hf_tag_models"]}
            for default_model in self.DEFAULTS["hf_tag_models"]:
                if default_model.lower() not in existing_lower:
                    self._data["hf_tag_models"].append(default_model)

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
    def gemini_models_cache(self) -> list[str]:
        return self._data.get("gemini_models_cache", list(self.DEFAULTS["gemini_models_cache"]))

    @gemini_models_cache.setter
    def gemini_models_cache(self, value: list[str]):
        self._data["gemini_models_cache"] = list(value)

    @property
    def gemini_models_cache_fetched_at(self) -> str | None:
        return self._data.get("gemini_models_cache_fetched_at")

    @gemini_models_cache_fetched_at.setter
    def gemini_models_cache_fetched_at(self, value: str | None):
        self._data["gemini_models_cache_fetched_at"] = value

    @property
    def gemini_extra_models(self) -> list[str]:
        return self._data.get("gemini_extra_models", list(self.DEFAULTS["gemini_extra_models"]))

    @gemini_extra_models.setter
    def gemini_extra_models(self, value: list[str]):
        self._data["gemini_extra_models"] = list(value)

    @property
    def hf_caption_models(self) -> list[str]:
        return self._data.get("hf_caption_models", list(self.DEFAULTS["hf_caption_models"]))

    @hf_caption_models.setter
    def hf_caption_models(self, value: list[str]):
        self._data["hf_caption_models"] = value

    @property
    def hf_tag_models(self) -> list[str]:
        return self._data.get("hf_tag_models", list(self.DEFAULTS["hf_tag_models"]))

    @hf_tag_models.setter
    def hf_tag_models(self, value: list[str]):
        self._data["hf_tag_models"] = value

    @property
    def tagger_batch_size(self) -> int:
        return self._data.get("tagger_batch_size", self.DEFAULTS["tagger_batch_size"])

    @tagger_batch_size.setter
    def tagger_batch_size(self, value: int):
        self._data["tagger_batch_size"] = value

    @property
    def harmonize_autotags(self) -> bool:
        return self._data.get("harmonize_autotags", self.DEFAULTS["harmonize_autotags"])

    @harmonize_autotags.setter
    def harmonize_autotags(self, value: bool):
        self._data["harmonize_autotags"] = value

    @property
    def hide_unmatched_autotags(self) -> bool:
        return self._data.get("hide_unmatched_autotags", self.DEFAULTS["hide_unmatched_autotags"])

    @hide_unmatched_autotags.setter
    def hide_unmatched_autotags(self, value: bool):
        self._data["hide_unmatched_autotags"] = value

    @property
    def last_root_directory(self) -> str | None:
        return self._data.get("last_root_directory", self.DEFAULTS["last_root_directory"])

    @last_root_directory.setter
    def last_root_directory(self, value: str | None):
        self._data["last_root_directory"] = value

    @property
    def last_manual_selected_subdirs(self) -> list[str]:
        return list(self._data.get(
            "last_manual_selected_subdirs",
            self.DEFAULTS["last_manual_selected_subdirs"],
        ))

    @last_manual_selected_subdirs.setter
    def last_manual_selected_subdirs(self, value):
        self._data["last_manual_selected_subdirs"] = list(value or [])

    @property
    def last_manual_active_image(self) -> str | None:
        return self._data.get(
            "last_manual_active_image",
            self.DEFAULTS["last_manual_active_image"],
        )

    @last_manual_active_image.setter
    def last_manual_active_image(self, value: str | None):
        self._data["last_manual_active_image"] = value

    @property
    def last_output_directory(self) -> str | None:
        return self._data.get("last_output_directory", self.DEFAULTS["last_output_directory"])

    @last_output_directory.setter
    def last_output_directory(self, value: str | None):
        self._data["last_output_directory"] = value

    @property
    def last_bulk_gemini_model(self) -> str | None:
        return self._data.get("last_bulk_gemini_model")

    @last_bulk_gemini_model.setter
    def last_bulk_gemini_model(self, value: str | None):
        self._data["last_bulk_gemini_model"] = value

    @property
    def last_manual_gemini_model(self) -> str | None:
        return self._data.get("last_manual_gemini_model")

    @last_manual_gemini_model.setter
    def last_manual_gemini_model(self, value: str | None):
        self._data["last_manual_gemini_model"] = value

    @property
    def last_manual_gemini_prompt(self) -> str | None:
        return self._data.get("last_manual_gemini_prompt")

    @last_manual_gemini_prompt.setter
    def last_manual_gemini_prompt(self, value: str | None):
        self._data["last_manual_gemini_prompt"] = value

    @property
    def last_manual_hf_caption_model(self) -> str | None:
        return self._data.get("last_manual_hf_caption_model")

    @last_manual_hf_caption_model.setter
    def last_manual_hf_caption_model(self, value: str | None):
        self._data["last_manual_hf_caption_model"] = value

    @property
    def last_manual_hf_caption_prompt(self) -> str | None:
        return self._data.get("last_manual_hf_caption_prompt")

    @last_manual_hf_caption_prompt.setter
    def last_manual_hf_caption_prompt(self, value: str | None):
        self._data["last_manual_hf_caption_prompt"] = value

    @property
    def last_manual_hf_tag_model(self) -> str | None:
        return self._data.get("last_manual_hf_tag_model")

    @last_manual_hf_tag_model.setter
    def last_manual_hf_tag_model(self, value: str | None):
        self._data["last_manual_hf_tag_model"] = value

    @property
    def highlight_unknown_user_tags(self) -> bool:
        return self._data.get("highlight_unknown_user_tags",
                              self.DEFAULTS["highlight_unknown_user_tags"])

    @highlight_unknown_user_tags.setter
    def highlight_unknown_user_tags(self, value: bool):
        self._data["highlight_unknown_user_tags"] = bool(value)

    @property
    def unmatched_highlight_color(self) -> str:
        return self._data.get(
            "unmatched_highlight_color",
            self.DEFAULTS["unmatched_highlight_color"],
        )

    @unmatched_highlight_color.setter
    def unmatched_highlight_color(self, value: str):
        self._data["unmatched_highlight_color"] = value

    @property
    def captioned_highlight_color(self) -> str:
        return self._data.get(
            "captioned_highlight_color",
            self.DEFAULTS["captioned_highlight_color"],
        )

    @captioned_highlight_color.setter
    def captioned_highlight_color(self, value: str):
        self._data["captioned_highlight_color"] = value

    @property
    def passthrough_block_color(self) -> str:
        return self._data.get(
            "passthrough_block_color",
            self.DEFAULTS["passthrough_block_color"],
        )

    @passthrough_block_color.setter
    def passthrough_block_color(self, value: str):
        self._data["passthrough_block_color"] = value

    @property
    def individually_accepted_color(self) -> str:
        return self._data.get(
            "individually_accepted_color",
            self.DEFAULTS["individually_accepted_color"],
        )

    @individually_accepted_color.setter
    def individually_accepted_color(self, value: str):
        self._data["individually_accepted_color"] = value

    @property
    def last_default_new_tag_state(self) -> str:
        return self._data.get(
            "last_default_new_tag_state",
            self.DEFAULTS["last_default_new_tag_state"],
        )

    @last_default_new_tag_state.setter
    def last_default_new_tag_state(self, value: str):
        if value not in ("manual", "whitelist", "unmatched"):
            raise ValueError(f"invalid tag state: {value}")
        self._data["last_default_new_tag_state"] = value

    @property
    def user_tag_onboarding_dismissed(self) -> bool:
        return self._data.get("user_tag_onboarding_dismissed",
                              self.DEFAULTS["user_tag_onboarding_dismissed"])

    @user_tag_onboarding_dismissed.setter
    def user_tag_onboarding_dismissed(self, value: bool):
        self._data["user_tag_onboarding_dismissed"] = bool(value)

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
