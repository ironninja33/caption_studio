from src.models.settings import AppSettings
from src.views.settings_dialog import SettingsDialog


class SettingsController:
    def __init__(self, settings: AppSettings):
        self.settings = settings

    def open_dialog(self, parent=None):
        """Opens the settings dialog. Returns True if settings were changed."""
        dialog = SettingsDialog(parent)

        # Populate dialog from current settings
        dialog.set_settings({
            "gemini_api_key": self.settings.gemini_api_key,
            "gemini_models": list(self.settings.gemini_models),
            "hf_caption_models": list(self.settings.hf_caption_models),
            "hf_tag_models": list(self.settings.hf_tag_models),
            "hf_api_key": self.settings.hf_api_key,
            "gemini_prompts": {p["name"]: p["content"] for p in self.settings.list_gemini_prompts()},
            "hf_prompts": {p["name"]: p["content"] for p in self.settings.list_huggingface_prompts()},
        })

        if dialog.exec():
            # Apply settings
            new = dialog.get_settings()
            self.settings.gemini_api_key = new["gemini_api_key"]
            self.settings.gemini_models = new["gemini_models"]
            self.settings.hf_caption_models = new["hf_caption_models"]
            self.settings.hf_tag_models = new["hf_tag_models"]
            self.settings.hf_api_key = new["hf_api_key"]

            # Handle prompt changes - save all prompts from dialog
            for name, content in new.get("gemini_prompts", {}).items():
                self.settings.save_prompt("gemini", name, content)
            for name, content in new.get("hf_prompts", {}).items():
                self.settings.save_prompt("huggingface", name, content)

            self.settings.save()
            return True
        return False
