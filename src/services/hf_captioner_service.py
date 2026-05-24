import threading
from pathlib import Path

from src.services.hf_base import HuggingFaceModelService
from src.services.hf_gpu_arbiter import HFGpuArbiter


class HuggingFaceCaptionerService(HuggingFaceModelService):
    """LLaVA-style HF captioner. Single-image inference."""

    def __init__(self):
        super().__init__()
        self._model = None
        self._processor = None
        self._device = "cuda"
        self._lock = threading.Lock()

    def is_loaded(self) -> bool:
        return self._model is not None

    def load_model(self, model_name: str):
        """Loads model. Call from worker thread - this blocks for 30-60s."""
        import torch
        from transformers import AutoProcessor, LlavaForConditionalGeneration

        with self._lock:
            if self._current_model_name == model_name and self._model is not None:
                return

            self.unload_model()

            try:
                HFGpuArbiter.instance().acquire(self)
                self._processor = AutoProcessor.from_pretrained(model_name)
                self._model = LlavaForConditionalGeneration.from_pretrained(
                    model_name, dtype=torch.bfloat16, device_map=0
                )
                self._model.eval()
                self._current_model_name = model_name
                self.model_loaded.emit(model_name)
            except Exception as e:
                self._model = None
                self._processor = None
                self._current_model_name = None
                HFGpuArbiter.instance().release(self)
                self.load_error.emit(str(e))
                raise

    def unload_model(self):
        """Frees GPU memory."""
        if self._model is not None:
            import torch

            del self._model
            del self._processor
            self._model = None
            self._processor = None
            self._current_model_name = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            HFGpuArbiter.instance().release(self)
            self.model_unloaded.emit()

    def predict(self, image_path: Path, prompt_text: str) -> str:
        """Single image inference. Returns caption string."""
        import torch
        from PIL import Image

        if self._model is None or self._processor is None:
            raise RuntimeError("No model loaded")

        with torch.no_grad():
            image = Image.open(image_path).convert("RGB")

            convo = [
                {"role": "system", "content": "You are a helpful image captioner."},
                {"role": "user", "content": prompt_text},
            ]

            convo_string = self._processor.apply_chat_template(
                convo, tokenize=False, add_generation_prompt=True
            )

            inputs = self._processor(
                text=[convo_string], images=[image], return_tensors="pt"
            ).to(self._device)
            inputs['pixel_values'] = inputs['pixel_values'].to(torch.bfloat16)

            generate_ids = self._model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=True,
                suppress_tokens=None,
                use_cache=True,
                temperature=0.6,
                top_k=None,
                top_p=0.9,
            )[0]

            generate_ids = generate_ids[inputs['input_ids'].shape[1]:]

            caption = self._processor.tokenizer.decode(
                generate_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            return caption.strip()

    def predict_batch(
        self,
        items: list,
        prompt_text: str,
        progress_callback=None,
        stop_event=None,
    ) -> list[tuple[Path, str | None]]:
        """Caption multiple images sequentially.

        Items are CaptionItem objects or (path, ...) tuples.
        """
        results = []
        total = len(items)
        for i, item in enumerate(items):
            if stop_event and stop_event.is_set():
                break
            image_path = item.image_path if hasattr(item, 'image_path') else item[0]
            try:
                caption = self.predict(image_path, prompt_text)
                results.append((image_path, caption))
            except Exception as e:
                print(f"HF error for {image_path.name}: {e}")
                results.append((image_path, None))
            if progress_callback:
                progress_callback(i + 1, total)
        return results
