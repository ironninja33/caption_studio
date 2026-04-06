from src.services.gemini_workflow import GeminiBatchWorkflow
from src.services.gemini_batch_handler import BatchHandler


class GeminiBatchService:
    def __init__(self, api_key: str, model_name: str):
        self.api_key = api_key
        self.model_name = model_name

    def create_workflow(self, log_callback=None) -> GeminiBatchWorkflow:
        workflow = GeminiBatchWorkflow(
            api_key=self.api_key,
            model_name=self.model_name,
            log_callback=log_callback,
        )
        return workflow

    def create_handler(self) -> BatchHandler:
        return BatchHandler(api_key=self.api_key, model_name=self.model_name)
