from pathlib import Path
from typing import List
from PySide6.QtCore import QThread, Signal
from src.base_client import BaseLLMService


class StreamWorker(QThread):
    """Thread dédié au streaming des réponses LLM sans bloquer l'interface."""

    chunk_received = Signal(str)
    finished_response = Signal(str, str, str)  # provider_name, persona_name, full_text

    def __init__(
        self,
        service: BaseLLMService,
        provider_name: str,
        persona_name: str,
        message: str,
        files: List[Path],
    ) -> None:
        super().__init__()
        self.service = service
        self.provider_name = provider_name
        self.persona_name = persona_name
        self.message = message
        self.files = files

    def run(self) -> None:
        chunks: List[str] = []
        try:
            for chunk in self.service.send_message_stream(self.message, files=self.files):
                if chunk:
                    chunks.append(chunk)
                    self.chunk_received.emit(chunk)
        except Exception as e:
            err = f"[Erreur inattendue]: {str(e)}"
            chunks.append(err)
            self.chunk_received.emit(err)

        self.finished_response.emit(self.provider_name, self.persona_name, "".join(chunks))


class ServiceInitWorker(QThread):
    """Thread d'arrière-plan pour vérifier la disponibilité et lister les modèles sans geler l'UI."""

    completed = Signal(int, str, bool, str, list)  # request_id, provider_key, is_ready, message, models

    def __init__(self, request_id: int, provider_key: str, service: BaseLLMService) -> None:
        super().__init__()
        self.request_id = request_id
        self.provider_key = provider_key
        self.service = service

    def run(self) -> None:
        try:
            is_ready, message = self.service.check_availability()
        except Exception as e:
            is_ready, message = False, str(e)

        try:
            models = self.service.get_available_models()
        except Exception:
            models = [self.service.model_name]

        self.completed.emit(self.request_id, self.provider_key, is_ready, message, models)
