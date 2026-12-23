from pathlib import Path
import threading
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
        self._stop_event = threading.Event()

    @staticmethod
    def _safe_cancel_stream(cancel_fn) -> None:
        try:
            cancel_fn()
        except Exception:
            pass

    def request_stop(self) -> None:
        if self._stop_event.is_set():
            return
        self._stop_event.set()
        cancel_fn = getattr(self.service, "cancel_active_stream", None)
        if callable(cancel_fn):
            threading.Thread(
                target=self._safe_cancel_stream,
                args=(cancel_fn,),
                name="stream-cancel",
                daemon=True,
            ).start()

    def run(self) -> None:
        chunks: List[str] = []
        stream = None
        try:
            stream = self.service.send_message_stream(
                self.message,
                files=self.files,
                stop_event=self._stop_event,
            )
            for chunk in stream:
                if self._stop_event.is_set():
                    break
                if chunk:
                    chunks.append(chunk)
                    self.chunk_received.emit(chunk)
        except Exception as e:
            if not self._stop_event.is_set():
                err = f"[Erreur inattendue]: {str(e)}"
                chunks.append(err)
                self.chunk_received.emit(err)
        finally:
            if stream is not None and hasattr(stream, "close"):
                try:
                    stream.close()
                except Exception:
                    pass

        if self._stop_event.is_set():
            notice = (
                "\n\n*[Génération interrompue par l'utilisateur]*"
                if chunks
                else "[Génération annulée]"
            )
            chunks.append(notice)

        self.finished_response.emit(self.provider_name, self.persona_name, "".join(chunks))


class ServiceInitWorker(QThread):
    """Thread d'arrière-plan pour vérifier la disponibilité et lister les modèles sans geler l'UI."""

    completed = Signal(int, str, bool, str, list)  # request_id, provider_key, is_ready, message, models

    def __init__(
        self,
        request_id: int,
        provider_key: str,
        service: BaseLLMService,
        force_refresh: bool = False,
    ) -> None:
        super().__init__()
        self.request_id = request_id
        self.provider_key = provider_key
        self.service = service
        self.force_refresh = force_refresh

    def run(self) -> None:
        try:
            is_ready, message = self.service.check_availability(force_refresh=self.force_refresh)
        except Exception as e:
            is_ready, message = False, str(e)

        if is_ready:
            try:
                models = self.service.get_available_models()
            except Exception:
                models = [self.service.model_name]
        else:
            models = [self.service.model_name]

        self.completed.emit(self.request_id, self.provider_key, is_ready, message, models)
