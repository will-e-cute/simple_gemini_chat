from pathlib import Path
import re
import threading
import time
from typing import Dict, Iterator, List, Optional, Tuple, Union
from google import genai
from google.genai import types
from src.base_client import ATTACHED_FILE_SAFETY_NOTE, BaseLLMService
from src.config import Persona
from src.file_processor import FileProcessor

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GEMINI_FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
]
MEDIA_CHAR_ESTIMATE = 2000
CHAT_HTTP_TIMEOUT_MS = 120000  # 120s timeout sur les appels chat Gemini
PROBE_HTTP_TIMEOUT_MS = 10000  # Minimum deadline accepted by Gemini API (10s)
PROBE_MIN_WAIT_S = 3.5
PROBE_MAX_WAIT_S = 8.0
PROBE_MAX_WORKERS = 32
_ZERO_QUOTA_RE = re.compile(r"\blimit\s*:\s*0\b", re.IGNORECASE)
_MODEL_VERSION_RE = re.compile(r"^(?:gemini|gemma)-(\d+)(?:\.(\d+))?")

_EXCLUDED_MODEL_TOKENS = (
    "embedding",
    "tts",
    "-image",
    "imagen",
    "veo",
    "lyria",
    "transcribe",
    "nano-banana",
    "robotics",
    "computer-use",
    "deep-research",
    "omni",
    "antigravity",
    "aqa",
)


class GeminiService(BaseLLMService):
    def __init__(self, api_key: str, model_name: str = DEFAULT_GEMINI_MODEL) -> None:
        super().__init__(model_name=model_name)
        self.api_key = api_key
        self.client: Optional[genai.Client] = None
        self.chat_session = None
        self._cached_models: Optional[List[str]] = None
        self._models_lock = threading.Lock()
        self._stream_lock = threading.Lock()
        self._active_stream_client: Optional[genai.Client] = None
        self._stream_aborted = False

        if self.api_key:
            self._init_client()

    @property
    def provider_name(self) -> str:
        return f"Gemini ({self.model_name})"

    def _fallback_models(self) -> List[str]:
        models = list(DEFAULT_GEMINI_FALLBACK_MODELS)
        if self.model_name and self.model_name not in models:
            models.insert(0, self.model_name)
        return models

    @staticmethod
    def _is_chat_model(model_name: str) -> bool:
        lower = model_name.lower()
        if not lower.startswith(("gemini-", "gemma-")):
            return False
        return not any(token in lower for token in _EXCLUDED_MODEL_TOKENS)

    @staticmethod
    def _sort_models(models: List[str]) -> List[str]:
        def sort_key(item: Tuple[int, str]) -> Tuple[int, int, int, int, int, int, int]:
            index, name = item
            lower = name.lower()
            is_gemma = 1 if lower.startswith("gemma-") else 0
            is_latest_alias = 1 if lower.endswith("-latest") else 0
            match = _MODEL_VERSION_RE.match(lower)
            major = int(match.group(1)) if match else 0
            minor = int(match.group(2)) if match and match.group(2) else 0
            is_preview = 1 if ("preview" in lower or "-exp" in lower) else 0
            is_lite = 1 if "lite" in lower else 0
            return (is_gemma, is_latest_alias, -major, -minor, is_preview, is_lite, index)

        return [name for _, name in sorted(enumerate(models), key=sort_key)]

    @staticmethod
    def _is_model_rejection_error(exc: Exception) -> bool:
        code = getattr(exc, "code", None)
        status = str(getattr(exc, "status", "") or "").upper()
        message = str(exc)
        if code in (400, 403, 404) or status in (
            "INVALID_ARGUMENT",
            "PERMISSION_DENIED",
            "NOT_FOUND",
        ):
            return True
        if (code == 429 or status == "RESOURCE_EXHAUSTED") and _ZERO_QUOTA_RE.search(message):
            return True
        return False

    def _fetch_models_from_api(self) -> List[str]:
        if not self.client:
            return []
        models = self.client.models.list()
        available: List[str] = []
        seen = set()
        for m in models:
            actions = getattr(m, "supported_actions", None)
            raw_name = getattr(m, "name", None)
            if not actions or "generateContent" not in actions or not raw_name:
                continue
            clean_name = raw_name.replace("models/", "")
            if clean_name not in seen and self._is_chat_model(clean_name):
                seen.add(clean_name)
                available.append(clean_name)
        return available

    def _probe_model(self, model_name: str) -> bool:
        if not self.client:
            return False
        try:
            self.client.models.generate_content(
                model=model_name,
                contents=".",
                config=types.GenerateContentConfig(
                    max_output_tokens=1,
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                    http_options=types.HttpOptions(
                        timeout=PROBE_HTTP_TIMEOUT_MS,
                        retry_options=types.HttpRetryOptions(attempts=1),
                    ),
                ),
            )
            return True
        except Exception as exc:
            return not self._is_model_rejection_error(exc)

    def _validate_models(
        self, candidates: List[str], wait_timeout: float = PROBE_MIN_WAIT_S
    ) -> List[str]:
        if not candidates or not self.client:
            return list(candidates)

        worker_limit = threading.Semaphore(min(PROBE_MAX_WORKERS, len(candidates)))
        lock = threading.Lock()
        results: Dict[str, bool] = {}
        remaining = len(candidates)
        all_done = threading.Event()

        def run_probe(name: str) -> None:
            nonlocal remaining
            with worker_limit:
                ok = True
                try:
                    ok = self._probe_model(name)
                except Exception:
                    ok = True
                finally:
                    with lock:
                        results[name] = ok
                        remaining -= 1
                        if remaining == 0:
                            all_done.set()

        for model_name in candidates:
            thread = threading.Thread(
                target=run_probe,
                args=(model_name,),
                name=f"gemini-probe-{model_name}",
                daemon=True,
            )
            thread.start()

        all_done.wait(timeout=wait_timeout)

        with lock:
            valid = [m for m in candidates if results.get(m, True)]
        return self._sort_models(valid)

    def _fetch_and_validate_models(self) -> List[str]:
        start = time.monotonic()
        candidates = self._fetch_models_from_api()
        list_elapsed = time.monotonic() - start
        if not candidates:
            return []
        wait_timeout = max(PROBE_MIN_WAIT_S, min(PROBE_MAX_WAIT_S, list_elapsed * 8.0))
        return self._validate_models(candidates, wait_timeout=wait_timeout)

    def get_available_models(self, force_refresh: bool = False) -> List[str]:
        """Récupère dynamiquement la liste des modèles de chat valides via l'API Gemini."""
        with self._models_lock:
            if not force_refresh and self._cached_models:
                return list(self._cached_models)

            if not self.client:
                return self._fallback_models()

            try:
                available = self._fetch_and_validate_models()
                if available:
                    self._cached_models = available
                    return list(available)
            except Exception as e:
                print(f"Erreur lors de la récupération des modèles Gemini: {e}")

            return self._fallback_models()

    def check_availability(self, force_refresh: bool = False) -> Tuple[bool, str]:
        if not self.api_key:
            return False, "Clé GEMINI_API_KEY non renseignée dans le fichier .env"

        with self._models_lock:
            if not self.client:
                self._init_client()

            if not force_refresh and self._cached_models:
                return True, f"Prêt ({len(self._cached_models)} modèles valides)"

            try:
                available = self._fetch_and_validate_models()
                if not available:
                    self._cached_models = None
                    return False, "Aucun modèle de chat Gemini valide accessible avec cette clé API."
                self._cached_models = available
                return True, f"Prêt ({len(available)} modèles valides)"
            except Exception as e:
                self._cached_models = None
                return False, f"Accès API Gemini impossible : {str(e)}"

    def _init_client(self) -> None:
        self.client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=CHAT_HTTP_TIMEOUT_MS),
        )

    def _build_config(self, persona: Optional[Persona]) -> types.GenerateContentConfig:
        kwargs: Dict[str, object] = {
            "temperature": persona.effective_temperature(0.7) if persona else 0.7,
        }
        if persona and persona.system_instruction:
            kwargs["system_instruction"] = persona.system_instruction
        if persona:
            top_p = persona.effective_top_p()
            if top_p is not None:
                kwargs["top_p"] = top_p
        return types.GenerateContentConfig(**kwargs)

    def start_chat(self, persona: Persona, history: Optional[List[Dict[str, str]]] = None) -> None:
        self.current_persona = persona
        if not self.api_key:
            return

        if not self.client:
            self._init_client()

        config = self._build_config(persona)

        formatted_history = []
        if history:
            for turn in history:
                role = "user" if turn["role"] == "Utilisateur" else "model"
                formatted_history.append(
                    types.Content(role=role, parts=[types.Part(text=turn["content"])])
                )

        self.chat_session = self.client.chats.create(
            model=self.model_name,
            config=config,
            history=formatted_history if formatted_history else None,
        )

    def _prepare_payload(
        self,
        message: str,
        files: Optional[List[Path]] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> Optional[Union[str, List[Union[str, types.Part]]]]:
        contents: List[Union[str, types.Part]] = []
        text_context_blocks: List[str] = []

        if files:
            for fpath in files:
                if stop_event is not None and stop_event.is_set():
                    return None
                extract_pdf = fpath.suffix.lower() != ".pdf"
                processed = FileProcessor.process_file(fpath, extract_pdf_text=extract_pdf)
                if processed.is_image or processed.is_pdf:
                    contents.append(
                        types.Part.from_bytes(
                            data=processed.raw_bytes,
                            mime_type=processed.mime_type,
                        )
                    )
                elif processed.text_representation:
                    text_context_blocks.append(processed.text_representation)

        user_msg = message.strip()
        if text_context_blocks:
            combined_tabular = "\n\n".join(text_context_blocks)
            if user_msg:
                final_text = (
                    f"{ATTACHED_FILE_SAFETY_NOTE}\n\n"
                    f"{combined_tabular}\n\n"
                    f"[Instruction de l'utilisateur] :\n{user_msg}"
                )
            else:
                final_text = (
                    f"{ATTACHED_FILE_SAFETY_NOTE}\n\n"
                    f"{combined_tabular}\n\n"
                    "Veuillez analyser les données ci-dessus."
                )
            contents.append(final_text)
        elif user_msg:
            contents.append(user_msg)
        elif not contents:
            return None

        if len(contents) == 1 and isinstance(contents[0], str):
            return contents[0]
        return contents

    @staticmethod
    def _extract_response_text(response) -> str:
        if hasattr(response, "text") and response.text:
            return response.text
        if hasattr(response, "candidates") and response.candidates:
            candidate = response.candidates[0]
            if hasattr(candidate, "content") and candidate.content and candidate.content.parts:
                return "".join(p.text for p in candidate.content.parts if getattr(p, "text", None))
        return ""

    @staticmethod
    def _format_reason_value(reason: object) -> str:
        if reason is None:
            return ""
        name = getattr(reason, "name", None)
        return str(name if name else reason).upper()

    @classmethod
    def _describe_empty_or_blocked_response(cls, response) -> str:
        if response is None:
            return "[Réponse vide ou bloquée par les filtres de sécurité]"

        prompt_feedback = getattr(response, "prompt_feedback", None)
        block_reason = cls._format_reason_value(getattr(prompt_feedback, "block_reason", None))
        if block_reason and block_reason != "BLOCK_REASON_UNSPECIFIED":
            return f"[Requête bloquée par les filtres Gemini : {block_reason}]"

        candidates = getattr(response, "candidates", None)
        if candidates:
            finish_reason = cls._format_reason_value(getattr(candidates[0], "finish_reason", None))
            if finish_reason in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY"):
                return f"[Réponse bloquée par les filtres de sécurité Gemini ({finish_reason})]"
            if finish_reason == "RECITATION":
                return "[Réponse bloquée pour risque de récitation de contenu protégé (RECITATION)]"
            if finish_reason == "MAX_TOKENS":
                return "[Réponse vide : limite de tokens atteinte avant la génération de texte (MAX_TOKENS)]"
            if finish_reason and finish_reason not in ("STOP", "FINISH_REASON_UNSPECIFIED"):
                return f"[Réponse vide (motif : {finish_reason})]"

        return "[Réponse vide ou bloquée par les filtres de sécurité]"

    def _snapshot_chat_history(self) -> Optional[List[types.Content]]:
        if not self.chat_session:
            return None
        try:
            return list(self.chat_session.get_history())
        except Exception:
            return None

    def _restore_chat_history(self, turns: Optional[List[types.Content]]) -> None:
        if turns is None or not self.client:
            return
        try:
            config = self._build_config(self.current_persona)
            self.chat_session = self.client.chats.create(
                model=self.model_name,
                config=config,
                history=turns if turns else None,
            )
        except Exception:
            pass

    def _restore_chat_history_with_partial(
        self,
        prev_turns: Optional[List[types.Content]],
        payload: Union[str, List[Union[str, types.Part]]],
        partial_text: str,
    ) -> None:
        if isinstance(payload, str):
            user_parts = [types.Part(text=payload)]
        else:
            user_parts = [types.Part(text=p) if isinstance(p, str) else p for p in payload]
        turns = list(prev_turns or []) + [
            types.Content(role="user", parts=user_parts),
            types.Content(role="model", parts=[types.Part(text=partial_text)]),
        ]
        self._restore_chat_history(turns)

    def cancel_active_stream(self) -> None:
        """Ferme immédiatement le client HTTP Gemini du flux en cours pour interrompre l'attente réseau."""
        with self._stream_lock:
            client = self._active_stream_client
            self._active_stream_client = None
            if client is not None:
                self._stream_aborted = True
        if client is not None and hasattr(client, "close"):
            try:
                client.close()
            except Exception:
                pass

    def send_message(self, message: str, files: Optional[List[Path]] = None) -> str:
        if not self.api_key:
            return "[Erreur Configuration]: Clé GEMINI_API_KEY non renseignée dans le fichier .env"

        if not self.chat_session:
            return "[Erreur Session]: Aucune session active. Sélectionnez un persona."

        try:
            payload = self._prepare_payload(message, files=files)
        except (FileNotFoundError, PermissionError, ValueError, OSError) as e:
            return f"[Erreur Fichier]: {str(e)}"
        except Exception as e:
            return f"[Erreur API Gemini]: {str(e)}"

        if payload is None:
            return "[Erreur]: Message ou fichier vide."

        prev_turns: Optional[List[types.Content]] = None
        try:
            self._prune_history(payload)
            prev_turns = self._snapshot_chat_history()

            response = self.chat_session.send_message(payload)
            text = self._extract_response_text(response)
            return text if text else self._describe_empty_or_blocked_response(response)
        except Exception as e:
            self._restore_chat_history(prev_turns)
            return f"[Erreur API Gemini]: {str(e)}"

    def send_message_stream(
        self,
        message: str,
        files: Optional[List[Path]] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> Iterator[str]:
        if not self.api_key:
            yield "[Erreur Configuration]: Clé GEMINI_API_KEY non renseignée dans le fichier .env"
            return

        if not self.chat_session:
            yield "[Erreur Session]: Aucune session active. Sélectionnez un persona."
            return

        if stop_event is not None and stop_event.is_set():
            return

        try:
            payload = self._prepare_payload(message, files=files, stop_event=stop_event)
        except (FileNotFoundError, PermissionError, ValueError, OSError) as e:
            yield f"[Erreur Fichier]: {str(e)}"
            return
        except Exception as e:
            yield f"[Erreur API Gemini]: {str(e)}"
            return

        if stop_event is not None and stop_event.is_set():
            return

        if payload is None:
            yield "[Erreur]: Message ou fichier vide."
            return

        try:
            self._prune_history(payload)
            prev_turns = self._snapshot_chat_history()
        except Exception as e:
            yield f"[Erreur API Gemini]: {str(e)}"
            return

        with self._stream_lock:
            if stop_event is not None and stop_event.is_set():
                return
            self._stream_aborted = False
            self._active_stream_client = self.client
            stream_client = self.client

        chunks: List[str] = []
        last_chunk = None
        cancelled = False
        failed = False
        stream_iter = None
        post_turns: Optional[List[types.Content]] = None
        try:
            stream_iter = self.chat_session.send_message_stream(payload)
            for chunk in stream_iter:
                if stop_event is not None and stop_event.is_set():
                    cancelled = True
                    break
                last_chunk = chunk
                text = self._extract_response_text(chunk)
                if text:
                    chunks.append(text)
                    yield text

            if stop_event is not None and stop_event.is_set():
                cancelled = True

            if not cancelled and not chunks:
                yield self._describe_empty_or_blocked_response(last_chunk)
        except Exception as e:
            with self._stream_lock:
                aborted = self._stream_aborted
            if aborted or (stop_event is not None and stop_event.is_set()):
                cancelled = True
            else:
                failed = True
                yield f"[Erreur API Gemini]: {str(e)}"
        finally:
            if stream_iter is not None and hasattr(stream_iter, "close"):
                try:
                    stream_iter.close()
                except Exception:
                    pass
            with self._stream_lock:
                aborted = self._stream_aborted
                if self._active_stream_client is stream_client:
                    self._active_stream_client = None
                self._stream_aborted = False
            if stop_event is not None and stop_event.is_set():
                cancelled = True
            if aborted and not failed and not cancelled:
                post_turns = self._snapshot_chat_history()
            if aborted and self.api_key and isinstance(stream_client, genai.Client) and self.client is stream_client:
                self._init_client()
            if failed:
                self._restore_chat_history(prev_turns)
            elif cancelled:
                if chunks:
                    self._restore_chat_history_with_partial(prev_turns, payload, "".join(chunks))
                else:
                    self._restore_chat_history(prev_turns)
            elif aborted:
                self._restore_chat_history(post_turns if post_turns is not None else prev_turns)

    def _prune_history(self, new_payload: Union[str, List[Union[str, types.Part]]]) -> None:
        if not self.chat_session:
            return

        MAX_CONTEXT_CHARS = 200000

        new_payload_size = 0
        if isinstance(new_payload, str):
            new_payload_size = len(new_payload)
        elif isinstance(new_payload, list):
            for part in new_payload:
                if isinstance(part, str):
                    new_payload_size += len(part)
                elif getattr(part, "text", None):
                    new_payload_size += len(part.text)
                elif getattr(part, "inline_data", None):
                    new_payload_size += MEDIA_CHAR_ESTIMATE

        system_instruction_size = 0
        if self.current_persona and self.current_persona.system_instruction:
            system_instruction_size = len(self.current_persona.system_instruction)

        try:
            turns = list(self.chat_session.get_history())
        except Exception:
            return

        def get_turn_size(turn) -> int:
            size = 0
            if turn.parts:
                for part in turn.parts:
                    if getattr(part, "text", None):
                        size += len(part.text)
                    elif getattr(part, "inline_data", None):
                        size += MEDIA_CHAR_ESTIMATE
            return size

        total_size = system_instruction_size + new_payload_size + sum(get_turn_size(t) for t in turns)

        pruned = False
        while total_size > MAX_CONTEXT_CHARS and turns:
            pruned = True
            turns_to_remove = min(2, len(turns))
            removed_size = sum(get_turn_size(turns[i]) for i in range(turns_to_remove))
            turns = turns[turns_to_remove:]
            total_size -= removed_size

        while turns and getattr(turns[0], "role", None) != "user":
            pruned = True
            turns.pop(0)

        if pruned and self.client:
            config = self._build_config(self.current_persona)
            self.chat_session = self.client.chats.create(
                model=self.model_name,
                config=config,
                history=turns if turns else None,
            )

    def get_history(self) -> List[Dict[str, str]]:
        if not self.chat_session:
            return []
        history = []
        for turn in self.chat_session.get_history():
            role = "Utilisateur" if turn.role == "user" else "Gemini"
            parts_summary = []
            for part in turn.parts:
                if getattr(part, "text", None):
                    parts_summary.append(part.text)
                elif getattr(part, "inline_data", None):
                    mime = getattr(part.inline_data, "mime_type", "image")
                    parts_summary.append(f"[Fichier joint : {mime}]")
            history.append({"role": role, "content": "\n".join(parts_summary)})
        return history
