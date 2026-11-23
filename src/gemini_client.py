from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union
from google import genai
from google.genai import types
from src.base_client import BaseLLMService
from src.config import Persona
from src.file_processor import FileProcessor

DEFAULT_GEMINI_FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
]
MEDIA_CHAR_ESTIMATE = 2000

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
    def __init__(self, api_key: str, model_name: str = "gemini-2.5-flash") -> None:
        super().__init__(model_name=model_name)
        self.api_key = api_key
        self.client: Optional[genai.Client] = None
        self.chat_session = None
        self._cached_models: Optional[List[str]] = None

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

    def get_available_models(self, force_refresh: bool = False) -> List[str]:
        """Récupère dynamiquement la liste des modèles de chat disponibles via l'API Gemini."""
        if not force_refresh and self._cached_models:
            return list(self._cached_models)

        if not self.client:
            return self._fallback_models()

        try:
            available = self._fetch_models_from_api()
            if available:
                self._cached_models = available
                return list(available)
        except Exception as e:
            print(f"Erreur lors de la récupération des modèles Gemini: {e}")

        return self._fallback_models()

    def check_availability(self) -> Tuple[bool, str]:
        if not self.api_key:
            return False, "Clé GEMINI_API_KEY non renseignée dans le fichier .env"

        if not self.client:
            self._init_client()

        try:
            available = self._fetch_models_from_api()
            if not available:
                self._cached_models = None
                return False, "Aucun modèle de chat Gemini accessible avec cette clé API."
            self._cached_models = available
            return True, f"Prêt ({len(available)} modèles disponibles)"
        except Exception as e:
            self._cached_models = None
            return False, f"Accès API Gemini impossible : {str(e)}"

    def _init_client(self) -> None:
        self.client = genai.Client(api_key=self.api_key)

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
        self, message: str, files: Optional[List[Path]] = None
    ) -> Optional[Union[str, List[Union[str, types.Part]]]]:
        contents: List[Union[str, types.Part]] = []
        text_context_blocks: List[str] = []

        if files:
            for fpath in files:
                processed = FileProcessor.process_file(fpath)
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
                final_text = f"{combined_tabular}\n\n[Instruction de l'utilisateur] :\n{user_msg}"
            else:
                final_text = f"{combined_tabular}\n\nVeuillez analyser les données ci-dessus."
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

    def send_message(self, message: str, files: Optional[List[Path]] = None) -> str:
        if not self.api_key:
            return "[Erreur Configuration]: Clé GEMINI_API_KEY non renseignée dans le fichier .env"

        if not self.chat_session:
            return "[Erreur Session]: Aucune session active. Sélectionnez un persona."

        try:
            payload = self._prepare_payload(message, files=files)
            if payload is None:
                return "[Erreur]: Message ou fichier vide."

            self._prune_history(payload)

            response = self.chat_session.send_message(payload)
            text = self._extract_response_text(response)
            return text if text else "[Réponse vide ou bloquée par les filtres de sécurité]"
        except Exception as e:
            return f"[Erreur API Gemini]: {str(e)}"

    def send_message_stream(self, message: str, files: Optional[List[Path]] = None) -> Iterator[str]:
        if not self.api_key:
            yield "[Erreur Configuration]: Clé GEMINI_API_KEY non renseignée dans le fichier .env"
            return

        if not self.chat_session:
            yield "[Erreur Session]: Aucune session active. Sélectionnez un persona."
            return

        try:
            payload = self._prepare_payload(message, files=files)
            if payload is None:
                yield "[Erreur]: Message ou fichier vide."
                return

            self._prune_history(payload)

            yielded_any = False
            for chunk in self.chat_session.send_message_stream(payload):
                text = self._extract_response_text(chunk)
                if text:
                    yielded_any = True
                    yield text

            if not yielded_any:
                yield "[Réponse vide ou bloquée par les filtres de sécurité]"
        except Exception as e:
            yield f"[Erreur API Gemini]: {str(e)}"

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

        if pruned and self.client:
            config = self._build_config(self.current_persona)
            self.chat_session = self.client.chats.create(
                model=self.model_name,
                config=config,
                history=turns,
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
