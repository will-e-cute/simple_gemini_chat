from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from google import genai
from google.genai import types
from src.base_client import BaseLLMService
from src.config import Persona
from src.file_processor import FileProcessor


class GeminiService(BaseLLMService):
    def __init__(self, api_key: str, model_name: str = "gemini-2.5-flash") -> None:
        super().__init__(model_name=model_name)
        self.api_key = api_key
        self.client: Optional[genai.Client] = None
        self.chat_session = None

        if self.api_key:
            self._init_client()

    @property
    def provider_name(self) -> str:
        return f"Gemini ({self.model_name})"

    def get_available_models(self) -> List[str]:
        return [
            "gemini-3.5-flash",
            "gemini-3.0-flash",
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "gemini-2.0-flash",
        ]

    def check_availability(self) -> Tuple[bool, str]:
        if not self.api_key:
            return False, "Clé GEMINI_API_KEY non renseignée dans le fichier .env"
        return True, "Prêt"

    def _init_client(self) -> None:
        self.client = genai.Client(api_key=self.api_key)

    def start_chat(self, persona: Persona) -> None:
        self.current_persona = persona
        if not self.api_key:
            return

        if not self.client:
            self._init_client()

        config = types.GenerateContentConfig(
            system_instruction=persona.system_instruction,
            temperature=0.7,
        )
        self.chat_session = self.client.chats.create(
            model=self.model_name, config=config
        )

    def send_message(self, message: str, files: Optional[List[Path]] = None) -> str:
        if not self.api_key:
            return "[Erreur Configuration]: Clé GEMINI_API_KEY non renseignée dans le fichier .env"

        if not self.chat_session:
            return "[Erreur Session]: Aucune session active. Sélectionnez un persona."

        try:
            contents: List[Union[str, types.Part]] = []
            text_context_blocks: List[str] = []

            if files:
                for fpath in files:
                    processed = FileProcessor.process_file(fpath)
                    if processed.is_image:
                        contents.append(
                            types.Part.from_bytes(
                                data=processed.raw_bytes,
                                mime_type=processed.mime_type,
                            )
                        )
                    elif processed.text_representation:
                        text_context_blocks.append(processed.text_representation)

            # Construire le message textuel final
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
                return "[Erreur]: Message ou fichier vide."

            if len(contents) == 1 and isinstance(contents[0], str):
                payload = contents[0]
            else:
                payload = contents

            self._prune_history(payload)

            response = self.chat_session.send_message(payload)
            return response.text or ""
        except Exception as e:
            return f"[Erreur API Gemini]: {str(e)}"

    def _prune_history(self, new_payload: Union[str, List[Union[str, types.Part]]]) -> None:
        if not self.chat_session:
            return

        MAX_CONTEXT_CHARS = 32000

        # Calculate size of the new payload
        new_payload_size = 0
        if isinstance(new_payload, str):
            new_payload_size = len(new_payload)
        elif isinstance(new_payload, list):
            for part in new_payload:
                if isinstance(part, str):
                    new_payload_size += len(part)
                elif hasattr(part, "text") and part.text:
                    new_payload_size += len(part.text)
                elif hasattr(part, "inline_data") and part.inline_data:
                    new_payload_size += len(part.inline_data.data) if part.inline_data.data else 0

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
                    elif getattr(part, "inline_data", None) and part.inline_data.data:
                        size += len(part.inline_data.data)
            return size

        total_size = system_instruction_size + new_payload_size + sum(get_turn_size(t) for t in turns)

        pruned = False
        while total_size > MAX_CONTEXT_CHARS and turns:
            pruned = True
            turns_to_remove = min(2, len(turns))
            removed_size = sum(get_turn_size(turns[i]) for i in range(turns_to_remove))
            turns = turns[turns_to_remove:]
            total_size -= removed_size

        if pruned:
            config = types.GenerateContentConfig(
                system_instruction=self.current_persona.system_instruction if self.current_persona else None,
                temperature=0.7,
            )
            self.chat_session = self.client.chats.create(
                model=self.model_name,
                config=config,
                history=turns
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
