import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple
import requests
from src.base_client import BaseLLMService
from src.config import Persona
from src.file_processor import FileProcessor

IMAGE_CHAR_ESTIMATE = 2000


class OllamaService(BaseLLMService):
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model_name: str = "llama3",
    ) -> None:
        super().__init__(model_name=model_name)
        self.base_url = base_url.rstrip("/")
        self.messages: List[Dict[str, Any]] = []

    @property
    def provider_name(self) -> str:
        return f"Ollama ({self.model_name})"

    def get_available_models(self) -> List[str]:
        """Récupère dynamiquement la liste des modèles installés dans Ollama."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=2.0)
            if resp.status_code == 200:
                data = resp.json()
                models = []
                for m in data.get("models", []):
                    name = m.get("name", "")
                    caps = m.get("capabilities", [])
                    family = m.get("details", {}).get("family", "").lower()
                    if caps == ["embedding"] or "rerank" in name.lower() or family == "bert":
                        continue
                    if name:
                        models.append(name)
                if models:
                    return models
        except Exception:
            pass
        return [self.model_name]

    def check_availability(self) -> Tuple[bool, str]:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=2.0)
            if resp.status_code == 200:
                data = resp.json()
                models = [m.get("name", "") for m in data.get("models", [])]
                model_found = any(
                    self.model_name == m or self.model_name == m.split(":")[0]
                    for m in models
                )
                if not model_found and models:
                    return (
                        True,
                        f"Ollama connecté (Note: '{self.model_name}' non trouvé dans {models})",
                    )
                return True, "Prêt"
            return False, f"Ollama a répondu avec le statut {resp.status_code}"
        except requests.exceptions.RequestException:
            return (
                False,
                f"Serveur Ollama non joignable sur {self.base_url} (lancez l'application Ollama)",
            )

    def start_chat(self, persona: Persona, history: Optional[List[Dict[str, str]]] = None) -> None:
        self.current_persona = persona
        self.messages = []

        if persona.system_instruction:
            self.messages.append(
                {"role": "system", "content": persona.system_instruction}
            )

        if history:
            for turn in history:
                role = "user" if turn["role"] == "Utilisateur" else "assistant"
                self.messages.append({"role": role, "content": turn["content"]})

    def _build_options(self) -> Dict[str, Any]:
        options: Dict[str, Any] = {
            "temperature": self.current_persona.effective_temperature(0.7)
            if self.current_persona
            else 0.7,
        }
        if self.current_persona:
            top_p = self.current_persona.effective_top_p()
            if top_p is not None:
                options["top_p"] = top_p
        return options

    def _prepare_user_payload(
        self, message: str, files: Optional[List[Path]] = None
    ) -> Optional[Dict[str, Any]]:
        images_b64: List[str] = []
        text_context_blocks: List[str] = []

        if files:
            for fpath in files:
                processed = FileProcessor.process_file(fpath)
                if processed.is_image:
                    images_b64.append(processed.base64_str)
                elif processed.text_representation:
                    text_context_blocks.append(processed.text_representation)

        user_text = message.strip()
        if text_context_blocks:
            combined_context = "\n\n".join(text_context_blocks)
            if user_text:
                final_content = f"{combined_context}\n\n[Instruction de l'utilisateur] :\n{user_text}"
            else:
                final_content = f"{combined_context}\n\nVeuillez analyser les données ci-dessus."
        elif user_text:
            final_content = user_text
        elif images_b64:
            final_content = "Veuillez analyser cette/ces image(s)."
        else:
            return None

        user_payload: Dict[str, Any] = {"role": "user", "content": final_content}
        if images_b64:
            user_payload["images"] = images_b64
        return user_payload

    def _rollback_last_user_message(self) -> None:
        if self.messages and self.messages[-1]["role"] == "user":
            self.messages.pop()

    def send_message(self, message: str, files: Optional[List[Path]] = None) -> str:
        if not self.current_persona:
            return "[Erreur Session]: Aucun persona sélectionné."

        user_payload = self._prepare_user_payload(message, files=files)
        if user_payload is None:
            return "[Erreur]: Message ou fichier vide."

        self.messages.append(user_payload)
        self._prune_history()

        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model_name,
            "messages": self.messages,
            "stream": False,
            "options": self._build_options(),
        }

        try:
            response = requests.post(url, json=payload, timeout=120.0)
            response.raise_for_status()
            data = response.json()
            assistant_message = data.get("message", {}).get("content", "")

            self.messages.append({"role": "assistant", "content": assistant_message})
            return assistant_message
        except requests.exceptions.ConnectionError:
            self._rollback_last_user_message()
            return f"[Erreur Ollama]: Impossible de joindre {self.base_url}. Vérifiez qu'Ollama est en cours d'exécution."
        except requests.exceptions.Timeout:
            self._rollback_last_user_message()
            return "[Erreur Ollama]: Le modèle a mis trop de temps à répondre (Timeout)."
        except Exception as e:
            self._rollback_last_user_message()
            return f"[Erreur Ollama]: {str(e)}"

    def send_message_stream(self, message: str, files: Optional[List[Path]] = None) -> Iterator[str]:
        if not self.current_persona:
            yield "[Erreur Session]: Aucun persona sélectionné."
            return

        user_payload = self._prepare_user_payload(message, files=files)
        if user_payload is None:
            yield "[Erreur]: Message ou fichier vide."
            return

        self.messages.append(user_payload)
        self._prune_history()

        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model_name,
            "messages": self.messages,
            "stream": True,
            "options": self._build_options(),
        }

        chunks: List[str] = []
        try:
            with requests.post(url, json=payload, timeout=120.0, stream=True) as response:
                response.raise_for_status()
                for line in response.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    data = json.loads(line)
                    content = data.get("message", {}).get("content", "")
                    if content:
                        chunks.append(content)
                        yield content

            full_response = "".join(chunks)
            self.messages.append({"role": "assistant", "content": full_response})
        except requests.exceptions.ConnectionError:
            self._rollback_last_user_message()
            yield f"[Erreur Ollama]: Impossible de joindre {self.base_url}. Vérifiez qu'Ollama est en cours d'exécution."
        except requests.exceptions.Timeout:
            self._rollback_last_user_message()
            yield "[Erreur Ollama]: Le modèle a mis trop de temps à répondre (Timeout)."
        except Exception as e:
            self._rollback_last_user_message()
            yield f"[Erreur Ollama]: {str(e)}"

    def _prune_history(self) -> None:
        MAX_CONTEXT_CHARS = 32000

        def get_total_size() -> int:
            size = 0
            for msg in self.messages:
                if "content" in msg and msg["content"]:
                    size += len(msg["content"])
                if "images" in msg and msg["images"]:
                    size += len(msg["images"]) * IMAGE_CHAR_ESTIMATE
            return size

        while get_total_size() > MAX_CONTEXT_CHARS:
            start_idx = 1 if (self.messages and self.messages[0]["role"] == "system") else 0

            # Ne jamais supprimer le dernier message (le message utilisateur courant)
            removable_count = len(self.messages) - start_idx - 1
            if removable_count <= 0:
                break

            remove_count = min(2, removable_count)
            for _ in range(remove_count):
                self.messages.pop(start_idx)

    def get_history(self) -> List[Dict[str, str]]:
        history = []
        for msg in self.messages:
            if msg["role"] == "system":
                continue
            role = "Utilisateur" if msg["role"] == "user" else "Ollama"
            history.append({"role": role, "content": msg["content"]})
        return history
