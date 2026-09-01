from pathlib import Path
from typing import Dict, List, Optional, Tuple
import requests
from src.base_client import BaseLLMService
from src.config import Persona
from src.file_processor import FileProcessor


class OllamaService(BaseLLMService):
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model_name: str = "llama3",
    ) -> None:
        super().__init__(model_name=model_name)
        self.base_url = base_url.rstrip("/")
        self.messages: List[Dict[str, any]] = []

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
                    # Ignorer les modèles d'embedding ou de reranking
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
                # Vérifier si le modèle demandé est disponible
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

    def send_message(self, message: str, files: Optional[List[Path]] = None) -> str:
        if not self.current_persona:
            return "[Erreur Session]: Aucun persona sélectionné."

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
            combined_tabular = "\n\n".join(text_context_blocks)
            if user_text:
                final_content = f"{combined_tabular}\n\n[Instruction de l'utilisateur] :\n{user_text}"
            else:
                final_content = f"{combined_tabular}\n\nVeuillez analyser les données ci-dessus."
        elif user_text:
            final_content = user_text
        elif images_b64:
            final_content = "Veuillez analyser cette/ces image(s)."
        else:
            return "[Erreur]: Message ou fichier vide."

        user_payload: Dict[str, any] = {"role": "user", "content": final_content}
        if images_b64:
            user_payload["images"] = images_b64

        # Ajouter le message utilisateur à l'historique
        self.messages.append(user_payload)
        self._prune_history()

        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model_name,
            "messages": self.messages,
            "stream": False,
            "options": {
                "temperature": 0.7,
            },
        }

        try:
            response = requests.post(url, json=payload, timeout=120.0)
            response.raise_for_status()
            data = response.json()
            assistant_message = data.get("message", {}).get("content", "")

            # Sauvegarder la réponse de l'assistant dans l'historique
            self.messages.append({"role": "assistant", "content": assistant_message})
            return assistant_message
        except requests.exceptions.ConnectionError:
            # Retirer le dernier message utilisateur en cas d'échec
            if self.messages and self.messages[-1]["role"] == "user":
                self.messages.pop()
            return f"[Erreur Ollama]: Impossible de joindre {self.base_url}. Vérifiez qu'Ollama est en cours d'exécution."
        except requests.exceptions.Timeout:
            if self.messages and self.messages[-1]["role"] == "user":
                self.messages.pop()
            return "[Erreur Ollama]: Le modèle a mis trop de temps à répondre (Timeout)."
        except Exception as e:
            if self.messages and self.messages[-1]["role"] == "user":
                self.messages.pop()
            return f"[Erreur Ollama]: {str(e)}"

    def _prune_history(self) -> None:
        MAX_CONTEXT_CHARS = 32000

        def get_total_size() -> int:
            size = 0
            for msg in self.messages:
                if "content" in msg and msg["content"]:
                    size += len(msg["content"])
                if "images" in msg and msg["images"]:
                    for img in msg["images"]:
                        size += len(img)
            return size

        while get_total_size() > MAX_CONTEXT_CHARS:
            start_idx = 0
            if self.messages and self.messages[0]["role"] == "system":
                start_idx = 1

            if len(self.messages) - start_idx <= 0:
                break

            remove_count = min(2, len(self.messages) - start_idx)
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
