from typing import Dict, List, Optional, Tuple
import requests
from src.base_client import BaseLLMService
from src.config import Persona


class OllamaService(BaseLLMService):
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model_name: str = "llama3",
    ) -> None:
        super().__init__(model_name=model_name)
        self.base_url = base_url.rstrip("/")
        self.messages: List[Dict[str, str]] = []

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

    def start_chat(self, persona: Persona) -> None:
        self.current_persona = persona
        self.messages = []
        if persona.system_instruction:
            self.messages.append(
                {"role": "system", "content": persona.system_instruction}
            )

    def send_message(self, message: str) -> str:
        if not self.current_persona:
            return "[Erreur Session]: Aucun persona sélectionné."

        # Ajouter le message utilisateur à l'historique
        self.messages.append({"role": "user", "content": message})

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

    def get_history(self) -> List[Dict[str, str]]:
        history = []
        for msg in self.messages:
            if msg["role"] == "system":
                continue
            role = "Utilisateur" if msg["role"] == "user" else "Ollama"
            history.append({"role": role, "content": msg["content"]})
        return history
