from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from src.config import Persona


class BaseLLMService(ABC):
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.current_persona: Optional[Persona] = None

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Nom lisible du fournisseur (ex: Gemini, Ollama)."""
        pass

    @abstractmethod
    def check_availability(self) -> Tuple[bool, str]:
        """Vérifie si le service est prêt à l'emploi (clé API, serveur joignable, etc.)."""
        pass

    @abstractmethod
    def start_chat(self, persona: Persona, history: Optional[List[Dict[str, str]]] = None) -> None:
        """Démarre ou réinitialise une session de chat avec un persona spécifique et un historique optionnel."""
        pass

    @abstractmethod
    def send_message(self, message: str, files: Optional[List[Path]] = None) -> str:
        """Envoie un message (avec d'éventuels fichiers attachés) et retourne la réponse texte du modèle."""
        pass

    @abstractmethod
    def get_history(self) -> List[Dict[str, str]]:
        """Retourne l'historique de la session sous forme de liste de messages {role, content}."""
        pass

    def get_available_models(self) -> List[str]:
        """Retourne la liste des modèles disponibles s'ils peuvent être interrogés."""
        return [self.model_name]

    def set_model(self, model_name: str) -> None:
        """Change le modèle en cours d'utilisation."""
        self.model_name = model_name
        if self.current_persona:
            # Note: This will call start_chat without history if not handled in main.py
            # but we should preserve it if we can.
            self.start_chat(self.current_persona)
