from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Dict
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Persona:
    key: str
    name: str
    description: str
    system_instruction: str


@dataclass
class AppConfig:
    api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip()
    )
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    )
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
    )
    ollama_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3").strip()
    )
    default_provider: str = field(
        default_factory=lambda: os.getenv("DEFAULT_PROVIDER", "gemini").strip().lower()
    )
    config_dir: Path = field(default_factory=lambda: Path("config"))
    personas_path: Path = field(init=False)

    def __post_init__(self) -> None:
        self.personas_path = self.config_dir / "personas.json"

    def load_personas(self) -> Dict[str, Persona]:
        if not self.personas_path.exists():
            raise FileNotFoundError(
                f"Fichier de personas introuvable: {self.personas_path}"
            )

        with open(self.personas_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return {
            key: Persona(
                key=key,
                name=val.get("name", key),
                description=val.get("description", ""),
                system_instruction=val.get("system_instruction", ""),
            )
            for key, val in data.items()
        }

    def save_personas(self, personas: Dict[str, Persona]) -> None:
        """Sauvegarde le dictionnaire de personas dans le fichier JSON."""
        data = {
            key: {
                "name": p.name,
                "description": p.description,
                "system_instruction": p.system_instruction,
            }
            for key, p in personas.items()
        }
        with open(self.personas_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)