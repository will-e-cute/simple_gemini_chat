from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import sys
from typing import Dict, Optional
from dotenv import load_dotenv

if getattr(sys, "frozen", False):
    PROJECT_ROOT = Path(sys.executable).resolve().parent
    BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", PROJECT_ROOT))
else:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    BUNDLE_DIR = PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env")

_TEMP_RE = re.compile(r"^\s*TEMPERATURE\s*:\s*([0-9]*\.?[0-9]+)\s*$", re.IGNORECASE | re.MULTILINE)
_TOP_P_RE = re.compile(r"^\s*TOP_P\s*:\s*([0-9]*\.?[0-9]+)\s*$", re.IGNORECASE | re.MULTILINE)


@dataclass
class Persona:
    key: str
    name: str
    description: str
    system_instruction: str
    temperature: Optional[float] = None
    top_p: Optional[float] = None

    def effective_temperature(self, default: float = 0.7) -> float:
        """Retourne la température configurée (champ explicite, directive dans le prompt, ou défaut)."""
        if self.temperature is not None:
            return float(self.temperature)
        match = _TEMP_RE.search(self.system_instruction or "")
        if match:
            try:
                return max(0.0, min(2.0, float(match.group(1))))
            except ValueError:
                pass
        return default

    def effective_top_p(self) -> Optional[float]:
        """Retourne top_p configuré (champ explicite, directive dans le prompt, ou None)."""
        if self.top_p is not None:
            return float(self.top_p)
        match = _TOP_P_RE.search(self.system_instruction or "")
        if match:
            try:
                return max(0.0, min(1.0, float(match.group(1))))
            except ValueError:
                pass
        return None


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
    config_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "config")
    personas_path: Path = field(init=False)

    def __post_init__(self) -> None:
        self.personas_path = self.config_dir / "personas.json"

    def load_personas(self) -> Dict[str, Persona]:
        source_path = self.personas_path
        if not source_path.exists():
            example_path = self.config_dir / "personas.example.json"
            bundled_example = BUNDLE_DIR / "config" / "personas.example.json"
            if example_path.exists():
                source_path = example_path
            elif getattr(sys, "frozen", False) and bundled_example.exists():
                source_path = bundled_example
            else:
                raise FileNotFoundError(
                    f"Fichier de personas introuvable: {self.personas_path}"
                )

        with open(source_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        personas: Dict[str, Persona] = {}
        for key, val in data.items():
            temp = val.get("temperature")
            top_p = val.get("top_p")
            personas[key] = Persona(
                key=key,
                name=val.get("name", key),
                description=val.get("description", ""),
                system_instruction=val.get("system_instruction", ""),
                temperature=float(temp) if temp is not None else None,
                top_p=float(top_p) if top_p is not None else None,
            )
        return personas

    def save_personas(self, personas: Dict[str, Persona]) -> None:
        """Sauvegarde le dictionnaire de personas dans le fichier JSON."""
        self.personas_path.parent.mkdir(parents=True, exist_ok=True)
        data = {}
        for key, p in personas.items():
            entry = {
                "name": p.name,
                "description": p.description,
                "system_instruction": p.system_instruction,
            }
            if p.temperature is not None:
                entry["temperature"] = p.temperature
            if p.top_p is not None:
                entry["top_p"] = p.top_p
            data[key] = entry

        with open(self.personas_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
