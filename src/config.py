from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Dict, Optional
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


def _parse_bounded_float(value: object, min_val: float, max_val: float) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return max(min_val, min(max_val, parsed))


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
        explicit = _parse_bounded_float(self.temperature, 0.0, 2.0)
        if explicit is not None:
            return explicit
        match = _TEMP_RE.search(self.system_instruction or "")
        if match:
            directive = _parse_bounded_float(match.group(1), 0.0, 2.0)
            if directive is not None:
                return directive
        return default

    def effective_top_p(self) -> Optional[float]:
        """Retourne top_p configuré (champ explicite, directive dans le prompt, ou None)."""
        explicit = _parse_bounded_float(self.top_p, 0.0, 1.0)
        if explicit is not None:
            return explicit
        match = _TOP_P_RE.search(self.system_instruction or "")
        if match:
            directive = _parse_bounded_float(match.group(1), 0.0, 1.0)
            if directive is not None:
                return directive
        return None


@dataclass
class AppConfig:
    api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip()
    )
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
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
    last_load_warning: Optional[str] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.personas_path = self.config_dir / "personas.json"

    def _fallback_personas_path(self) -> Optional[Path]:
        example_path = self.config_dir / "personas.example.json"
        bundled_example = BUNDLE_DIR / "config" / "personas.example.json"
        if example_path.exists():
            return example_path
        if getattr(sys, "frozen", False) and bundled_example.exists():
            return bundled_example
        return None

    @staticmethod
    def _parse_personas_file(path: Path) -> Dict[str, Persona]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Format JSON invalide dans {path.name} (objet attendu).")

        personas: Dict[str, Persona] = {}
        for key, val in data.items():
            if not isinstance(val, dict):
                continue
            personas[str(key)] = Persona(
                key=str(key),
                name=str(val.get("name", key)),
                description=str(val.get("description", "")),
                system_instruction=str(val.get("system_instruction", "")),
                temperature=_parse_bounded_float(val.get("temperature"), 0.0, 2.0),
                top_p=_parse_bounded_float(val.get("top_p"), 0.0, 1.0),
            )
        if not personas:
            raise ValueError(f"Aucun persona valide trouvé dans {path.name}.")
        return personas

    def load_personas(self) -> Dict[str, Persona]:
        self.last_load_warning = None
        if self.personas_path.exists():
            try:
                return self._parse_personas_file(self.personas_path)
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                fallback_path = self._fallback_personas_path()
                if fallback_path is None:
                    raise
                self.last_load_warning = (
                    f"Fichier {self.personas_path.name} corrompu ({exc}) ; "
                    f"chargement de {fallback_path.name} par défaut."
                )
                print(f"Attention : {self.last_load_warning}")
                return self._parse_personas_file(fallback_path)

        fallback_path = self._fallback_personas_path()
        if fallback_path is None:
            raise FileNotFoundError(
                f"Fichier de personas introuvable: {self.personas_path}"
            )
        return self._parse_personas_file(fallback_path)

    def save_personas(self, personas: Dict[str, Persona]) -> None:
        """Sauvegarde atomiquement le dictionnaire de personas dans le fichier JSON."""
        self.personas_path.parent.mkdir(parents=True, exist_ok=True)
        data: Dict[str, Dict[str, Any]] = {}
        for key, p in personas.items():
            entry: Dict[str, Any] = {
                "name": p.name,
                "description": p.description,
                "system_instruction": p.system_instruction,
            }
            if p.temperature is not None:
                entry["temperature"] = p.temperature
            if p.top_p is not None:
                entry["top_p"] = p.top_p
            data[key] = entry

        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.personas_path.parent,
                prefix=".personas_",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                json.dump(data, tmp_file, indent=2, ensure_ascii=False)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, self.personas_path)
        except Exception:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
