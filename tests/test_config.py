import json
from pathlib import Path
import pytest

from src.config import AppConfig, PROJECT_ROOT, Persona


def test_persona_effective_params_from_explicit_fields():
    p = Persona(
        key="test",
        name="Test",
        description="Desc",
        system_instruction="TEMPERATURE: 0.9\nTOP_P: 0.8",
        temperature=0.2,
        top_p=0.1,
    )
    assert p.effective_temperature() == 0.2
    assert p.effective_top_p() == 0.1


def test_persona_effective_params_from_prompt_directives():
    p = Persona(
        key="pragmatique",
        name="Pragmatique",
        description="",
        system_instruction="PERSONAS\n# CONFIGURATION\nTEMPERATURE: 0.2\nTOP_P: 0.1\n# ROLE",
    )
    assert p.effective_temperature() == 0.2
    assert p.effective_top_p() == 0.1


def test_persona_effective_params_defaults():
    p = Persona(key="gen", name="Gen", description="", system_instruction="Hello")
    assert p.effective_temperature() == 0.7
    assert p.effective_top_p() is None


def test_config_save_and_load_roundtrip(tmp_path: Path):
    cfg = AppConfig(config_dir=tmp_path)
    personas = {
        "p1": Persona("p1", "Persona 1", "Desc 1", "Instr 1", temperature=0.3, top_p=0.5),
        "p2": Persona("p2", "Persona 2", "Desc 2", "Instr 2"),
    }
    cfg.save_personas(personas)
    loaded = cfg.load_personas()

    assert set(loaded.keys()) == {"p1", "p2"}
    assert loaded["p1"].temperature == 0.3
    assert loaded["p1"].top_p == 0.5
    assert loaded["p2"].temperature is None
    assert loaded["p2"].top_p is None


def test_config_falls_back_to_example_json(tmp_path: Path):
    example = {
        "general": {
            "name": "General",
            "description": "Default",
            "system_instruction": "Be helpful",
            "temperature": 0.6,
        }
    }
    (tmp_path / "personas.example.json").write_text(json.dumps(example), encoding="utf-8")

    cfg = AppConfig(config_dir=tmp_path)
    loaded = cfg.load_personas()
    assert "general" in loaded
    assert loaded["general"].temperature == 0.6


def test_config_raises_if_no_personas_files(tmp_path: Path):
    cfg = AppConfig(config_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        cfg.load_personas()


def test_default_config_dir_is_anchored_to_project_root():
    cfg = AppConfig()
    assert cfg.config_dir == PROJECT_ROOT / "config"


def test_config_falls_back_when_personas_json_is_corrupted(tmp_path: Path):
    (tmp_path / "personas.json").write_text("{corrupt json", encoding="utf-8")
    example = {
        "general": {
            "name": "Fallback",
            "description": "Default",
            "system_instruction": "Help",
        }
    }
    (tmp_path / "personas.example.json").write_text(json.dumps(example), encoding="utf-8")

    cfg = AppConfig(config_dir=tmp_path)
    loaded = cfg.load_personas()
    assert "general" in loaded
    assert loaded["general"].name == "Fallback"
    assert cfg.last_load_warning is not None


def test_config_clamps_and_sanitizes_persona_float_params(tmp_path: Path):
    data = {
        "weird": {
            "name": "Weird",
            "description": "",
            "system_instruction": "Test",
            "temperature": 99.0,
            "top_p": "not-a-number",
        },
        "nan_case": {
            "name": "NaN",
            "description": "",
            "system_instruction": "",
            "temperature": float("nan"),
            "top_p": -1.5,
        },
    }
    (tmp_path / "personas.json").write_text(json.dumps(data), encoding="utf-8")

    cfg = AppConfig(config_dir=tmp_path)
    loaded = cfg.load_personas()
    assert loaded["weird"].temperature == 2.0
    assert loaded["weird"].top_p is None
    assert loaded["nan_case"].temperature is None
    assert loaded["nan_case"].top_p == 0.0


def test_config_atomic_save_leaves_no_temp_files(tmp_path: Path):
    cfg = AppConfig(config_dir=tmp_path)
    cfg.save_personas({"p1": Persona("p1", "P1", "", "Instr")})
    files = list(tmp_path.iterdir())
    assert [f.name for f in files] == ["personas.json"]
