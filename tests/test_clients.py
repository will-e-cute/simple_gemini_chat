import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from google.genai import types
from src.config import Persona
from src.gemini_client import GeminiService
from src.ollama_client import OllamaService


def test_ollama_prune_never_deletes_current_user_message():
    svc = OllamaService(model_name="llama3")
    persona = Persona("p", "P", "", "System prompt")
    svc.start_chat(persona)

    # Ajouter un ancien échange
    svc.messages.append({"role": "user", "content": "a" * 20000})
    svc.messages.append({"role": "assistant", "content": "b" * 20000})
    # Ajouter un nouveau message utilisateur avec une grosse image base64 (> 32k chars)
    svc.messages.append({"role": "user", "content": "Décris cette image", "images": ["x" * 100000]})

    svc._prune_history()

    # Le système + le message utilisateur courant doivent être préservés
    assert svc.messages[0]["role"] == "system"
    assert svc.messages[-1]["role"] == "user"
    assert svc.messages[-1]["content"] == "Décris cette image"


def test_ollama_options_use_persona_params():
    svc = OllamaService(model_name="llama3")
    persona = Persona("p", "P", "", "Sys", temperature=0.2, top_p=0.1)
    svc.start_chat(persona)
    opts = svc._build_options()
    assert opts["temperature"] == 0.2
    assert opts["top_p"] == 0.1


def test_ollama_stream_yields_and_saves_history():
    svc = OllamaService(model_name="llama3")
    svc.start_chat(Persona("p", "P", "", "Sys"))

    lines = [
        json.dumps({"message": {"content": "Bonjour "}}),
        json.dumps({"message": {"content": "monde !"}}),
    ]
    mock_resp = MagicMock()
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.iter_lines.return_value = iter(lines)
    mock_resp.raise_for_status.return_value = None

    with patch("src.ollama_client.requests.post", return_value=mock_resp):
        chunks = list(svc.send_message_stream("Salut"))

    assert chunks == ["Bonjour ", "monde !"]
    history = svc.get_history()
    assert history[-2] == {"role": "Utilisateur", "content": "Salut"}
    assert history[-1] == {"role": "Ollama", "content": "Bonjour monde !"}


def test_gemini_build_config_uses_persona_params():
    svc = GeminiService(api_key="", model_name="gemini-2.5-flash")
    persona = Persona("p", "P", "", "Sys", temperature=0.25, top_p=0.15)
    cfg = svc._build_config(persona)
    assert cfg.temperature == 0.25
    assert cfg.top_p == 0.15
    assert cfg.system_instruction == "Sys"


def test_gemini_fallback_models_include_current_model():
    svc = GeminiService(api_key="", model_name="gemini-2.5-flash")
    models = svc.get_available_models()
    assert "gemini-2.5-flash" in models


def test_gemini_get_available_models_filters_non_chat_and_none_actions():
    svc = GeminiService(api_key="", model_name="gemini-2.5-flash")
    svc.client = MagicMock()
    svc.client.models.list.return_value = [
        SimpleNamespace(name="models/bad-model", supported_actions=None),
        SimpleNamespace(name="models/embedding-001", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-2.5-flash-preview-tts", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-2.5-flash-image", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/lyria-3.5", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-3.5-transcribe", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/deep-research-preview-04-2026", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemma-4-31b-it", supported_actions=["generateContent"]),
    ]
    assert svc.get_available_models() == ["gemini-2.5-flash", "gemma-4-31b-it"]


def test_gemini_check_availability_verifies_api_and_caches_models():
    svc = GeminiService(api_key="fake-key", model_name="gemini-2.5-flash")
    svc.client = MagicMock()
    svc.client.models.list.return_value = [
        SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-2.5-pro", supported_actions=["generateContent"]),
    ]

    ok, msg = svc.check_availability()
    assert ok is True
    assert "2" in msg
    assert svc.get_available_models() == ["gemini-2.5-flash", "gemini-2.5-pro"]
    # Un seul appel réseau grâce au cache
    assert svc.client.models.list.call_count == 1


def test_gemini_check_availability_reports_api_errors():
    svc = GeminiService(api_key="bad-key", model_name="gemini-2.5-flash")
    svc.client = MagicMock()
    svc.client.models.list.side_effect = RuntimeError("403 API key not valid")

    ok, msg = svc.check_availability()
    assert ok is False
    assert "403 API key not valid" in msg


def test_gemini_prune_history_does_not_wipe_on_large_image():
    svc = GeminiService(api_key="", model_name="gemini-2.5-flash")
    svc.current_persona = Persona("p", "P", "", "Sys")
    svc.client = MagicMock()

    turn_user = types.Content(role="user", parts=[types.Part(text="Salut")])
    turn_model = types.Content(role="model", parts=[types.Part(text="Bonjour")])
    svc.chat_session = MagicMock()
    svc.chat_session.get_history.return_value = [turn_user, turn_model]

    big_image_part = types.Part.from_bytes(data=b"\x00" * 300000, mime_type="image/png")
    svc._prune_history([big_image_part, "Analyse cette image"])

    # L'historique ne doit PAS être recréé/vidé pour une simple image de 300KB
    svc.client.chats.create.assert_not_called()
