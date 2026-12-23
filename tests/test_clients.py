import json
from pathlib import Path
import socket
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from google import genai
from google.genai import errors, types
from src.base_client import ATTACHED_FILE_SAFETY_NOTE
from src.config import Persona
from src.gemini_client import GeminiService
from src.ollama_client import OllamaService
from src.ui.workers import ServiceInitWorker, StreamWorker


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

    mock_client = MagicMock()
    mock_client.stream.return_value = mock_resp

    with patch("src.ollama_client.httpx.Client", return_value=mock_client):
        chunks = list(svc.send_message_stream("Salut"))

    assert chunks == ["Bonjour ", "monde !"]
    history = svc.get_history()
    assert history[-2] == {"role": "Utilisateur", "content": "Salut"}
    assert history[-1] == {"role": "Ollama", "content": "Bonjour monde !"}
    mock_client.close.assert_called()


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


def test_gemini_validate_models_excludes_404_403_400_and_zero_quota_429():
    svc = GeminiService(api_key="fake-key", model_name="gemini-3.8-flash")
    svc.client = MagicMock()
    svc.client.models.list.return_value = [
        SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-4-carbon", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-3.5-flash", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-3.6-flash", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-3.8-flash", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-4-hydrogen", supported_actions=["generateContent"]),
    ]

    def fake_generate(model, contents, config):
        if model == "gemini-2.5-flash":
            raise errors.ClientError(404, {"error": {"code": 404, "message": "not found", "status": "NOT_FOUND"}})
        if model == "gemini-4-carbon":
            raise errors.ClientError(
                429,
                {"error": {"code": 429, "message": "Quota exceeded, limit: 0, model: gemini-4-carbon", "status": "RESOURCE_EXHAUSTED"}},
            )
        if model == "gemini-3.5-flash":
            raise errors.ClientError(403, {"error": {"code": 403, "message": "forbidden", "status": "PERMISSION_DENIED"}})
        if model == "gemini-3.6-flash":
            raise errors.ClientError(400, {"error": {"code": 400, "message": "bad argument", "status": "INVALID_ARGUMENT"}})
        return MagicMock()

    svc.client.models.generate_content.side_effect = fake_generate

    models = svc.get_available_models()
    assert models == ["gemini-4-hydrogen", "gemini-3.8-flash"]


def test_gemini_validate_models_keeps_transient_errors_and_slow_models():
    svc = GeminiService(api_key="fake-key", model_name="gemini-3.8-flash")
    svc.client = MagicMock()

    def fake_generate(model, contents, config):
        if model == "gemini-3.7-flash":
            raise errors.ServerError(503, {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}})
        if model == "gemini-3.6-flash":
            raise errors.ServerError(504, {"error": {"code": 504, "message": "deadline exceeded", "status": "DEADLINE_EXCEEDED"}})
        if model == "gemini-3.5-flash":
            raise errors.ClientError(
                429,
                {"error": {"code": 429, "message": "Rate limit exceeded, limit: 5 per minute", "status": "RESOURCE_EXHAUSTED"}},
            )
        if model == "gemini-3.8-flash":
            time.sleep(0.15)
            return MagicMock()
        raise errors.ClientError(404, {"error": {"code": 404, "message": "deprecated", "status": "NOT_FOUND"}})

    svc.client.models.generate_content.side_effect = fake_generate

    valid = svc._validate_models(
        ["gemini-2.5-flash", "gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
        wait_timeout=0.05,
    )
    assert valid == ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash"]


def test_gemini_sort_models_prioritizes_newest_gemini_models():
    unsorted = [
        "gemma-4-31b-it",
        "gemini-flash-latest",
        "gemini-3.5-flash-lite",
        "gemini-3-flash-preview",
        "gemini-3.8-flash",
        "gemini-3.5-flash",
        "gemini-4-hydrogen",
    ]
    assert GeminiService._sort_models(unsorted) == [
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3-flash-preview",
        "gemini-flash-latest",
        "gemma-4-31b-it",
    ]


def test_gemini_check_availability_cache_and_force_refresh():
    svc = GeminiService(api_key="fake-key", model_name="gemini-3.8-flash")
    svc.client = MagicMock()
    svc.client.models.list.return_value = [
        SimpleNamespace(name="models/gemini-3.8-flash", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-4-hydrogen", supported_actions=["generateContent"]),
    ]

    ok1, _ = svc.check_availability()
    ok2, _ = svc.check_availability()
    assert ok1 is True and ok2 is True
    assert svc.client.models.list.call_count == 1

    ok3, _ = svc.check_availability(force_refresh=True)
    assert ok3 is True
    assert svc.client.models.list.call_count == 2


def test_gemini_check_availability_fails_when_all_models_rejected():
    svc = GeminiService(api_key="fake-key", model_name="gemini-3.8-flash")
    svc.client = MagicMock()
    svc.client.models.list.return_value = [
        SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"]),
    ]
    svc.client.models.generate_content.side_effect = errors.ClientError(
        404, {"error": {"code": 404, "message": "not found", "status": "NOT_FOUND"}}
    )

    ok, msg = svc.check_availability()
    assert ok is False
    assert "valide" in msg


def test_service_init_worker_skips_model_fetch_when_unavailable_and_passes_force_refresh():
    svc = MagicMock()
    svc.model_name = "gemini-3.8-flash"
    svc.check_availability.return_value = (False, "API error")

    worker = ServiceInitWorker(request_id=7, provider_key="Gemini", service=svc, force_refresh=True)
    emitted = []
    worker.completed.connect(lambda *args: emitted.append(args))
    worker.run()

    svc.check_availability.assert_called_once_with(force_refresh=True)
    svc.get_available_models.assert_not_called()
    assert emitted == [(7, "Gemini", False, "API error", ["gemini-3.8-flash"])]


def test_gemini_send_message_stream_and_finish_reason_diagnostics():
    svc = GeminiService(api_key="fake-key", model_name="gemini-3.8-flash")
    svc.client = MagicMock()
    svc.chat_session = MagicMock()
    svc.chat_session.get_history.return_value = []
    svc.chat_session.send_message_stream.return_value = iter(
        [SimpleNamespace(text="Bonjour "), SimpleNamespace(text="Gemini")]
    )

    assert list(svc.send_message_stream("Salut")) == ["Bonjour ", "Gemini"]

    safety_resp = SimpleNamespace(
        text="",
        prompt_feedback=None,
        candidates=[SimpleNamespace(content=None, finish_reason=SimpleNamespace(name="SAFETY"))],
    )
    svc.chat_session.send_message.return_value = safety_resp
    assert "SAFETY" in svc.send_message("Test")

    blocked_prompt = SimpleNamespace(
        text="",
        prompt_feedback=SimpleNamespace(block_reason=SimpleNamespace(name="PROHIBITED_CONTENT")),
        candidates=[],
    )
    assert "PROHIBITED_CONTENT" in GeminiService._describe_empty_or_blocked_response(blocked_prompt)


def test_gemini_restores_history_on_error_and_cancellation():
    svc = GeminiService(api_key="fake-key", model_name="gemini-3.8-flash")
    svc.client = MagicMock()
    svc.current_persona = Persona("p", "P", "", "Sys")
    initial_turns = [types.Content(role="user", parts=[types.Part(text="Ancien")])]

    session = MagicMock()
    session.get_history.return_value = initial_turns
    session.send_message.side_effect = RuntimeError("network drop")
    svc.chat_session = session

    res = svc.send_message("Nouveau")
    assert "Erreur API Gemini" in res
    svc.client.chats.create.assert_called_once()
    assert svc.client.chats.create.call_args.kwargs["history"] == initial_turns

    # Cancellation before first chunk restores previous turns
    svc.client.chats.create.reset_mock()
    svc.chat_session = session
    stop = threading.Event()

    def slow_stream(_payload):
        stop.set()
        yield SimpleNamespace(text="ignored")

    session.send_message_stream.side_effect = slow_stream
    chunks = list(svc.send_message_stream("Stop test", stop_event=stop))
    assert chunks == []
    svc.client.chats.create.assert_called_once()


def test_gemini_prune_history_strips_leading_model_turn():
    svc = GeminiService(api_key="fake-key", model_name="gemini-3.8-flash")
    svc.current_persona = Persona("p", "P", "", "Sys")
    svc.client = MagicMock()

    svc.chat_session = MagicMock()
    svc.chat_session.get_history.return_value = [
        types.Content(role="model", parts=[types.Part(text="Orphan model turn")]),
        types.Content(role="user", parts=[types.Part(text="User turn")]),
    ]

    svc._prune_history("Hello")
    svc.client.chats.create.assert_called_once()
    kept_history = svc.client.chats.create.call_args.kwargs["history"]
    assert len(kept_history) == 1
    assert kept_history[0].role == "user"


def test_gemini_prepare_payload_skips_pdf_text_and_adds_safety_note(tmp_path: Path):
    pdf_file = tmp_path / "doc.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 mock")
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("contenu", encoding="utf-8")

    svc = GeminiService(api_key="", model_name="gemini-3.8-flash")
    with patch("pypdf.PdfReader") as mock_pdf:
        payload = svc._prepare_payload("Analyse", files=[pdf_file, txt_file])

    mock_pdf.assert_not_called()
    assert isinstance(payload, list)
    assert any(isinstance(p, str) and ATTACHED_FILE_SAFETY_NOTE in p for p in payload)


def test_ollama_url_validation_remote_warning_and_model_filtering():
    bad_svc = OllamaService(base_url="ftp://localhost:11434")
    ok, msg = bad_svc.check_availability()
    assert ok is False
    assert "URL Ollama invalide" in msg

    remote_svc = OllamaService(base_url="http://192.168.1.50:11434", model_name="llama3")
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "models": [
            {"name": "nomic-embed-text", "capabilities": ["embedding"], "details": {}},
            {"name": "bge-reranker", "capabilities": [], "details": {}},
            {"name": "llama3:latest", "capabilities": [], "details": {"family": "llama"}},
        ]
    }
    with patch("src.ollama_client.requests.get", return_value=mock_resp):
        ok_r, msg_r = remote_svc.check_availability()
        models = remote_svc.get_available_models()

    assert ok_r is True
    assert "HTTP distante non chiffrée" in msg_r
    assert models == ["llama3:latest"]


def test_ollama_handles_missing_file_cancel_and_image_history(tmp_path: Path):
    svc = OllamaService(model_name="llama3")
    svc.start_chat(Persona("p", "P", "", "Sys"))

    err = svc.send_message("Lis", files=[tmp_path / "missing.txt"])
    assert err.startswith("[Erreur Fichier]")
    assert svc.get_history() == []

    # Image history placeholder
    img = tmp_path / "pic.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"message": {"content": "Vue"}}
    mock_resp.raise_for_status.return_value = None
    with patch("src.ollama_client.requests.post", return_value=mock_resp):
        assert svc.send_message("", files=[img]) == "Vue"

    hist = svc.get_history()
    assert "[Image(s) jointe(s) : 1]" in hist[0]["content"]

    # Stream cancellation before any chunk rolls back user message
    stop = threading.Event()
    stop.set()
    svc2 = OllamaService(model_name="llama3")
    svc2.start_chat(Persona("p", "P", "", "Sys"))
    assert list(svc2.send_message_stream("Stop", stop_event=stop)) == []
    assert svc2.get_history() == []


def test_stream_worker_request_stop_appends_notice():
    class FakeService:
        def send_message_stream(self, message, files=None, stop_event=None):
            yield "Début"
            stop_event.set()
            yield " ignoré"

    worker = StreamWorker(FakeService(), "Gemini", "General", "Hi", [])
    finished = []
    worker.finished_response.connect(lambda *args: finished.append(args))
    worker.run()

    assert len(finished) == 1
    assert "Début" in finished[0][2]
    assert "interrompue" in finished[0][2]


def _start_hanging_http_server(send_partial_chunk: bool = False):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(4)
    accepted_sockets: list[socket.socket] = []
    connected = threading.Event()
    release = threading.Event()

    def serve() -> None:
        while not release.is_set():
            try:
                srv.settimeout(0.2)
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            accepted_sockets.append(conn)
            try:
                conn.recv(4096)
                if send_partial_chunk:
                    conn.sendall(
                        b"HTTP/1.1 200 OK\r\n"
                        b"Transfer-Encoding: chunked\r\n"
                        b"Content-Type: application/x-ndjson\r\n\r\n"
                    )
                    chunk = b'{"message":{"content":"Partiel "}}\n'
                    conn.sendall(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                connected.set()
                release.wait(timeout=10.0)
            except OSError:
                connected.set()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()

    def cleanup() -> None:
        release.set()
        for sock in accepted_sockets:
            try:
                sock.close()
            except OSError:
                pass
        try:
            srv.close()
        except OSError:
            pass
        thread.join(timeout=1.0)

    return port, connected, cleanup


def test_ollama_cancel_active_stream_unblocks_hanging_request_fast():
    # 1. Pre-headers hang (ex: model loading / thinking) -> rolls back history
    port, connected, cleanup = _start_hanging_http_server(send_partial_chunk=False)
    try:
        svc = OllamaService(base_url=f"http://127.0.0.1:{port}", model_name="llama3")
        svc.start_chat(Persona("p", "P", "", "Sys"))
        stop = threading.Event()
        chunks: list[str] = []

        def run_stream() -> None:
            for c in svc.send_message_stream("Attends", stop_event=stop):
                chunks.append(c)

        t = threading.Thread(target=run_stream, daemon=True)
        t.start()
        assert connected.wait(timeout=2.0)
        time.sleep(0.05)

        t0 = time.monotonic()
        stop.set()
        svc.cancel_active_stream()
        t.join(timeout=1.0)
        elapsed = time.monotonic() - t0

        assert not t.is_alive()
        assert elapsed < 1.0
        assert not any("Erreur Ollama" in c for c in chunks)
        assert svc.get_history() == []
    finally:
        cleanup()

    # 2. Mid-stream hang after 1 chunk -> preserves partial response in history
    port2, connected2, cleanup2 = _start_hanging_http_server(send_partial_chunk=True)
    try:
        svc2 = OllamaService(base_url=f"http://127.0.0.1:{port2}", model_name="llama3")
        svc2.start_chat(Persona("p", "P", "", "Sys"))
        stop2 = threading.Event()
        chunks2: list[str] = []
        first_chunk_seen = threading.Event()

        def run_stream2() -> None:
            for c in svc2.send_message_stream("Suite", stop_event=stop2):
                chunks2.append(c)
                first_chunk_seen.set()

        t2 = threading.Thread(target=run_stream2, daemon=True)
        t2.start()
        assert connected2.wait(timeout=2.0)
        assert first_chunk_seen.wait(timeout=2.0)

        t0 = time.monotonic()
        stop2.set()
        svc2.cancel_active_stream()
        t2.join(timeout=1.0)
        elapsed2 = time.monotonic() - t0

        assert not t2.is_alive()
        assert elapsed2 < 1.0
        assert chunks2 == ["Partiel "]
        assert svc2.get_history() == [
            {"role": "Utilisateur", "content": "Suite"},
            {"role": "Ollama", "content": "Partiel "},
        ]
    finally:
        cleanup2()


def test_gemini_cancel_active_stream_unblocks_hanging_request_and_recreates_client():
    port, connected, cleanup = _start_hanging_http_server(send_partial_chunk=False)
    svc = GeminiService(api_key="fake-key", model_name="gemini-3.8-flash")
    if svc.client is not None:
        svc.client.close()
    try:
        old_client = genai.Client(
            api_key="fake-key",
            http_options=types.HttpOptions(base_url=f"http://127.0.0.1:{port}", timeout=30000),
        )
        svc.client = old_client
        svc.current_persona = Persona("p", "P", "", "Sys")
        svc.chat_session = old_client.chats.create(model="gemini-3.8-flash")

        stop = threading.Event()
        chunks: list[str] = []

        def run_stream() -> None:
            for c in svc.send_message_stream("Hello", stop_event=stop):
                chunks.append(c)

        t = threading.Thread(target=run_stream, daemon=True)
        t.start()
        assert connected.wait(timeout=2.0)
        time.sleep(0.05)

        t0 = time.monotonic()
        stop.set()
        svc.cancel_active_stream()
        t.join(timeout=1.0)
        elapsed = time.monotonic() - t0

        assert not t.is_alive()
        assert elapsed < 1.0
        assert chunks == []
        assert svc.client is not None
        assert svc.client is not old_client
        assert svc.chat_session is not None
        assert svc.get_history() == []
    finally:
        if svc.client is not None:
            svc.client.close()
        cleanup()


def test_gemini_cancel_mid_stream_preserves_partial_history():
    svc = GeminiService(api_key="fake-key", model_name="gemini-3.8-flash")
    if svc.client is not None:
        svc.client.close()
    svc.client = MagicMock()
    svc.current_persona = Persona("p", "P", "", "Sys")
    initial_turns = [types.Content(role="user", parts=[types.Part(text="Ancien")])]

    session = MagicMock()
    session.get_history.return_value = initial_turns
    svc.chat_session = session

    stop = threading.Event()

    def partial_stream(_payload):
        yield SimpleNamespace(text="Début ")
        stop.set()
        yield SimpleNamespace(text="Suite ignorée")

    session.send_message_stream.side_effect = partial_stream

    chunks = list(svc.send_message_stream("Question", stop_event=stop))
    assert chunks == ["Début "]
    svc.client.chats.create.assert_called_once()
    restored_history = svc.client.chats.create.call_args.kwargs["history"]
    assert len(restored_history) == 3
    assert restored_history[1].role == "user"
    assert restored_history[1].parts[0].text == "Question"
    assert restored_history[2].role == "model"
    assert restored_history[2].parts[0].text == "Début "


def test_stream_worker_request_stop_aborts_blocking_service(qapp):
    started = threading.Event()
    aborted = threading.Event()

    class BlockingService:
        def send_message_stream(self, message, files=None, stop_event=None):
            started.set()
            aborted.wait(timeout=5.0)
            return
            yield  # pragma: no cover

        def cancel_active_stream(self):
            aborted.set()

    worker = StreamWorker(BlockingService(), "Gemini", "General", "Hi", [])
    finished = []
    worker.finished_response.connect(lambda *args: finished.append(args))

    worker.start()
    assert started.wait(timeout=2.0)

    t0 = time.monotonic()
    worker.request_stop()
    assert worker.wait(1000) is True
    elapsed = time.monotonic() - t0
    qapp.processEvents()

    assert elapsed < 1.0
    assert len(finished) == 1
    assert "[Génération annulée]" in finished[0][2]
