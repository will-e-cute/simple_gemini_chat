import os
from pathlib import Path
import threading
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QMessageBox

import main
import src.file_processor as fp
from src.config import AppConfig, Persona
from src.persona_editor import PersonaEditorWindow
from src.ui.widgets import ChatInputEdit, SafeChatDisplay


def _wait_init(win: main.GeminiChatPySide, app: QApplication) -> None:
    for worker in list(win._active_init_workers):
        worker.wait(2000)
    app.processEvents()


def test_safe_chat_display_blocks_resource_loading(qapp: QApplication):
    display = SafeChatDisplay()
    try:
        assert display.loadResource(0, QUrl("file:///C:/Windows/win.ini")) is None
        assert display.loadResource(0, QUrl("https://example.com/img.png")) is None
    finally:
        display.close()
        display.deleteLater()
        qapp.processEvents()


def test_chat_input_edit_enter_submits_and_shift_enter_inserts_newline(qapp: QApplication):
    widget = ChatInputEdit()
    try:
        submitted = []
        widget.submit_requested.connect(lambda: submitted.append(True))

        shift_enter = QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Return, Qt.ShiftModifier)
        widget.keyPressEvent(shift_enter)
        assert submitted == []
        assert "\n" in widget.toPlainText()

        enter = QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Return, Qt.NoModifier)
        widget.keyPressEvent(enter)
        assert submitted == [True]
    finally:
        widget.close()
        widget.deleteLater()
        qapp.processEvents()


def test_persona_editor_validation_unique_key_and_save_error(tmp_path: Path, qapp: QApplication):
    cfg = AppConfig(config_dir=tmp_path)

    class DummyParent(main.QWidget):
        def __init__(self):
            super().__init__()
            self.personas = {
                "general": Persona("general", "General", "Desc", "Instr"),
                "nouveau_persona": Persona("nouveau_persona", "Existing", "", "Instr"),
            }

    host = DummyParent()
    saved = []
    dlg = PersonaEditorWindow(host, cfg, lambda p: saved.append(p))
    try:
        dlg._add_new_persona()
        assert dlg.key_entry.text() == "nouveau_persona_2"

        # Invalid key rejected
        dlg.key_entry.setText("bad key!")
        dlg.name_entry.setText("Bad")
        with patch.object(QMessageBox, "warning") as mock_warn:
            assert dlg._apply_changes() is False
            mock_warn.assert_called_once()

        # Save OSError keeps dialog open and alerts user
        dlg.key_entry.setText("valid_key")
        dlg.name_entry.setText("Valid")
        with patch.object(cfg, "save_personas", side_effect=OSError("disk full")), patch.object(
            QMessageBox, "critical"
        ) as mock_crit:
            dlg._save_to_disk()
            mock_crit.assert_called_once()
            assert saved == []
    finally:
        dlg.close()
        dlg.deleteLater()
        host.close()
        host.deleteLater()
        qapp.processEvents()


def test_main_window_privacy_badge_history_preservation_and_save_error(
    tmp_path: Path, monkeypatch, qapp: QApplication
):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("DEFAULT_PROVIDER", "gemini")

    with patch("src.gemini_client.GeminiService.check_availability", return_value=(True, "Prêt (2 modèles valides)")), patch(
        "src.gemini_client.GeminiService.get_available_models", return_value=["gemini-3.8-flash", "gemini-4-hydrogen"]
    ), patch("src.ollama_client.OllamaService.check_availability", return_value=(False, "Ollama offline")):
        win = main.GeminiChatPySide()
        try:
            _wait_init(win, qapp)

            assert "Cloud" in win.privacy_badge.text()
            assert win.model_combo.count() == 2

            # Seed Gemini history directly
            win.services["Gemini"].get_history = lambda: [
                {"role": "Utilisateur", "content": "Question test"},
                {"role": "Gemini", "content": "Réponse test"},
            ]

            # Switch to offline Ollama -> history must remain preserved
            win.provider_combo.setCurrentText("Ollama")
            _wait_init(win, qapp)
            assert "Local" in win.privacy_badge.text()
            assert win._preserved_history == [
                {"role": "Utilisateur", "content": "Question test"},
                {"role": "Gemini", "content": "Réponse test"},
            ]

            # Export failure is caught cleanly without crashing
            with patch("main.MarkdownExporter.export", side_effect=OSError("read-only")):
                win._save_chat()
            assert any("Erreur" in b and "export" in b for b in win._chat_blocks)

            # Oversized file picker rejection
            big_file = tmp_path / "huge.txt"
            big_file.write_bytes(b"a" * 50)
            monkeypatch.setattr(fp, "MAX_FILE_BYTES", 10)
            monkeypatch.setattr(main, "MAX_FILE_BYTES", 10)
            with patch("main.QFileDialog.getOpenFileNames", return_value=([str(big_file)], "")):
                win._pick_files()
            assert win.attached_files == []
            assert any("trop volumineux" in b for b in win._chat_blocks)
        finally:
            win.close()
            win.deleteLater()
            qapp.processEvents()


def test_main_window_stop_cancels_hanging_stream_promptly_and_restores_ui(monkeypatch, qapp: QApplication):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("DEFAULT_PROVIDER", "gemini")

    with patch("src.gemini_client.GeminiService.check_availability", return_value=(True, "Prêt (1 modèle)")), patch(
        "src.gemini_client.GeminiService.get_available_models", return_value=["gemini-3.8-flash"]
    ), patch("src.ollama_client.OllamaService.check_availability", return_value=(False, "Ollama offline")):
        win = main.GeminiChatPySide()
        try:
            _wait_init(win, qapp)

            stream_started = threading.Event()
            stream_aborted = threading.Event()

            def fake_stream(message, files=None, stop_event=None):
                yield "Début "
                stream_started.set()
                stream_aborted.wait(timeout=5.0)

            def fake_cancel():
                stream_aborted.set()

            svc = win.current_service
            monkeypatch.setattr(svc, "send_message_stream", fake_stream)
            monkeypatch.setattr(svc, "cancel_active_stream", fake_cancel)

            win.entry.setPlainText("Question longue")
            win._send_message()

            assert win._streaming_active is True
            assert win.stop_btn.isVisibleTo(win) is True
            assert stream_started.wait(timeout=2.0)

            win._cancel_generation()
            assert win._cancel_requested is True
            assert win.stop_btn.isEnabled() is False

            # Queued chunks arriving after stop click must be dropped
            buf_before = win._streaming_buffer
            win._handle_stream_chunk("trop tard")
            assert win._streaming_buffer == buf_before

            assert win.worker is not None
            assert win.worker.wait(1000) is True
            qapp.processEvents()

            assert win._streaming_active is False
            assert win._cancel_requested is False
            assert win.send_btn.isEnabled() is True
            assert win.stop_btn.isVisibleTo(win) is False
            assert any("interrompue" in b or "annulée" in b for b in win._chat_blocks)
        finally:
            win.close()
            win.deleteLater()
            qapp.processEvents()
