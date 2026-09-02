import sys
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QLabel, QComboBox, QPushButton, QTextEdit, QLineEdit, 
    QFileDialog, QScrollArea, QFrame, QSizePolicy
)
from PySide6.QtCore import Qt, QSize, Signal, Slot, QThread
from PySide6.QtGui import QFont, QColor, QPalette

from src.base_client import BaseLLMService
from src.config import AppConfig, Persona
from src.export import MarkdownExporter
from src.file_processor import FileProcessor
from src.gemini_client import GeminiService
from src.ollama_client import OllamaService
from src.persona_editor import PersonaEditorWindow # Will be migrated soon

class Worker(QThread):
    """Thread pour gérer les appels LLM sans bloquer l'UI."""
    finished = Signal(str)
    
    def __init__(self, service, message, files):
        super().__init__()
        self.service = service
        self.message = message
        self.files = files

    def run(self):
        response = self.service.send_message(self.message, files=self.files)
        self.finished.emit(response)

class GeminiChatPySide(QMainWindow):
    def __init__(self) -> None:
        super().__init__()

        self.config = AppConfig()
        self.personas = self.config.load_personas()
        self.current_persona: Persona = list(self.personas.values())[0]
        self.attached_files: List[Path] = []

        self.services: Dict[str, BaseLLMService] = {
            "Gemini": GeminiService(
                api_key=self.config.api_key,
                model_name=self.config.gemini_model,
            ),
            "Ollama": OllamaService(
                base_url=self.config.ollama_base_url,
                model_name=self.config.ollama_model,
            ),
        }

        self.current_provider = (
            "Ollama" if self.config.default_provider == "ollama" else "Gemini"
        )

        self.setWindowTitle("AI Agent Studio (PySide6)")
        self.resize(1000, 750)
        self.setMinimumSize(800, 600)

        self._setup_style()
        self._init_ui()
        self._init_app_state()

    def _setup_style(self):
        self.setStyleSheet("""
            QMainWindow { background-color: #1E1E1E; }
            QWidget { color: #E0E0E0; font-family: 'Segoe UI', Arial; }
            
            #Sidebar { 
                background-color: #252526; 
                border-right: 1px solid #333333;
            }
            
            QLabel { font-size: 13px; }
            .BoldLabel { font-weight: bold; font-size: 15px; }
            
            QLineEdit, QComboBox, QTextEdit { 
                background-color: #3C3C3C; 
                border: 1px solid #555555; 
                border-radius: 4px; 
                padding: 5px; 
                color: white;
            }
            
            QPushButton { 
                background-color: #0E639C; 
                border: none; 
                border-radius: 4px; 
                padding: 8px; 
                font-weight: bold; 
            }
            QPushButton:hover { background-color: #1177bb; }
            QPushButton#SecondaryButton { background-color: #3A3D40; }
            QPushButton#SecondaryButton:hover { background-color: #4F5357; }
            
            #ChatDisplay { 
                background-color: #1E1E1E; 
                border: none; 
                font-size: 14px; 
            }
        """)

    def _init_ui(self) -> None:
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        self.main_layout = QHBoxLayout(central_widget)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)

        # --- SIDEBAR ---
        self.sidebar = QWidget()
        self.sidebar.setObjectName("Sidebar")
        self.sidebar.setFixedWidth(260)
        self.sidebar_layout = QVBoxLayout(self.sidebar)
        self.sidebar_layout.setContentsMargins(15, 20, 15, 20)
        self.sidebar_layout.setSpacing(15)

        # Logo
        logo = QLabel("AI Agent Studio")
        logo.setObjectName("LogoLabel")
        logo.setStyleSheet("font-weight: bold; font-size: 18px; margin-bottom: 10px;")
        self.sidebar_layout.addWidget(logo, alignment=Qt.AlignCenter)

        # Provider
        self.sidebar_layout.addWidget(QLabel("Fournisseur d'IA :"))
        self.provider_combo = QComboBox()
        self.provider_combo.addItems(["Gemini", "Ollama"])
        self.provider_combo.setCurrentText(self.current_provider)
        self.provider_combo.currentTextChanged.connect(self._on_provider_change)
        self.sidebar_layout.addWidget(self.provider_combo)

        # Model
        self.sidebar_layout.addWidget(QLabel("Modèle IA :"))
        self.model_combo = QComboBox()
        self.model_combo.currentTextChanged.connect(self._on_model_change)
        self.sidebar_layout.addWidget(self.model_combo)

        # Persona
        self.sidebar_layout.addWidget(QLabel("Sélection du Persona :"))
        self.persona_combo = QComboBox()
        # --- FIX: Load personas into the combo box ---
        self.persona_combo.addItems([p.name for p in self.personas.values()])
        self.persona_combo.currentTextChanged.connect(self._on_persona_change)
        self.sidebar_layout.addWidget(self.persona_combo)

        # Editor Button
        self.edit_personas_btn = QPushButton("⚙️ Éditer Personas")
        self.edit_personas_btn.setObjectName("SecondaryButton")
        self.edit_personas_btn.clicked.connect(self._open_persona_editor)
        self.sidebar_layout.addWidget(self.edit_personas_btn)

        # Export Button
        self.save_btn = QPushButton("💾 Sauvegarder (MD)")
        self.save_btn.clicked.connect(self._save_chat)
        self.sidebar_layout.addWidget(self.save_btn)

        self.sidebar_layout.addStretch()

        # Status
        self.status_label = QLabel("Prêt")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("font-size: 11px; color: #AAAAAA;")
        self.sidebar_layout.addWidget(self.status_label)

        # --- MAIN AREA ---
        self.content_area = QWidget()
        self.content_layout = QVBoxLayout(self.content_area)
        self.content_layout.setContentsMargins(10, 10, 10, 10)

        # Toggle Button (Top Left)
        self.toggle_btn = QPushButton("☰")
        self.toggle_btn.setFixedWidth(40)
        self.toggle_btn.setStyleSheet("background-color: transparent; font-size: 20px;")
        self.toggle_btn.clicked.connect(self._toggle_sidebar)
        self.content_layout.addWidget(self.toggle_btn, alignment=Qt.AlignLeft)

        # Chat Display
        self.chat_display = QTextEdit()
        self.chat_display.setObjectName("ChatDisplay")
        self.chat_display.setReadOnly(True)
        self.content_layout.addWidget(self.chat_display)

        # Attachments Area
        self.attachments_widget = QWidget()
        self.attachments_layout = QHBoxLayout(self.attachments_widget)
        self.attachments_layout.setContentsMargins(0, 0, 0, 0)
        self.attachments_layout.setSpacing(5)
        self.attachments_widget.setVisible(False)
        self.content_layout.addWidget(self.attachments_widget)

        # Input Area
        self.input_frame = QWidget()
        self.input_layout = QHBoxLayout(self.input_frame)
        
        self.attach_btn = QPushButton("📎 Joindre")
        self.attach_btn.setObjectName("SecondaryButton")
        self.attach_btn.clicked.connect(self._pick_files)
        
        self.entry = QLineEdit()
        self.entry.setPlaceholderText("Tapez votre message...")
        self.entry.returnPressed.connect(self._send_message)
        
        self.send_btn = QPushButton("Envoyer")
        
        self.input_layout.addWidget(self.attach_btn)
        self.input_layout.addWidget(self.entry)
        self.input_layout.addWidget(self.send_btn)
        self.send_btn.clicked.connect(self._send_message)
        
        self.content_layout.addWidget(self.input_frame)

        # Add to main layout
        self.main_layout.addWidget(self.sidebar)
        self.main_layout.addWidget(self.content_area)

    def _toggle_sidebar(self) -> None:
        visible = self.sidebar.isVisible()
        self.sidebar.setVisible(not visible)
        self.toggle_btn.setText("☰" if not visible else "➡")

    @property
    def current_service(self) -> BaseLLMService:
        return self.services[self.current_provider]

    def _init_app_state(self) -> None:
        self._refresh_model_options()
        self._apply_service_and_persona()

    def _refresh_model_options(self) -> None:
        models = self.current_service.get_available_models()
        self.model_combo.clear()
        self.model_combo.addItems(models)
        if self.current_service.model_name in models:
            self.model_combo.setCurrentText(self.current_service.model_name)

    def _apply_service_and_persona(self) -> None:
        service = self.current_service
        is_ready, message = service.check_availability()

        if not is_ready:
            self._append_system_msg(f"ATTENTION: {message}")
            self.status_label.setText(message)
            self.status_label.setStyleSheet("color: red;")
        else:
            history = service.get_history()
            service.start_chat(self.current_persona, history=history)
            self._append_system_msg(f"Agent actif : {self.current_persona.name} | Moteur : {service.provider_name}")
            self.status_label.setText(f"Prêt ({self.current_provider})")
            self.status_label.setStyleSheet("color: green;")

    def _on_provider_change(self, provider: str) -> None:
        history = self.current_service.get_history()
        self.current_provider = provider
        self._refresh_model_options()
        
        service = self.current_service
        service.start_chat(self.current_persona, history=history)
        self._append_system_msg(f"Changement de moteur -> {service.provider_name} (Contexte préservé)")
        self._apply_service_and_persona()

    def _on_model_change(self, model: str) -> None:
        history = self.current_service.get_history()
        self.current_service.set_model(model)
        self.current_service.start_chat(self.current_persona, history=history)
        self._append_system_msg(f"Modèle modifié -> {model} (Contexte préservé)")

    def _on_persona_change(self, name: str) -> None:
        history = self.current_service.get_history()
        for p in self.personas.values():
            if p.name == name:
                self.current_persona = p
                break
        self.current_service.start_chat(self.current_persona, history=history)
        self._append_system_msg(f"Changement d'agent -> {self.current_persona.name} (Contexte préservé)")

    def _pick_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Sélectionner des fichiers")
        if files:
            for f in files:
                p = Path(f)
                if p not in self.attached_files:
                    self.attached_files.append(p)
            self._update_attachments_ui()

    def _update_attachments_ui(self) -> None:
        while self.attachments_layout.count():
            item = self.attachments_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not self.attached_files:
            self.attachments_widget.setVisible(False)
            return

        self.attachments_widget.setVisible(True)
        for fpath in self.attached_files:
            chip = QWidget()
            chip.setFixedWidth(120)
            layout = QHBoxLayout(chip)
            layout.setContentsMargins(5, 2, 5, 2)
            
            lbl = QLabel(f"📎 {fpath.name}")
            lbl.setStyleSheet("font-size: 10px;")
            
            del_btn = QPushButton("✕")
            del_btn.setFixedWidth(20)
            del_btn.clicked.connect(lambda checked=False, p=fpath: self._remove_file(p))
            
            layout.addWidget(lbl)
            layout.addWidget(del_btn)
            self.attachments_layout.addWidget(chip)

    def _remove_file(self, path: Path):
        if path in self.attached_files:
            self.attached_files.remove(path)
            self._update_attachments_ui()

    def _send_message(self) -> None:
        text = self.entry.text().strip()
        files = list(self.attached_files)
        if not text and not files: return

        self.entry.clear()
        self._append_user_msg(text if not files else f"[📎 Fichiers joints]\n{text}")
        self.attached_files.clear()
        self._update_attachments_ui()

        self.send_btn.setEnabled(False)
        self.status_label.setText("L'IA réfléchit...")
        
        self.worker = Worker(self.current_service, text, files)
        self.worker.finished.connect(self._handle_response)
        self.worker.start()

    def _handle_response(self, response: str):
        self._append_agent_msg(self.current_service.provider_name, self.current_persona.name, response)
        self.send_btn.setEnabled(True)
        self.status_label.setText(f"Prêt ({self.current_provider})")

    def _append_user_msg(self, msg: str):
        formatted_msg = msg.replace('\n', '<br>')
        self.chat_display.append(f"<b style='color:#4DA6FF;'>👤 Vous:</b><br>{formatted_msg}<br><br>")

    def _append_agent_msg(self, provider: str, persona: str, msg: str):
        formatted_msg = msg.replace('\n', '<br>')
        self.chat_display.append(f"<b style='color:#2CC985;'>🤖 {provider} [{persona}]:</b><br>{formatted_msg}<br><br>")

    def _append_system_msg(self, msg: str):
        self.chat_display.append(f"<i style='color:#E5A93C;'>⚙️ System: {msg}</i><br>")

    def _save_chat(self) -> None:
        history = self.current_service.get_history()
        if not history: return
        path = MarkdownExporter.export(history, self.current_persona.name, self.current_provider)
        self._append_system_msg(f"Export réussi : {path}")

    def _open_persona_editor(self) -> None:
        self.editor = PersonaEditorWindow(self, self.config, self._update_personas_after_edit)
        self.editor.show()

    def _update_personas_after_edit(self, updated_personas: Dict[str, Persona]) -> None:
        self.personas = updated_personas
        # Update the dropdown
        self.persona_combo.clear()
        self.persona_combo.addItems([p.name for p in self.personas.values()])
        
        # Try to keep the current persona selected
        current_name = self.current_persona.name
        index = self.persona_combo.findText(current_name)
        if index != -1:
            self.persona_combo.setCurrentIndex(index)
        
        self._append_system_msg("Liste des personas mise à jour.")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = GeminiChatPySide()
    window.show()
    sys.exit(app.exec())
