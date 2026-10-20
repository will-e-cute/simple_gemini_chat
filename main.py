import html
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import QSize, Qt, QThread, Signal, Slot
from PySide6.QtGui import QColor, QFont, QIcon, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.base_client import BaseLLMService
from src.config import AppConfig, Persona
from src.export import MarkdownExporter
from src.file_processor import FileProcessor, ProcessedFile
from src.gemini_client import GeminiService
from src.ollama_client import OllamaService
from src.persona_editor import PersonaEditorWindow


class Worker(QThread):
    """Thread sécurisé pour gérer les appels LLM sans geler l'interface graphique."""
    finished = Signal(str)

    def __init__(self, service: BaseLLMService, message: str, files: List[Path]):
        super().__init__()
        self.service = service
        self.message = message
        self.files = files

    def run(self):
        try:
            response = self.service.send_message(self.message, files=self.files)
        except Exception as e:
            response = f"[Erreur inattendue]: {str(e)}"
        self.finished.emit(response)


class GeminiChatPySide(QMainWindow):
    def __init__(self) -> None:
        super().__init__()

        self.config = AppConfig()
        self.personas: Dict[str, Persona] = self.config.load_personas()
        self.current_persona: Persona = (
            list(self.personas.values())[0] if self.personas else Persona("general", "Général", "", "")
        )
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

        self.setWindowTitle("AI Agent Studio")
        self.resize(1100, 800)
        self.setMinimumSize(850, 620)

        self._setup_style()
        self._init_ui()
        self._init_app_state()

    def _setup_style(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #18191C;
            }
            QWidget {
                color: #E3E5E8;
                font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
            }
            
            /* Sidebar styling */
            #Sidebar {
                background-color: #121315;
                border-right: 1px solid #232529;
            }
            
            #SidebarHeader {
                padding-bottom: 12px;
                border-bottom: 1px solid #232529;
            }

            QLineEdit#SearchBox {
                background-color: #1E2024;
                border: 1px solid #2C2E33;
                border-radius: 8px;
                padding: 8px 12px;
                color: #FFFFFF;
                font-size: 13px;
            }
            QLineEdit#SearchBox:focus {
                border: 1px solid #0078D4;
                background-color: #23252A;
            }

            /* Persona List */
            QListWidget#PersonaList {
                background-color: transparent;
                border: none;
                outline: none;
            }
            QListWidget#PersonaList::item {
                background-color: transparent;
                color: #9BA1A6;
                padding: 10px 14px;
                border-radius: 8px;
                margin-bottom: 4px;
                font-size: 13px;
                font-weight: 500;
            }
            QListWidget#PersonaList::item:hover {
                background-color: #1E2024;
                color: #FFFFFF;
            }
            QListWidget#PersonaList::item:selected {
                background-color: #0078D4;
                color: #FFFFFF;
                font-weight: 600;
            }

            /* Dropdowns & Forms */
            QComboBox {
                background-color: #1E2024;
                border: 1px solid #2C2E33;
                border-radius: 8px;
                padding: 7px 12px;
                color: #FFFFFF;
                font-size: 13px;
            }
            QComboBox:hover {
                border: 1px solid #3E4249;
            }
            QComboBox::drop-down {
                border: none;
                width: 20px;
            }
            QComboBox QAbstractItemView {
                background-color: #1E2024;
                border: 1px solid #2C2E33;
                selection-background-color: #0078D4;
                selection-color: white;
                color: #FFFFFF;
                padding: 4px;
            }

            /* Buttons */
            QPushButton {
                background-color: #0078D4;
                color: #FFFFFF;
                border: none;
                border-radius: 8px;
                padding: 8px 14px;
                font-weight: 600;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: #1084E3;
            }
            QPushButton:pressed {
                background-color: #006CBE;
            }
            QPushButton:disabled {
                background-color: #26282D;
                color: #555A60;
            }

            QPushButton#SidebarActionBtn {
                background-color: transparent;
                color: #9BA1A6;
                text-align: left;
                padding: 8px 12px;
                font-size: 13px;
                font-weight: 500;
                border-radius: 8px;
            }
            QPushButton#SidebarActionBtn:hover {
                background-color: #1E2024;
                color: #FFFFFF;
            }

            QPushButton#NewChatBtn {
                background-color: #1E2024;
                color: #E3E5E8;
                border: 1px dashed #3A3D44;
                text-align: center;
                padding: 9px 12px;
                font-size: 13px;
                font-weight: 600;
                border-radius: 8px;
            }
            QPushButton#NewChatBtn:hover {
                background-color: #272A30;
                border-color: #0078D4;
                color: #FFFFFF;
            }

            /* Chat Area */
            #ChatContainer {
                background-color: #18191C;
            }
            
            #TopBar {
                background-color: #18191C;
                border-bottom: 1px solid #232529;
                padding: 10px 16px;
            }

            QTextEdit#ChatDisplay {
                background-color: #18191C;
                border: none;
                font-size: 14px;
                line-height: 1.5;
                padding: 10px;
            }

            /* Floating Input Pill */
            #InputPill {
                background-color: #22242A;
                border: 1px solid #2F3238;
                border-radius: 22px;
                padding: 4px 8px;
            }
            #InputPill:focus-within {
                border: 1px solid #0078D4;
                background-color: #262830;
            }

            QLineEdit#MessageInput {
                background-color: transparent;
                border: none;
                padding: 8px 10px;
                color: #FFFFFF;
                font-size: 14px;
            }

            QPushButton#AttachBtn {
                background-color: transparent;
                color: #9BA1A6;
                font-size: 18px;
                border-radius: 16px;
                padding: 4px 10px;
            }
            QPushButton#AttachBtn:hover {
                background-color: #2D3037;
                color: #FFFFFF;
            }

            QPushButton#SendBtn {
                background-color: #0078D4;
                color: #FFFFFF;
                font-size: 15px;
                border-radius: 18px;
                padding: 6px 14px;
                min-width: 36px;
                min-height: 36px;
            }
            QPushButton#SendBtn:hover {
                background-color: #1084E3;
            }

            /* Bottom status bar */
            #BottomBar {
                background-color: #0078D4;
                color: #FFFFFF;
                font-weight: 600;
                font-size: 12px;
                padding: 4px 14px;
            }
        """)

    def _init_ui(self) -> None:
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        root_layout = QVBoxLayout(central_widget)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Main splitter (Sidebar + Content Area)
        self.content_splitter = QHBoxLayout()
        self.content_splitter.setContentsMargins(0, 0, 0, 0)
        self.content_splitter.setSpacing(0)

        # ==========================================
        # --- LEFT SIDEBAR ---
        # ==========================================
        self.sidebar = QWidget()
        self.sidebar.setObjectName("Sidebar")
        self.sidebar.setFixedWidth(280)
        sidebar_layout = QVBoxLayout(self.sidebar)
        sidebar_layout.setContentsMargins(14, 16, 14, 14)
        sidebar_layout.setSpacing(10)

        # Header: User profile / App name & Collapse button
        header_widget = QWidget()
        header_widget.setObjectName("SidebarHeader")
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(0, 0, 0, 4)

        avatar_icon = QLabel("👤")
        avatar_icon.setStyleSheet("""
            background-color: #0078D4; 
            color: white; 
            border-radius: 16px; 
            padding: 6px; 
            font-size: 14px;
        """)
        avatar_icon.setFixedSize(32, 32)
        avatar_icon.setAlignment(Qt.AlignCenter)

        title_label = QLabel("AI Studio")
        title_label.setStyleSheet("font-weight: 700; font-size: 16px; color: #FFFFFF;")

        self.collapse_btn = QPushButton("◀")
        self.collapse_btn.setFixedSize(28, 28)
        self.collapse_btn.setStyleSheet("""
            background: transparent; 
            color: #9BA1A6; 
            font-size: 13px; 
            padding: 0;
            border-radius: 6px;
        """)
        self.collapse_btn.clicked.connect(self._toggle_sidebar)

        header_layout.addWidget(avatar_icon)
        header_layout.addWidget(title_label)
        header_layout.addStretch()
        header_layout.addWidget(self.collapse_btn)
        sidebar_layout.addWidget(header_widget)

        # Section: Conversations / Personas Title
        section_label = QLabel("Personas & Agents")
        section_label.setStyleSheet("font-size: 12px; font-weight: 600; color: #72767D; margin-top: 4px;")
        sidebar_layout.addWidget(section_label)

        # Search Bar
        self.search_entry = QLineEdit()
        self.search_entry.setObjectName("SearchBox")
        self.search_entry.setPlaceholderText("🔍 Rechercher un agent...")
        self.search_entry.textChanged.connect(self._filter_personas)
        sidebar_layout.addWidget(self.search_entry)

        # Persona List Widget
        self.persona_list = QListWidget()
        self.persona_list.setObjectName("PersonaList")
        self.persona_list.itemClicked.connect(self._on_persona_item_clicked)
        sidebar_layout.addWidget(self.persona_list, 1)

        # + Créer Nouveau Chat
        self.new_chat_btn = QPushButton("＋  Nouveau Chat")
        self.new_chat_btn.setObjectName("NewChatBtn")
        self.new_chat_btn.clicked.connect(self._clear_chat)
        sidebar_layout.addWidget(self.new_chat_btn)

        # Model / Provider Settings separator
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #232529;")
        sidebar_layout.addWidget(sep)

        # Provider Selector
        sidebar_layout.addWidget(QLabel("Fournisseur :", styleSheet="font-size: 11px; color: #72767D; font-weight: 600;"))
        self.provider_combo = QComboBox()
        self.provider_combo.addItems(["Gemini", "Ollama"])
        self.provider_combo.setCurrentText(self.current_provider)
        self.provider_combo.currentTextChanged.connect(self._on_provider_change)
        sidebar_layout.addWidget(self.provider_combo)

        # Model Selector
        sidebar_layout.addWidget(QLabel("Modèle :", styleSheet="font-size: 11px; color: #72767D; font-weight: 600;"))
        self.model_combo = QComboBox()
        self.model_combo.currentTextChanged.connect(self._on_model_change)
        sidebar_layout.addWidget(self.model_combo)

        # Action Buttons
        self.edit_personas_btn = QPushButton("⚙️ Gérer les personas")
        self.edit_personas_btn.setObjectName("SidebarActionBtn")
        self.edit_personas_btn.clicked.connect(self._open_persona_editor)
        sidebar_layout.addWidget(self.edit_personas_btn)

        self.save_btn = QPushButton("💾 Sauvegarder l'échange (MD)")
        self.save_btn.setObjectName("SidebarActionBtn")
        self.save_btn.clicked.connect(self._save_chat)
        sidebar_layout.addWidget(self.save_btn)

        self.clear_chat_btn = QPushButton("🗑️ Effacer la conversation")
        self.clear_chat_btn.setObjectName("SidebarActionBtn")
        self.clear_chat_btn.clicked.connect(self._clear_chat)
        sidebar_layout.addWidget(self.clear_chat_btn)

        self.content_splitter.addWidget(self.sidebar)

        # ==========================================
        # --- RIGHT CHAT CONTAINER ---
        # ==========================================
        self.chat_container = QWidget()
        self.chat_container.setObjectName("ChatContainer")
        chat_layout = QVBoxLayout(self.chat_container)
        chat_layout.setContentsMargins(0, 0, 0, 10)
        chat_layout.setSpacing(8)

        # Top Bar
        top_bar = QWidget()
        top_bar.setObjectName("TopBar")
        top_bar_layout = QHBoxLayout(top_bar)
        top_bar_layout.setContentsMargins(14, 8, 14, 8)

        self.expand_btn = QPushButton("☰")
        self.expand_btn.setFixedSize(32, 32)
        self.expand_btn.setStyleSheet("background: transparent; color: #FFFFFF; font-size: 18px; border-radius: 6px;")
        self.expand_btn.setVisible(False)
        self.expand_btn.clicked.connect(self._toggle_sidebar)
        top_bar_layout.addWidget(self.expand_btn)

        self.chat_title = QLabel(f"<b>{self.current_persona.name}</b>")
        self.chat_title.setStyleSheet("font-size: 16px; font-weight: 600; color: #FFFFFF;")
        top_bar_layout.addWidget(self.chat_title)

        top_bar_layout.addStretch()

        self.chat_desc = QLabel(self.current_persona.description)
        self.chat_desc.setStyleSheet("font-size: 12px; color: #9BA1A6;")
        top_bar_layout.addWidget(self.chat_desc)

        chat_layout.addWidget(top_bar)

        # Chat Messages Area
        self.chat_display = QTextEdit()
        self.chat_display.setObjectName("ChatDisplay")
        self.chat_display.setReadOnly(True)
        chat_layout.addWidget(self.chat_display, 1)

        # Attachments Preview Area (Chips)
        self.attachments_widget = QWidget()
        self.attachments_layout = QHBoxLayout(self.attachments_widget)
        self.attachments_layout.setContentsMargins(20, 0, 20, 0)
        self.attachments_layout.setSpacing(8)
        self.attachments_widget.setVisible(False)
        chat_layout.addWidget(self.attachments_widget)

        # Bottom Input Area (Pill Floating Design)
        input_container = QWidget()
        input_container_layout = QHBoxLayout(input_container)
        input_container_layout.setContentsMargins(20, 0, 20, 4)

        pill_frame = QWidget()
        pill_frame.setObjectName("InputPill")
        pill_layout = QHBoxLayout(pill_frame)
        pill_layout.setContentsMargins(8, 4, 8, 4)
        pill_layout.setSpacing(6)

        self.attach_btn = QPushButton("📎")
        self.attach_btn.setObjectName("AttachBtn")
        self.attach_btn.setToolTip("Joindre un fichier (Images, PDF, Excel, CSV, etc.)")
        self.attach_btn.clicked.connect(self._pick_files)

        self.entry = QLineEdit()
        self.entry.setObjectName("MessageInput")
        self.entry.setPlaceholderText("Écrivez votre message...")
        self.entry.returnPressed.connect(self._send_message)

        self.send_btn = QPushButton("➤")
        self.send_btn.setObjectName("SendBtn")
        self.send_btn.setToolTip("Envoyer le message")
        self.send_btn.clicked.connect(self._send_message)

        pill_layout.addWidget(self.attach_btn)
        pill_layout.addWidget(self.entry, 1)
        pill_layout.addWidget(self.send_btn)

        input_container_layout.addWidget(pill_frame)
        chat_layout.addWidget(input_container)

        self.content_splitter.addWidget(self.chat_container, 1)
        root_layout.addLayout(self.content_splitter, 1)

        # ==========================================
        # --- BOTTOM STATUS BAR (Blue Banner) ---
        # ==========================================
        self.bottom_bar = QWidget()
        self.bottom_bar.setObjectName("BottomBar")
        bottom_bar_layout = QHBoxLayout(self.bottom_bar)
        bottom_bar_layout.setContentsMargins(14, 4, 14, 4)

        self.status_label = QLabel("PySide6 | Connecté")
        self.status_label.setStyleSheet("color: #FFFFFF; font-size: 12px; font-weight: 600;")
        bottom_bar_layout.addWidget(self.status_label)

        bottom_bar_layout.addStretch()

        self.model_status_label = QLabel(f"Modèle: {self.current_service.model_name}")
        self.model_status_label.setStyleSheet("color: #FFFFFF; font-size: 12px; font-weight: 500;")
        bottom_bar_layout.addWidget(self.model_status_label)

        root_layout.addWidget(self.bottom_bar)

    def _toggle_sidebar(self) -> None:
        visible = self.sidebar.isVisible()
        self.sidebar.setVisible(not visible)
        self.expand_btn.setVisible(visible)

    @property
    def current_service(self) -> BaseLLMService:
        return self.services[self.current_provider]

    def _init_app_state(self) -> None:
        self._populate_persona_list()
        self._refresh_model_options()
        self._apply_service_and_persona()

    def _populate_persona_list(self, filter_text: str = "") -> None:
        self.persona_list.clear()
        filter_text = filter_text.lower().strip()

        for key, p in self.personas.items():
            if filter_text and filter_text not in p.name.lower() and filter_text not in p.description.lower():
                continue

            icon = "🤖"
            if "code" in key.lower() or "expert" in p.name.lower():
                icon = "💻"
            elif "rédacteur" in p.name.lower() or "writer" in key.lower():
                icon = "📝"
            elif "traducteur" in p.name.lower() or "translat" in key.lower():
                icon = "🌐"

            item = QListWidgetItem(f"{icon}  {p.name}")
            item.setData(Qt.UserRole, key)
            self.persona_list.addItem(item)

            if p.key == self.current_persona.key:
                item.setSelected(True)

    def _filter_personas(self, text: str) -> None:
        self._populate_persona_list(filter_text=text)

    def _on_persona_item_clicked(self, item: QListWidgetItem) -> None:
        key = item.data(Qt.UserRole)
        if key in self.personas:
            self._select_persona(self.personas[key])

    def _select_persona(self, persona: Persona) -> None:
        if self.current_persona.key == persona.key:
            return

        history = self.current_service.get_history()
        self.current_persona = persona
        self.chat_title.setText(f"<b>{persona.name}</b>")
        self.chat_desc.setText(persona.description)

        self.current_service.start_chat(self.current_persona, history=history)
        self._append_system_msg(f"Agent actif changé en : <b>{persona.name}</b> (Historique préservé)")
        self._update_status_bar()

    def _refresh_model_options(self) -> None:
        models = self.current_service.get_available_models()
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItems(models)
        if self.current_service.model_name in models:
            self.model_combo.setCurrentText(self.current_service.model_name)
        self.model_combo.blockSignals(False)
        self._update_status_bar()

    def _apply_service_and_persona(self) -> None:
        service = self.current_service
        is_ready, message = service.check_availability()

        if not is_ready:
            self._append_system_msg(f"⚠️ <b>Attention</b> : {message}")
            self.bottom_bar.setStyleSheet("background-color: #C0392B; color: white;")
            self.status_label.setText(f"Erreur de connexion : {message}")
        else:
            history = service.get_history()
            service.start_chat(self.current_persona, history=history)
            self.bottom_bar.setStyleSheet("background-color: #0078D4; color: white;")
            self._update_status_bar()
            self._append_system_msg(f"Prêt ! Agent : <b>{self.current_persona.name}</b> | Moteur : <b>{service.provider_name}</b>")

    def _update_status_bar(self) -> None:
        self.status_label.setText(f"PySide6 | Connecté à {self.current_provider}")
        self.model_status_label.setText(f"Modèle: {self.current_service.model_name}")

    def _on_provider_change(self, provider: str) -> None:
        if provider == self.current_provider:
            return

        history = self.current_service.get_history()
        self.current_provider = provider
        self._refresh_model_options()

        service = self.current_service
        service.start_chat(self.current_persona, history=history)
        self._append_system_msg(f"Fournisseur basculé vers <b>{service.provider_name}</b> (Historique préservé)")
        self._apply_service_and_persona()

    def _on_model_change(self, model: str) -> None:
        if not model or model == self.current_service.model_name:
            return

        history = self.current_service.get_history()
        self.current_service.set_model(model)
        self.current_service.start_chat(self.current_persona, history=history)
        self._append_system_msg(f"Modèle actif : <b>{model}</b>")
        self._update_status_bar()

    def _pick_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Sélectionner des fichiers",
            "",
            "Tous types supportés (*.png *.jpg *.jpeg *.webp *.pdf *.csv *.xlsx *.xls *.txt *.py *.json);;Images (*.png *.jpg *.jpeg *.webp);;Documents PDF (*.pdf);;Tableurs (*.csv *.xlsx *.xls);;Tous les fichiers (*.*)",
        )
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
            chip.setStyleSheet("""
                background-color: #26282E; 
                border: 1px solid #36393F; 
                border-radius: 12px; 
                padding: 2px 8px;
            """)
            layout = QHBoxLayout(chip)
            layout.setContentsMargins(6, 2, 4, 2)
            layout.setSpacing(6)

            lbl = QLabel(f"📎 {fpath.name}")
            lbl.setStyleSheet("font-size: 11px; color: #E3E5E8;")

            del_btn = QPushButton("✕")
            del_btn.setFixedSize(16, 16)
            del_btn.setStyleSheet("""
                background: transparent; 
                color: #A0A4A8; 
                font-size: 10px; 
                font-weight: bold; 
                border: none; 
                padding: 0;
            """)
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
        if not text and not files:
            return

        self.entry.clear()
        
        file_summary = ""
        if files:
            names = ", ".join(f.name for f in files)
            file_summary = f"<div style='font-size:12px; color:#A0C8FF; margin-bottom:4px;'>📎 <i>Fichiers : {names}</i></div>"

        user_content = f"{file_summary}{self._format_text_html(text)}" if text else file_summary
        self._append_user_bubble(user_content)

        self.attached_files.clear()
        self._update_attachments_ui()

        self.send_btn.setEnabled(False)
        self.entry.setEnabled(False)
        self.status_label.setText(f"PySide6 | L'IA ({self.current_provider}) réfléchit...")

        self.worker = Worker(self.current_service, text, files)
        self.worker.finished.connect(self._handle_response)
        self.worker.start()

    def _handle_response(self, response: str):
        self._append_agent_bubble(self.current_service.provider_name, self.current_persona.name, response)
        self.send_btn.setEnabled(True)
        self.entry.setEnabled(True)
        self.entry.setFocus()
        self._update_status_bar()

    def _format_text_html(self, text: str) -> str:
        """Échappe le HTML pour éviter les injections puis transforme les retours à la ligne."""
        escaped = html.escape(text)
        return escaped.replace("\n", "<br>")

    def _append_user_bubble(self, content_html: str):
        bubble_html = f"""
        <div style="margin: 10px 0; text-align: right;">
            <div style="display: inline-block; background-color: #0078D4; color: #FFFFFF; 
                        padding: 10px 16px; border-radius: 16px 16px 2px 16px; 
                        max-width: 80%; text-align: left; font-size: 13.5px; line-height: 1.45;">
                {content_html}
            </div>
        </div>
        """
        self.chat_display.append(bubble_html)

    def _append_agent_bubble(self, provider: str, persona: str, text: str):
        formatted_content = self._format_text_html(text)
        bubble_html = f"""
        <div style="margin: 10px 0; text-align: left;">
            <div style="font-size: 11px; font-weight: 600; color: #9BA1A6; margin-bottom: 4px; padding-left: 2px;">
                🤖 {html.escape(provider)} <span style="color:#0078D4;">[{html.escape(persona)}]</span>
            </div>
            <div style="display: inline-block; background-color: #27282D; color: #E3E5E8; 
                        border: 1px solid #33353A; padding: 12px 16px; border-radius: 16px 16px 16px 2px; 
                        max-width: 85%; font-size: 13.5px; line-height: 1.5;">
                {formatted_content}
            </div>
        </div>
        """
        self.chat_display.append(bubble_html)

    def _append_system_msg(self, msg_html: str):
        system_html = f"""
        <div style="text-align: center; margin: 12px 0;">
            <span style="background-color: #1E2024; border: 1px solid #2B2D31; color: #9BA1A6; 
                         font-size: 11.5px; padding: 4px 12px; border-radius: 12px;">
                {msg_html}
            </span>
        </div>
        """
        self.chat_display.append(system_html)

    def _clear_chat(self) -> None:
        """Efface la conversation affichée et réinitialise l'historique du service LLM actif."""
        self.chat_display.clear()
        self.current_service.start_chat(self.current_persona, history=None)
        self._append_system_msg("Conversation réinitialisée. Nouveau chat prêt.")

    def _save_chat(self) -> None:
        history = self.current_service.get_history()
        if not history:
            self._append_system_msg("⚠️ Aucun message à sauvegarder.")
            return
        path = MarkdownExporter.export(history, self.current_persona.name, self.current_provider)
        self._append_system_msg(f"✅ Conversation exportée avec succès : <b>{path.name}</b>")

    def _open_persona_editor(self) -> None:
        self.editor = PersonaEditorWindow(self, self.config, self._update_personas_after_edit)
        self.editor.show()

    def _update_personas_after_edit(self, updated_personas: Dict[str, Persona]) -> None:
        self.personas = updated_personas
        self._populate_persona_list(self.search_entry.text())

        if self.current_persona.key in self.personas:
            self.current_persona = self.personas[self.current_persona.key]
        elif self.personas:
            self.current_persona = list(self.personas.values())[0]

        self.chat_title.setText(f"<b>{self.current_persona.name}</b>")
        self.chat_desc.setText(self.current_persona.description)
        self._append_system_msg("Personas rechargés depuis le fichier.")


def main():
    app = QApplication(sys.argv)
    window = GeminiChatPySide()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
