import sys
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent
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
    QVBoxLayout,
    QWidget,
)
from src.base_client import BaseLLMService
from src.config import AppConfig, Persona
from src.export import MarkdownExporter
from src.file_processor import FileProcessor, MAX_FILE_BYTES
from src.gemini_client import GeminiService
from src.ollama_client import OllamaService
from src.persona_editor import PersonaEditorWindow
from src.ui.chat_renderer import (
    build_agent_bubble,
    build_system_message,
    build_user_bubble,
    wrap_chat_document,
)
from src.ui.styles import MAIN_STYLESHEET
from src.ui.widgets import ChatInputEdit, SafeChatDisplay
from src.ui.workers import ServiceInitWorker, StreamWorker


class GeminiChatPySide(QMainWindow):
    def __init__(self) -> None:
        super().__init__()

        self.config = AppConfig()
        self._startup_warnings: list[str] = []
        try:
            self.personas: dict[str, Persona] = self.config.load_personas()
            if self.config.last_load_warning:
                self._startup_warnings.append(self.config.last_load_warning)
        except Exception as exc:
            self.personas = {
                "general": Persona(
                    "general",
                    "Assistant Général",
                    "Persona de secours.",
                    "Assistant IA polyvalent et concis.",
                )
            }
            self._startup_warnings.append(
                f"Erreur de chargement des personas ({exc}) — profil de secours activé."
            )

        self.current_persona: Persona = (
            list(self.personas.values())[0]
            if self.personas
            else Persona("general", "Général", "", "")
        )
        self.attached_files: list[Path] = []
        self._chat_blocks: list[str] = []
        self._cached_blocks_count = 0
        self._cached_blocks_html = ""

        self._streaming_active = False
        self._cancel_requested = False
        self._streaming_provider = ""
        self._streaming_persona = ""
        self._streaming_buffer = ""

        self._stream_render_timer = QTimer(self)
        self._stream_render_timer.setSingleShot(True)
        self._stream_render_timer.setInterval(100)
        self._stream_render_timer.timeout.connect(self._render_chat_view)

        self.worker: StreamWorker | None = None
        self._active_stream_workers: list[StreamWorker] = []
        self.init_worker: ServiceInitWorker | None = None
        self.gemini_prefetch_worker: ServiceInitWorker | None = None
        self._active_init_workers: list[ServiceInitWorker] = []
        self._init_request_id = 0
        self._pending_history: list[dict[str, str]] | None = None
        self._preserved_history: list[dict[str, str]] | None = None
        self._initializing_service = False
        self._announce_provider_switch = False
        self._announce_refresh = False

        self.services: dict[str, BaseLLMService] = {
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

        self.setStyleSheet(MAIN_STYLESHEET)
        self._init_ui()
        self._init_app_state()

    def _init_ui(self) -> None:
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        root_layout = QVBoxLayout(central_widget)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.content_splitter = QHBoxLayout()
        self.content_splitter.setContentsMargins(0, 0, 0, 0)
        self.content_splitter.setSpacing(0)

        # --- LEFT SIDEBAR ---
        self.sidebar = QWidget()
        self.sidebar.setObjectName("Sidebar")
        self.sidebar.setFixedWidth(280)
        sidebar_layout = QVBoxLayout(self.sidebar)
        sidebar_layout.setContentsMargins(14, 16, 14, 14)
        sidebar_layout.setSpacing(10)

        header_widget = QWidget()
        header_widget.setObjectName("SidebarHeader")
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(0, 0, 0, 4)

        avatar_icon = QLabel("👤")
        avatar_icon.setStyleSheet(
            "background-color: #0078D4; color: white; border-radius: 16px; padding: 6px; font-size: 14px;"
        )
        avatar_icon.setFixedSize(32, 32)
        avatar_icon.setAlignment(Qt.AlignCenter)

        title_label = QLabel("AI Studio")
        title_label.setStyleSheet("font-weight: 700; font-size: 16px; color: #FFFFFF;")

        self.collapse_btn = QPushButton("◀")
        self.collapse_btn.setFixedSize(28, 28)
        self.collapse_btn.setStyleSheet(
            "background: transparent; color: #9BA1A6; font-size: 13px; padding: 0; border-radius: 6px;"
        )
        self.collapse_btn.clicked.connect(self._toggle_sidebar)

        header_layout.addWidget(avatar_icon)
        header_layout.addWidget(title_label)
        header_layout.addStretch()
        header_layout.addWidget(self.collapse_btn)
        sidebar_layout.addWidget(header_widget)

        section_label = QLabel("Personas & Agents")
        section_label.setStyleSheet("font-size: 12px; font-weight: 600; color: #72767D; margin-top: 4px;")
        sidebar_layout.addWidget(section_label)

        self.search_entry = QLineEdit()
        self.search_entry.setObjectName("SearchBox")
        self.search_entry.setPlaceholderText("🔍 Rechercher un agent...")
        self.search_entry.textChanged.connect(self._filter_personas)
        sidebar_layout.addWidget(self.search_entry)

        self.persona_list = QListWidget()
        self.persona_list.setObjectName("PersonaList")
        self.persona_list.itemClicked.connect(self._on_persona_item_clicked)
        sidebar_layout.addWidget(self.persona_list, 1)

        self.new_chat_btn = QPushButton("＋  Nouveau Chat")
        self.new_chat_btn.setObjectName("NewChatBtn")
        self.new_chat_btn.clicked.connect(self._clear_chat)
        sidebar_layout.addWidget(self.new_chat_btn)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #232529;")
        sidebar_layout.addWidget(sep)

        sidebar_layout.addWidget(
            QLabel("Fournisseur :", styleSheet="font-size: 11px; color: #72767D; font-weight: 600;")
        )
        self.provider_combo = QComboBox()
        self.provider_combo.addItems(["Gemini", "Ollama"])
        self.provider_combo.setCurrentText(self.current_provider)
        self.provider_combo.currentTextChanged.connect(self._on_provider_change)
        sidebar_layout.addWidget(self.provider_combo)

        model_header_layout = QHBoxLayout()
        model_header_layout.setContentsMargins(0, 0, 0, 0)
        model_header_layout.setSpacing(6)
        model_header_layout.addWidget(
            QLabel("Modèle :", styleSheet="font-size: 11px; color: #72767D; font-weight: 600;")
        )
        model_header_layout.addStretch()
        self.refresh_models_btn = QPushButton("↻")
        self.refresh_models_btn.setFixedSize(22, 22)
        self.refresh_models_btn.setToolTip("Actualiser la liste des modèles valides")
        self.refresh_models_btn.setStyleSheet(
            "background: transparent; color: #9BA1A6; font-size: 13px; padding: 0; border-radius: 6px;"
        )
        self.refresh_models_btn.clicked.connect(self._refresh_models)
        model_header_layout.addWidget(self.refresh_models_btn)
        sidebar_layout.addLayout(model_header_layout)

        self.model_combo = QComboBox()
        self.model_combo.currentTextChanged.connect(self._on_model_change)
        sidebar_layout.addWidget(self.model_combo)

        self.edit_personas_btn = QPushButton("⚙️ Gérer les personas")
        self.edit_personas_btn.setObjectName("SidebarActionBtn")
        self.edit_personas_btn.clicked.connect(self._open_persona_editor)
        sidebar_layout.addWidget(self.edit_personas_btn)

        self.save_btn = QPushButton("💾 Sauvegarder l'échange (MD)")
        self.save_btn.setObjectName("SidebarActionBtn")
        self.save_btn.clicked.connect(self._save_chat)
        sidebar_layout.addWidget(self.save_btn)

        self.content_splitter.addWidget(self.sidebar)

        # --- RIGHT CHAT CONTAINER ---
        self.chat_container = QWidget()
        self.chat_container.setObjectName("ChatContainer")
        chat_layout = QVBoxLayout(self.chat_container)
        chat_layout.setContentsMargins(0, 0, 0, 10)
        chat_layout.setSpacing(8)

        top_bar = QWidget()
        top_bar.setObjectName("TopBar")
        top_bar_layout = QHBoxLayout(top_bar)
        top_bar_layout.setContentsMargins(14, 8, 14, 8)

        self.expand_btn = QPushButton("☰")
        self.expand_btn.setFixedSize(32, 32)
        self.expand_btn.setStyleSheet(
            "background: transparent; color: #FFFFFF; font-size: 18px; border-radius: 6px;"
        )
        self.expand_btn.setVisible(False)
        self.expand_btn.clicked.connect(self._toggle_sidebar)
        top_bar_layout.addWidget(self.expand_btn)

        self.chat_title = QLabel(self.current_persona.name)
        self.chat_title.setTextFormat(Qt.PlainText)
        self.chat_title.setStyleSheet("font-size: 16px; font-weight: 700; color: #FFFFFF;")
        top_bar_layout.addWidget(self.chat_title)

        self.privacy_badge = QLabel()
        self.privacy_badge.setTextFormat(Qt.PlainText)
        top_bar_layout.addWidget(self.privacy_badge)

        top_bar_layout.addStretch()

        self.chat_desc = QLabel(self.current_persona.description)
        self.chat_desc.setTextFormat(Qt.PlainText)
        self.chat_desc.setStyleSheet("font-size: 12px; color: #9BA1A6;")
        top_bar_layout.addWidget(self.chat_desc)

        chat_layout.addWidget(top_bar)

        self.chat_display = SafeChatDisplay()
        self.chat_display.setObjectName("ChatDisplay")
        self.chat_display.setReadOnly(True)
        chat_layout.addWidget(self.chat_display, 1)

        self.attachments_widget = QWidget()
        self.attachments_layout = QHBoxLayout(self.attachments_widget)
        self.attachments_layout.setContentsMargins(20, 0, 20, 0)
        self.attachments_layout.setSpacing(8)
        self.attachments_widget.setVisible(False)
        chat_layout.addWidget(self.attachments_widget)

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

        self.entry = ChatInputEdit()
        self.entry.submit_requested.connect(self._send_message)

        self.send_btn = QPushButton("➤")
        self.send_btn.setObjectName("SendBtn")
        self.send_btn.setToolTip("Envoyer le message")
        self.send_btn.clicked.connect(self._send_message)

        self.stop_btn = QPushButton("⏹")
        self.stop_btn.setObjectName("StopBtn")
        self.stop_btn.setToolTip("Interrompre la génération")
        self.stop_btn.setVisible(False)
        self.stop_btn.clicked.connect(self._cancel_generation)

        pill_layout.addWidget(self.attach_btn, alignment=Qt.AlignBottom)
        pill_layout.addWidget(self.entry, 1)
        pill_layout.addWidget(self.send_btn, alignment=Qt.AlignBottom)
        pill_layout.addWidget(self.stop_btn, alignment=Qt.AlignBottom)

        input_container_layout.addWidget(pill_frame)
        chat_layout.addWidget(input_container)

        self.content_splitter.addWidget(self.chat_container, 1)
        root_layout.addLayout(self.content_splitter, 1)

        # --- BOTTOM STATUS BAR ---
        self.bottom_bar = QWidget()
        self.bottom_bar.setObjectName("BottomBar")
        bottom_bar_layout = QHBoxLayout(self.bottom_bar)
        bottom_bar_layout.setContentsMargins(14, 4, 14, 4)

        self.status_label = QLabel("PySide6 | Initialisation...")
        self.status_label.setTextFormat(Qt.PlainText)
        self.status_label.setStyleSheet("color: #FFFFFF; font-size: 12px; font-weight: 600;")
        bottom_bar_layout.addWidget(self.status_label)

        bottom_bar_layout.addStretch()

        self.model_status_label = QLabel(f"Modèle: {self.current_service.model_name}")
        self.model_status_label.setTextFormat(Qt.PlainText)
        self.model_status_label.setStyleSheet("color: #FFFFFF; font-size: 12px; font-weight: 500;")
        bottom_bar_layout.addWidget(self.model_status_label)

        root_layout.addWidget(self.bottom_bar)
        self._update_privacy_badge()

    def _update_privacy_badge(self) -> None:
        if self.current_provider == "Gemini":
            self.privacy_badge.setText("☁️ Cloud (Gemini)")
            self.privacy_badge.setStyleSheet(
                "background-color: #2A2418; color: #F5B041; border: 1px solid #6E5120; "
                "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 600;"
            )
            self.privacy_badge.setToolTip(
                "Les messages et fichiers joints sont envoyés aux serveurs Google Gemini "
                "(évitez les données confidentielles sur le palier gratuit)."
            )
            return

        ollama = self.services.get("Ollama")
        if isinstance(ollama, OllamaService) and ollama._is_remote_unencrypted():
            self.privacy_badge.setText("⚠️ HTTP Distant (Ollama)")
            self.privacy_badge.setStyleSheet(
                "background-color: #2D2118; color: #F39C12; border: 1px solid #7E5109; "
                "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 600;"
            )
            self.privacy_badge.setToolTip(
                f"Serveur Ollama distant en HTTP non chiffré ({ollama.base_url})."
            )
        else:
            self.privacy_badge.setText("🔒 Local (Ollama)")
            self.privacy_badge.setStyleSheet(
                "background-color: #172B22; color: #58D68D; border: 1px solid #245B42; "
                "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 600;"
            )
            self.privacy_badge.setToolTip(
                "Exécution locale via Ollama : vos messages et fichiers restent sur votre machine."
            )

    def _toggle_sidebar(self) -> None:
        visible = self.sidebar.isVisible()
        self.sidebar.setVisible(not visible)
        self.expand_btn.setVisible(visible)

    @property
    def current_service(self) -> BaseLLMService:
        return self.services[self.current_provider]

    def _init_app_state(self) -> None:
        self._populate_persona_list()
        for warning in self._startup_warnings:
            self._append_system_msg(f"⚠️ {warning}")
        self._start_async_service_init(history=None, announce_switch=False, force_refresh=True)
        if self.current_provider != "Gemini" and self.config.api_key:
            self._start_background_gemini_refresh()

    def _track_init_worker(self, worker: ServiceInitWorker) -> None:
        self._active_init_workers.append(worker)
        worker.finished.connect(lambda w=worker: self._cleanup_init_worker(w))

    def _cleanup_init_worker(self, worker: ServiceInitWorker) -> None:
        if worker in self._active_init_workers:
            self._active_init_workers.remove(worker)
        if self.init_worker is worker:
            self.init_worker = None
        if self.gemini_prefetch_worker is worker:
            self.gemini_prefetch_worker = None
        worker.deleteLater()

    def _start_background_gemini_refresh(self) -> None:
        worker = ServiceInitWorker(
            request_id=-1,
            provider_key="Gemini",
            service=self.services["Gemini"],
            force_refresh=True,
        )
        self.gemini_prefetch_worker = worker
        self._track_init_worker(worker)
        worker.start()

    def _start_async_service_init(
        self,
        history: list[dict[str, str]] | None,
        announce_switch: bool,
        announce_refresh: bool = False,
        force_refresh: bool = False,
    ) -> None:
        self._init_request_id += 1
        req_id = self._init_request_id
        self._pending_history = history
        self._initializing_service = True
        self._announce_provider_switch = announce_switch
        self._announce_refresh = announce_refresh

        if self.current_provider == "Gemini":
            self.status_label.setText("PySide6 | Mise à jour des modèles Gemini valides...")
        else:
            self.status_label.setText(f"PySide6 | Connexion à {self.current_provider}...")
        self.model_combo.setEnabled(False)
        self.refresh_models_btn.setEnabled(False)
        self.send_btn.setEnabled(False)

        worker = ServiceInitWorker(
            req_id,
            self.current_provider,
            self.current_service,
            force_refresh=force_refresh,
        )
        worker.completed.connect(self._on_service_init_completed)
        self.init_worker = worker
        self._track_init_worker(worker)
        worker.start()

    def _refresh_models(self) -> None:
        if self._streaming_active or self._initializing_service:
            return
        history = self.current_service.get_history() or self._preserved_history
        self._start_async_service_init(
            history=history,
            announce_switch=False,
            announce_refresh=True,
            force_refresh=True,
        )

    def _on_service_init_completed(
        self,
        request_id: int,
        provider_key: str,
        is_ready: bool,
        message: str,
        models: list[str],
    ) -> None:
        # Ignorer les réponses obsolètes si l'utilisateur a changé de fournisseur entre-temps
        if request_id != self._init_request_id or provider_key != self.current_provider:
            return

        self._initializing_service = False
        service = self.current_service
        previous_model = service.model_name
        switched_model = False

        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItems(models)
        if service.model_name in models:
            self.model_combo.setCurrentText(service.model_name)
        elif models:
            # Synchroniser le modèle actif avec celui affiché dans la liste
            service.model_name = models[0]
            self.model_combo.setCurrentText(models[0])
            switched_model = bool(previous_model) and previous_model != service.model_name
        self.model_combo.blockSignals(False)
        self.model_combo.setEnabled(not self._streaming_active)
        self.refresh_models_btn.setEnabled(not self._streaming_active)
        self.send_btn.setEnabled(not self._streaming_active)

        history = self._pending_history
        self._pending_history = None
        self._update_privacy_badge()

        if not is_ready:
            if history is not None:
                self._preserved_history = history
            self._append_system_msg(f"⚠️ Attention : {message}")
            self.bottom_bar.setStyleSheet("background-color: #C0392B; color: white;")
            self.status_label.setText(f"Erreur de connexion : {message}")
            self.model_status_label.setText(f"Modèle: {service.model_name}")
        else:
            effective_history = (
                history
                if history is not None
                else (self._preserved_history if self._preserved_history is not None else service.get_history())
            )
            service.start_chat(self.current_persona, history=effective_history)
            self._preserved_history = None
            self.bottom_bar.setStyleSheet("background-color: #0078D4; color: white;")
            self._update_status_bar()
            if switched_model:
                self._append_system_msg(
                    f"⚠️ Modèle '{previous_model}' indisponible — basculé automatiquement sur '{service.model_name}'."
                )
            if self._announce_refresh:
                self._append_system_msg(
                    f"Liste des modèles mise à jour ({len(models)} modèles valides) — actif : {service.model_name}"
                )
            elif self._announce_provider_switch:
                self._append_system_msg(
                    f"Fournisseur basculé vers {service.provider_name} (Historique préservé)"
                )
            else:
                self._append_system_msg(
                    f"Prêt ! Agent : {self.current_persona.name} | Moteur : {service.provider_name} ({len(models)} modèles valides)"
                )

    def _populate_persona_list(self, filter_text: str = "") -> None:
        self.persona_list.clear()
        filter_text = filter_text.lower().strip()

        for key, p in self.personas.items():
            if (
                filter_text
                and filter_text not in p.name.lower()
                and filter_text not in p.description.lower()
            ):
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
        if self._streaming_active:
            return
        key = item.data(Qt.UserRole)
        if key in self.personas:
            self._select_persona(self.personas[key])

    def _select_persona(self, persona: Persona) -> None:
        if self.current_persona.key == persona.key:
            return

        history = self.current_service.get_history() or self._preserved_history
        self.current_persona = persona
        self.chat_title.setText(persona.name)
        self.chat_desc.setText(persona.description)

        self.current_service.start_chat(self.current_persona, history=history)
        self._append_system_msg(f"Agent actif changé en : {persona.name} (Historique préservé)")
        self._update_status_bar()

    def _update_status_bar(self) -> None:
        self.status_label.setText(f"PySide6 | Connecté à {self.current_provider}")
        self.model_status_label.setText(f"Modèle: {self.current_service.model_name}")

    def _on_provider_change(self, provider: str) -> None:
        if provider == self.current_provider or self._streaming_active:
            return

        history = self.current_service.get_history() or self._preserved_history
        self._preserved_history = history
        self.current_provider = provider
        self._update_privacy_badge()
        self._update_attachments_ui()
        self._start_async_service_init(history=history, announce_switch=True)

    def _on_model_change(self, model: str) -> None:
        if not model or model == self.current_service.model_name or self._streaming_active:
            return

        self.current_service.set_model(model, preserve_history=True)
        self._append_system_msg(f"Modèle actif : {model}")
        self._update_status_bar()

    def _pick_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Sélectionner des fichiers",
            "",
            "Tous types supportés (*.png *.jpg *.jpeg *.webp *.pdf *.csv *.xlsx *.xls *.txt *.py *.json);;"
            "Images (*.png *.jpg *.jpeg *.webp);;"
            "Documents PDF (*.pdf);;"
            "Tableurs (*.csv *.xlsx *.xls);;"
            "Tous les fichiers (*.*)",
        )
        if files:
            rejected: list[str] = []
            for f in files:
                p = Path(f)
                try:
                    size_bytes = p.stat().st_size
                except OSError:
                    continue
                if size_bytes > MAX_FILE_BYTES:
                    rejected.append(
                        f"{p.name} ({FileProcessor.format_size(size_bytes)} > {FileProcessor.format_size(MAX_FILE_BYTES)})"
                    )
                    continue
                if p not in self.attached_files:
                    self.attached_files.append(p)
            self._update_attachments_ui()
            if rejected:
                self._append_system_msg(
                    f"⚠️ Fichier(s) ignoré(s) car trop volumineux : {', '.join(rejected)}"
                )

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
            chip.setStyleSheet(
                "background-color: #26282E; border: 1px solid #36393F; border-radius: 12px; padding: 2px 8px;"
            )
            layout = QHBoxLayout(chip)
            layout.setContentsMargins(6, 2, 4, 2)
            layout.setSpacing(6)

            try:
                size_txt = f" ({FileProcessor.format_size(fpath.stat().st_size)})"
            except OSError:
                size_txt = ""
            lbl = QLabel(f"📎 {fpath.name}{size_txt}")
            lbl.setTextFormat(Qt.PlainText)
            lbl.setStyleSheet("font-size: 11px; color: #E3E5E8;")

            del_btn = QPushButton("✕")
            del_btn.setFixedSize(16, 16)
            del_btn.setStyleSheet(
                "background: transparent; color: #A0A4A8; font-size: 10px; font-weight: bold; border: none; padding: 0;"
            )
            del_btn.clicked.connect(lambda checked=False, p=fpath: self._remove_file(p))

            layout.addWidget(lbl)
            layout.addWidget(del_btn)
            self.attachments_layout.addWidget(chip)

        if self.current_provider == "Gemini":
            cloud_lbl = QLabel("☁️ Envoyé à Google")
            cloud_lbl.setTextFormat(Qt.PlainText)
            cloud_lbl.setStyleSheet("font-size: 11px; color: #F5B041; font-weight: 600;")
            self.attachments_layout.addWidget(cloud_lbl)
        self.attachments_layout.addStretch()

    def _remove_file(self, path: Path) -> None:
        if path in self.attached_files:
            self.attached_files.remove(path)
            self._update_attachments_ui()

    def _set_busy(self, busy: bool) -> None:
        self._streaming_active = busy
        for widget in (
            self.send_btn,
            self.attach_btn,
            self.entry,
            self.persona_list,
            self.provider_combo,
            self.model_combo,
            self.refresh_models_btn,
            self.new_chat_btn,
            self.edit_personas_btn,
        ):
            widget.setEnabled(not busy)
        self.send_btn.setVisible(not busy)
        self.stop_btn.setVisible(busy)
        self.stop_btn.setEnabled(busy)
        if not busy and self._initializing_service:
            self.send_btn.setEnabled(False)
            self.model_combo.setEnabled(False)
            self.refresh_models_btn.setEnabled(False)

    def _cleanup_stream_worker(self, worker: StreamWorker) -> None:
        if worker in self._active_stream_workers:
            self._active_stream_workers.remove(worker)
        if self.worker is worker:
            self.worker = None
        worker.deleteLater()

    def _cancel_generation(self) -> None:
        if not self._streaming_active or self._cancel_requested:
            return
        self._cancel_requested = True
        self._stream_render_timer.stop()
        self.stop_btn.setEnabled(False)
        self.status_label.setText(f"PySide6 | Interruption de {self.current_provider}...")
        if self.worker is not None and self.worker.isRunning():
            self.worker.request_stop()

    def _send_message(self) -> None:
        if self._streaming_active or self._initializing_service:
            return

        text = self.entry.toPlainText().strip()
        files = list(self.attached_files)
        if not text and not files:
            return

        self.entry.clear()
        self._chat_blocks.append(build_user_bubble(text, files))

        self.attached_files.clear()
        self._update_attachments_ui()

        self._streaming_provider = self.current_service.provider_name
        self._streaming_persona = self.current_persona.name
        self._streaming_buffer = ""
        self._cancel_requested = False
        self._stream_render_timer.setInterval(100)

        self._set_busy(True)
        self.status_label.setText(f"PySide6 | L'IA ({self.current_provider}) réfléchit...")
        self._render_chat_view(force_scroll=True)

        worker = StreamWorker(
            service=self.current_service,
            provider_name=self._streaming_provider,
            persona_name=self._streaming_persona,
            message=text,
            files=files,
        )
        self.worker = worker
        self._active_stream_workers.append(worker)
        worker.chunk_received.connect(self._handle_stream_chunk)
        worker.finished_response.connect(self._handle_response_finished)
        worker.finished.connect(lambda w=worker: self._cleanup_stream_worker(w))
        worker.start()

    def _handle_stream_chunk(self, chunk: str) -> None:
        if not self._streaming_active or self._cancel_requested:
            return
        self._streaming_buffer += chunk
        if not self._stream_render_timer.isActive():
            self._stream_render_timer.start()

    def _handle_response_finished(self, provider_name: str, persona_name: str, full_text: str) -> None:
        self._cancel_requested = False
        self._stream_render_timer.stop()
        self._stream_render_timer.setInterval(100)
        self._streaming_buffer = ""
        self._chat_blocks.append(
            build_agent_bubble(provider_name, persona_name, full_text, is_streaming=False)
        )
        self._set_busy(False)
        self._render_chat_view(force_scroll=True)
        self.entry.setFocus()
        self._update_status_bar()

    def _render_chat_view(self, force_scroll: bool = False) -> None:
        t0 = time.monotonic()
        if self._cached_blocks_count != len(self._chat_blocks):
            self._cached_blocks_html = "".join(self._chat_blocks)
            self._cached_blocks_count = len(self._chat_blocks)

        trailing = ""
        if self._streaming_active:
            trailing = build_agent_bubble(
                self._streaming_provider,
                self._streaming_persona,
                self._streaming_buffer,
                is_streaming=True,
            )

        scrollbar = self.chat_display.verticalScrollBar()
        old_value = scrollbar.value()
        was_at_bottom = old_value >= max(0, scrollbar.maximum() - 40)

        self.chat_display.setHtml(
            wrap_chat_document([self._cached_blocks_html], trailing_block=trailing)
        )
        if force_scroll or was_at_bottom:
            scrollbar.setValue(scrollbar.maximum())
        else:
            scrollbar.setValue(min(old_value, scrollbar.maximum()))

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        if self._streaming_active:
            self._stream_render_timer.setInterval(max(100, min(500, int(elapsed_ms * 2.5))))

    def _append_system_msg(self, text: str) -> None:
        self._chat_blocks.append(build_system_message(text))
        self._render_chat_view(force_scroll=True)

    def _clear_chat(self) -> None:
        if self._streaming_active:
            return
        self._chat_blocks.clear()
        self._cached_blocks_count = 0
        self._cached_blocks_html = ""
        self._preserved_history = None
        self.current_service.start_chat(self.current_persona, history=None)
        self._append_system_msg("Conversation réinitialisée. Nouveau chat prêt.")

    def _save_chat(self) -> None:
        history = self.current_service.get_history() or self._preserved_history
        if not history:
            self._append_system_msg("⚠️ Aucun message à sauvegarder.")
            return
        try:
            path = MarkdownExporter.export(history, self.current_persona.name, self.current_provider)
            self._append_system_msg(f"✅ Conversation exportée avec succès : {path.name}")
        except OSError as exc:
            self._append_system_msg(f"⚠️ Erreur lors de l'export : {exc}")

    def _open_persona_editor(self) -> None:
        if self._streaming_active:
            return
        editor = PersonaEditorWindow(self, self.config, self._update_personas_after_edit)
        editor.exec()

    def _update_personas_after_edit(self, updated_personas: dict[str, Persona]) -> None:
        self.personas = updated_personas
        self._populate_persona_list(self.search_entry.text())

        if self.current_persona.key in self.personas:
            self.current_persona = self.personas[self.current_persona.key]
        elif self.personas:
            self.current_persona = list(self.personas.values())[0]

        self.chat_title.setText(self.current_persona.name)
        self.chat_desc.setText(self.current_persona.description)

        # Réappliquer immédiatement le persona mis à jour à la session LLM active
        history = self.current_service.get_history() or self._preserved_history
        self.current_service.start_chat(self.current_persona, history=history)
        self._append_system_msg("Personas rechargés et appliqués à la session active.")

    def closeEvent(self, event: QCloseEvent) -> None:
        stream_workers: list[StreamWorker] = list(self._active_stream_workers)
        if self.worker is not None and self.worker not in stream_workers:
            stream_workers.append(self.worker)
        for sw in stream_workers:
            if sw.isRunning():
                sw.request_stop()
        threads: list[StreamWorker | ServiceInitWorker] = [
            *stream_workers,
            *list(self._active_init_workers),
        ]
        for thread in threads:
            if thread.isRunning():
                thread.wait(3000)
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    window = GeminiChatPySide()
    window.show()
    try:
        import pyi_splash  # type: ignore[import-not-found]
        pyi_splash.close()
    except ImportError:
        pass
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
