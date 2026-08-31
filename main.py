from pathlib import Path
import threading
from tkinter import filedialog
from typing import Dict, List, Optional
import customtkinter as ctk
from src.base_client import BaseLLMService
from src.config import AppConfig, Persona
from src.export import MarkdownExporter
from src.file_processor import FileProcessor
from src.gemini_client import GeminiService
from src.ollama_client import OllamaService

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class GeminiChatGUI(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()

        self.config = AppConfig()
        self.personas = self.config.load_personas()
        self.current_persona: Persona = list(self.personas.values())[0]
        self.attached_files: List[Path] = []

        # Initialisation des services LLM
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

        # Déterminer le fournisseur initial
        self.current_provider = (
            "Ollama" if self.config.default_provider == "ollama" else "Gemini"
        )

        self.title("AI Agent Studio (Gemini & Ollama)")
        self.geometry("960x720")
        self.minsize(760, 540)

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._build_sidebar()
        self._build_chat_area()
        self._init_app_state()

    @property
    def current_service(self) -> BaseLLMService:
        return self.services[self.current_provider]

    def _build_sidebar(self) -> None:
        self.sidebar = ctk.CTkFrame(self, width=240, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)
        self.sidebar.grid_rowconfigure(9, weight=1)

        self.logo_label = ctk.CTkLabel(
            self.sidebar,
            text="AI Agent Studio",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 15))

        # 1. Sélecteur de Fournisseur (Gemini / Ollama)
        self.provider_label = ctk.CTkLabel(
            self.sidebar, text="Fournisseur d'IA :", anchor="w"
        )
        self.provider_label.grid(row=1, column=0, padx=20, pady=(5, 0), sticky="w")

        self.provider_selector = ctk.CTkSegmentedButton(
            self.sidebar,
            values=["Gemini", "Ollama"],
            command=self._on_provider_change,
        )
        self.provider_selector.set(self.current_provider)
        self.provider_selector.grid(
            row=2, column=0, padx=20, pady=(5, 12), sticky="ew"
        )

        # 2. Sélecteur Dynamique de Modèle (ex: gemini-3.5-flash, llama3, etc.)
        self.model_label = ctk.CTkLabel(
            self.sidebar, text="Modèle IA :", anchor="w"
        )
        self.model_label.grid(row=3, column=0, padx=20, pady=(5, 0), sticky="w")

        self.model_dropdown = ctk.CTkOptionMenu(
            self.sidebar,
            values=[self.current_service.model_name],
            command=self._on_model_change,
        )
        self.model_dropdown.grid(
            row=4, column=0, padx=20, pady=(5, 12), sticky="ew"
        )

        # 3. Sélecteur de Persona
        self.persona_label = ctk.CTkLabel(
            self.sidebar, text="Sélection du Persona :", anchor="w"
        )
        self.persona_label.grid(row=5, column=0, padx=20, pady=(5, 0), sticky="w")

        persona_names = [p.name for p in self.personas.values()]
        self.persona_dropdown = ctk.CTkOptionMenu(
            self.sidebar, values=persona_names, command=self._on_persona_change
        )
        self.persona_dropdown.grid(
            row=6, column=0, padx=20, pady=(5, 12), sticky="ew"
        )

        # 4. Bouton de Gestion des Personas
        self.edit_persona_button = ctk.CTkButton(
            self.sidebar,
            text="🎭 Gérer les Personas",
            fg_color="#3A3D40",
            hover_color="#4F5357",
            command=self._open_persona_editor,
        )
        self.edit_persona_button.grid(row=7, column=0, padx=20, pady=(5, 12), sticky="ew")

        # 5. Bouton d'export
        self.save_button = ctk.CTkButton(
            self.sidebar, text="💾 Sauvegarder (MD)", command=self._save_chat
        )
        self.save_button.grid(row=8, column=0, padx=20, pady=10, sticky="ew")

        # 6. Label de statut
        self.status_label = ctk.CTkLabel(
            self.sidebar, text="", font=ctk.CTkFont(size=11), wraplength=200
        )
        self.status_label.grid(row=10, column=0, padx=20, pady=20, sticky="ew")

    def _build_chat_area(self) -> None:
        self.main_frame = ctk.CTkFrame(self, corner_radius=0)
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        self.main_frame.grid_columnconfigure(0, weight=1)
        self.main_frame.grid_rowconfigure(0, weight=1)

        self.chat_display = ctk.CTkTextbox(
            self.main_frame, font=ctk.CTkFont(size=15), wrap="word"
        )
        self.chat_display.grid(row=0, column=0, padx=10, pady=(10, 5), sticky="nsew")

        # Configuration des couleurs des messages via les tags
        self.chat_display.tag_config("user", foreground="#4DA6FF")
        self.chat_display.tag_config("agent", foreground="#2CC985")
        self.chat_display.tag_config("system", foreground="#E5A93C")

        # Zone d'aperçu des pièces jointes (au-dessus du champ de saisie)
        self.attachments_frame = ctk.CTkScrollableFrame(
            self.main_frame, height=36, orientation="horizontal"
        )
        self.attachments_frame.grid(row=1, column=0, padx=10, pady=(0, 5), sticky="ew")
        self.attachments_frame.grid_remove()  # Masqué par défaut

        self.input_frame = ctk.CTkFrame(self.main_frame)
        self.input_frame.grid(row=2, column=0, padx=10, pady=(5, 10), sticky="ew")
        self.input_frame.grid_columnconfigure(1, weight=1)

        # Bouton d'ajout de fichiers
        self.attach_button = ctk.CTkButton(
            self.input_frame,
            text="📎 Joindre",
            width=85,
            fg_color="#3A3D40",
            hover_color="#4F5357",
            command=self._pick_files,
        )
        self.attach_button.grid(row=0, column=0, padx=(10, 5), pady=10)

        self.entry = ctk.CTkEntry(
            self.input_frame, placeholder_text="Tapez votre message ou joignez un fichier..."
        )
        self.entry.grid(row=0, column=1, padx=5, pady=10, sticky="ew")
        self.entry.bind("<Return>", lambda e: self._send_message())

        self.send_button = ctk.CTkButton(
            self.input_frame, text="Envoyer", width=100, command=self._send_message
        )
        self.send_button.grid(row=0, column=2, padx=(5, 10), pady=10)

    def _init_app_state(self) -> None:
        self._refresh_model_options()
        self._apply_service_and_persona()

    def _refresh_model_options(self) -> None:
        """Récupère les modèles disponibles pour le fournisseur actif et met à jour le menu."""
        models: List[str] = self.current_service.get_available_models()
        if not models:
            models = [self.current_service.model_name]

        self.model_dropdown.configure(values=models)
        if self.current_service.model_name in models:
            self.model_dropdown.set(self.current_service.model_name)
        else:
            self.model_dropdown.set(models[0])
            self.current_service.set_model(models[0])

    def _apply_service_and_persona(self) -> None:
        service = self.current_service
        is_ready, message = service.check_availability()

        if not is_ready:
            self._append_system_msg(f"ATTENTION [{service.provider_name}] : {message}")
            self.status_label.configure(text=message, text_color="red")
        else:
            service.start_chat(self.current_persona)
            self._append_system_msg(
                f"Agent actif : {self.current_persona.name} | Moteur : {service.provider_name}"
            )
            self.status_label.configure(
                text=f"Prêt ({self.current_provider} - {service.model_name})",
                text_color="green",
            )

    def _on_provider_change(self, selected_provider: str) -> None:
        self.current_provider = selected_provider
        self._refresh_model_options()
        self._apply_service_and_persona()

    def _on_model_change(self, selected_model: str) -> None:
        self.current_service.set_model(selected_model)
        self._apply_service_and_persona()
        self._append_system_msg(
            f"Modèle actif modifié -> {self.current_service.provider_name}"
        )

    def _on_persona_change(self, selected_name: str) -> None:
        for persona in self.personas.values():
            if persona.name == selected_name:
                self.current_persona = persona
                break

        self.current_service.start_chat(self.current_persona)
        self._append_system_msg(
            f"Changement d'agent -> {self.current_persona.name} ({self.current_service.provider_name})"
        )

    def _open_persona_editor(self) -> None:
        PersonaEditorWindow(self)

    def _refresh_personas_ui(self, select_key: Optional[str] = None) -> None:
        persona_names = [p.name for p in self.personas.values()]
        self.persona_dropdown.configure(values=persona_names)
        
        if select_key and select_key in self.personas:
            self.current_persona = self.personas[select_key]
        elif self.current_persona.key not in self.personas:
            self.current_persona = list(self.personas.values())[0]
        else:
            self.current_persona = self.personas[self.current_persona.key]
            
        self.persona_dropdown.set(self.current_persona.name)
        self.current_service.start_chat(self.current_persona)

    def _pick_files(self) -> None:
        selected_paths = filedialog.askopenfilenames(
            title="Sélectionner des fichiers à joindre",
            filetypes=[
                (
                    "Tous les fichiers supportés",
                    "*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.gif;*.csv;*.xlsx;*.xls;*.txt",
                ),
                ("Images (PNG, JPG, WEBP...)", "*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.gif"),
                ("Fichiers CSV (*.csv)", "*.csv"),
                ("Fichiers Excel (*.xlsx, *.xls)", "*.xlsx;*.xls"),
                ("Tous les fichiers (*.*)", "*.*"),
            ],
        )
        if not selected_paths:
            return

        for p_str in selected_paths:
            path_obj = Path(p_str)
            if path_obj not in self.attached_files:
                self.attached_files.append(path_obj)

        self._update_attachments_ui()

    def _remove_attached_file(self, file_path: Path) -> None:
        if file_path in self.attached_files:
            self.attached_files.remove(file_path)
            self._update_attachments_ui()

    def _update_attachments_ui(self) -> None:
        # Nettoyer les widgets précédents
        for child in self.attachments_frame.winfo_children():
            child.destroy()

        if not self.attached_files:
            self.attachments_frame.grid_remove()
            return

        self.attachments_frame.grid()
        for fpath in self.attached_files:
            try:
                processed = FileProcessor.process_file(fpath)
                label_text = processed.badge_label
            except Exception:
                label_text = f"📎 {fpath.name}"

            chip = ctk.CTkFrame(self.attachments_frame, fg_color="#2B2D30", corner_radius=6)
            chip.pack(side="left", padx=4, pady=2)

            lbl = ctk.CTkLabel(
                chip, text=label_text, font=ctk.CTkFont(size=12)
            )
            lbl.pack(side="left", padx=(8, 4), pady=2)

            del_btn = ctk.CTkButton(
                chip,
                text="✕",
                width=18,
                height=18,
                fg_color="transparent",
                hover_color="#C0392B",
                text_color="#E74C3C",
                font=ctk.CTkFont(size=11, weight="bold"),
                command=lambda p=fpath: self._remove_attached_file(p),
            )
            del_btn.pack(side="right", padx=(2, 6), pady=2)

    def _send_message(self) -> None:
        user_text = self.entry.get().strip()
        files_to_send = list(self.attached_files)

        if not user_text and not files_to_send:
            return

        self.entry.delete(0, "end")
        self.attached_files.clear()
        self._update_attachments_ui()

        # Affichage du message dans la console de chat
        if files_to_send:
            file_names = ", ".join([f.name for f in files_to_send])
            if user_text:
                display_msg = f"[📎 Fichiers joints : {file_names}]\n{user_text}"
            else:
                display_msg = f"[📎 Fichiers joints : {file_names}]"
        else:
            display_msg = user_text

        self._append_user_msg(display_msg)

        self.send_button.configure(state="disabled")
        self.attach_button.configure(state="disabled")
        self.status_label.configure(
            text=f"{self.current_service.provider_name} réfléchit...",
            text_color="yellow",
        )

        threading.Thread(
            target=self._async_send_worker,
            args=(user_text, files_to_send),
            daemon=True,
        ).start()

    def _async_send_worker(self, message: str, files: List[Path]) -> None:
        response_text = self.current_service.send_message(message, files=files)
        self.after(0, self._handle_response, response_text)

    def _handle_response(self, response_text: str) -> None:
        self._append_agent_msg(
            self.current_service.provider_name,
            self.current_persona.name,
            response_text,
        )
        self.send_button.configure(state="normal")
        self.attach_button.configure(state="normal")
        self.status_label.configure(
            text=f"Prêt ({self.current_provider} - {self.current_service.model_name})",
            text_color="green",
        )

    def _save_chat(self) -> None:
        history = self.current_service.get_history()
        if not history:
            self.status_label.configure(text="Rien à exporter", text_color="orange")
            return

        filepath = MarkdownExporter.export(
            history=history,
            persona_name=self.current_persona.name,
            provider_name=self.current_service.provider_name,
        )
        self._append_system_msg(f"Export réussi : {filepath}")
        self.status_label.configure(text="Discussion sauvegardée", text_color="green")

    def _append_user_msg(self, msg: str) -> None:
        self.chat_display.configure(state="normal")
        self.chat_display.insert("end", f"\n👤 Vous:\n{msg}\n", "user")
        self.chat_display.configure(state="disabled")
        self.chat_display.see("end")

    def _append_agent_msg(self, provider_name: str, persona_name: str, msg: str) -> None:
        self.chat_display.configure(state="normal")
        self.chat_display.insert(
            "end", f"\n🤖 {provider_name} [{persona_name}]:\n{msg}\n", "agent"
        )
        self.chat_display.configure(state="disabled")
        self.chat_display.see("end")

    def _append_system_msg(self, msg: str) -> None:
        self.chat_display.configure(state="normal")
        self.chat_display.insert("end", f"\n⚙️ System: {msg}\n", "system")
        self.chat_display.configure(state="disabled")
        self.chat_display.see("end")


class PersonaEditorWindow(ctk.CTkToplevel):
    def __init__(self, parent: "GeminiChatGUI") -> None:
        super().__init__(parent)
        self.parent = parent
        self.title("Gestion des Personas")
        self.geometry("620x520")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        self.is_new = False
        self.current_key = ""

        # Main Layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.main_frame = ctk.CTkFrame(self)
        self.main_frame.grid(row=0, column=0, sticky="nsew", padx=15, pady=15)
        self.main_frame.grid_columnconfigure(1, weight=1)

        # 1. Selector row
        self.selector_label = ctk.CTkLabel(self.main_frame, text="Choisir un Persona :", anchor="w")
        self.selector_label.grid(row=0, column=0, padx=15, pady=(15, 10), sticky="w")

        # Create frame for dropdown + new button
        self.sel_btn_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        self.sel_btn_frame.grid(row=0, column=1, padx=15, pady=(15, 10), sticky="ew")
        self.sel_btn_frame.grid_columnconfigure(0, weight=1)

        self.persona_selector = ctk.CTkOptionMenu(
            self.sel_btn_frame,
            values=[],
            command=self._on_select_persona
        )
        self.persona_selector.grid(row=0, column=0, sticky="ew", padx=(0, 10))

        self.new_button = ctk.CTkButton(
            self.sel_btn_frame,
            text="➕ Nouveau",
            width=90,
            fg_color="#2ECC71",
            hover_color="#27AE60",
            command=self._on_new_persona
        )
        self.new_button.grid(row=0, column=1, sticky="e")

        # Separator line
        self.separator = ctk.CTkFrame(self.main_frame, height=2, fg_color="#3A3D40")
        self.separator.grid(row=1, column=0, columnspan=2, padx=15, pady=10, sticky="ew")

        # 2. Key entry (identifier)
        self.key_label = ctk.CTkLabel(self.main_frame, text="Identifiant (Clé) :", anchor="w")
        self.key_label.grid(row=2, column=0, padx=15, pady=5, sticky="w")

        self.key_entry = ctk.CTkEntry(self.main_frame, placeholder_text="ex: expert_python")
        self.key_entry.grid(row=2, column=1, padx=15, pady=5, sticky="ew")

        # 3. Name entry
        self.name_label = ctk.CTkLabel(self.main_frame, text="Nom d'affichage :", anchor="w")
        self.name_label.grid(row=3, column=0, padx=15, pady=5, sticky="w")

        self.name_entry = ctk.CTkEntry(self.main_frame, placeholder_text="ex: Expert Python")
        self.name_entry.grid(row=3, column=1, padx=15, pady=5, sticky="ew")

        # 4. Description entry
        self.desc_label = ctk.CTkLabel(self.main_frame, text="Description :", anchor="w")
        self.desc_label.grid(row=4, column=0, padx=15, pady=5, sticky="w")

        self.desc_entry = ctk.CTkEntry(self.main_frame, placeholder_text="ex: Spécialiste du code propre.")
        self.desc_entry.grid(row=4, column=1, padx=15, pady=5, sticky="ew")

        # 5. System instruction textbox
        self.inst_label = ctk.CTkLabel(self.main_frame, text="Instructions Système :", anchor="w")
        self.inst_label.grid(row=5, column=0, padx=15, pady=5, sticky="nw")

        self.inst_textbox = ctk.CTkTextbox(self.main_frame, height=140, wrap="word")
        self.inst_textbox.grid(row=5, column=1, padx=15, pady=5, sticky="nsew")
        self.main_frame.grid_rowconfigure(5, weight=1)

        # 6. Action buttons frame at bottom
        self.btn_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        self.btn_frame.grid(row=6, column=0, columnspan=2, padx=15, pady=15, sticky="ew")
        self.btn_frame.grid_columnconfigure(0, weight=1)
        self.btn_frame.grid_columnconfigure(1, weight=1)
        self.btn_frame.grid_columnconfigure(2, weight=1)

        self.save_btn = ctk.CTkButton(
            self.btn_frame,
            text="💾 Enregistrer",
            fg_color="#3498DB",
            hover_color="#2980B9",
            command=self._on_save
        )
        self.save_btn.grid(row=0, column=0, padx=5, sticky="ew")

        self.delete_btn = ctk.CTkButton(
            self.btn_frame,
            text="🗑️ Supprimer",
            fg_color="#E74C3C",
            hover_color="#C0392B",
            command=self._on_delete
        )
        self.delete_btn.grid(row=0, column=1, padx=5, sticky="ew")

        self.close_btn = ctk.CTkButton(
            self.btn_frame,
            text="Fermer",
            fg_color="#7F8C8D",
            hover_color="#95A5A6",
            command=self.destroy
        )
        self.close_btn.grid(row=0, column=2, padx=5, sticky="ew")

        # Error/Status message label
        self.error_label = ctk.CTkLabel(self.main_frame, text="", text_color="#E74C3C", anchor="w")
        self.error_label.grid(row=7, column=0, columnspan=2, padx=15, pady=(0, 5), sticky="w")

        # Initialize lists and fields
        self._refresh_selector()

    def _refresh_selector(self, select_key: Optional[str] = None) -> None:
        persona_keys = list(self.parent.personas.keys())
        names = [self.parent.personas[k].name for k in persona_keys]
        
        self.persona_selector.configure(values=names)
        
        if select_key and select_key in self.parent.personas:
            selected_name = self.parent.personas[select_key].name
            self.persona_selector.set(selected_name)
            self._on_select_persona(selected_name)
        elif names:
            self.persona_selector.set(names[0])
            self._on_select_persona(names[0])
        else:
            self._on_new_persona()

    def _on_select_persona(self, selected_name: str) -> None:
        self.error_label.configure(text="")
        # Find persona key by name
        target_key = ""
        for key, p in self.parent.personas.items():
            if p.name == selected_name:
                target_key = key
                break
        
        if not target_key:
            return
            
        self.is_new = False
        self.current_key = target_key
        
        p = self.parent.personas[target_key]
        self.key_entry.configure(state="normal")
        self.key_entry.delete(0, "end")
        self.key_entry.insert(0, target_key)
        self.key_entry.configure(state="disabled") # Key cannot be modified for existing
        
        self.name_entry.delete(0, "end")
        self.name_entry.insert(0, p.name)
        
        self.desc_entry.delete(0, "end")
        self.desc_entry.insert(0, p.description)
        
        self.inst_textbox.delete("1.0", "end")
        self.inst_textbox.insert("1.0", p.system_instruction)

    def _on_new_persona(self) -> None:
        self.error_label.configure(text="")
        self.is_new = True
        self.current_key = ""
        
        self.key_entry.configure(state="normal")
        self.key_entry.delete(0, "end")
        self.name_entry.delete(0, "end")
        self.desc_entry.delete(0, "end")
        self.inst_textbox.delete("1.0", "end")

    def _on_save(self) -> None:
        self.error_label.configure(text="")
        
        key = self.key_entry.get().strip()
        name = self.name_entry.get().strip()
        desc = self.desc_entry.get().strip()
        instruction = self.inst_textbox.get("1.0", "end-1c").strip()
        
        if self.is_new:
            if not key:
                self.error_label.configure(text="Erreur : L'identifiant (clé) est obligatoire.")
                return
            # Validate key is simple string
            if not all(c.isalnum() or c in "_-" for c in key):
                self.error_label.configure(text="Erreur : Clé invalide (lettres, chiffres, _ ou - uniquement).")
                return
            if key in self.parent.personas:
                self.error_label.configure(text=f"Erreur : La clé '{key}' existe déjà.")
                return
        else:
            key = self.current_key
            
        if not name:
            self.error_label.configure(text="Erreur : Le nom d'affichage est obligatoire.")
            return
        if not instruction:
            self.error_label.configure(text="Erreur : Les instructions système sont obligatoires.")
            return
            
        # Create and save persona
        new_persona = Persona(
            key=key,
            name=name,
            description=desc,
            system_instruction=instruction
        )
        
        # Load all existing, update/add
        updated_personas = dict(self.parent.personas)
        updated_personas[key] = new_persona
        
        try:
            self.parent.config.save_personas(updated_personas)
            self.parent.personas = updated_personas
            self.parent._refresh_personas_ui(select_key=key)
            self.error_label.configure(text="Enregistré avec succès !", text_color="#2ECC71")
            self.is_new = False
            self.current_key = key
            self._refresh_selector(select_key=key)
        except Exception as e:
            self.error_label.configure(text=f"Erreur d'écriture : {str(e)}")

    def _on_delete(self) -> None:
        self.error_label.configure(text="")
        if self.is_new:
            self._refresh_selector()
            return
            
        key = self.current_key
        if not key or key not in self.parent.personas:
            return
            
        if len(self.parent.personas) <= 1:
            self.error_label.configure(text="Erreur : Impossible de supprimer le dernier persona.")
            return
            
        from tkinter import messagebox
        confirm = messagebox.askyesno(
            "Confirmation de suppression",
            f"Êtes-vous sûr de vouloir supprimer le persona '{self.parent.personas[key].name}' ?"
        )
        if not confirm:
            return
            
        updated_personas = dict(self.parent.personas)
        del updated_personas[key]
        
        try:
            self.parent.config.save_personas(updated_personas)
            self.parent.personas = updated_personas
            
            # Refresh main dropdown
            self.parent._refresh_personas_ui()
            self._refresh_selector()
        except Exception as e:
            self.error_label.configure(text=f"Erreur de suppression : {str(e)}")


if __name__ == "__main__":
    app = GeminiChatGUI()
    app.mainloop()
