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
from src.persona_editor import PersonaEditorWindow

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

        # Bouton de bascule du menu
        self.toggle_sidebar_button = ctk.CTkButton(
            self, text="☰", width=40, height=40, command=self._toggle_sidebar,
            fg_color="transparent", hover_color="#3A3D40", text_color="white"
        )
        self.toggle_sidebar_button.place(x=10, y=10)
        
        # Initialiser l'état de visibilité
        self.sidebar_visible = True

        self._build_sidebar()
        self._build_chat_area()
        self._init_app_state()

    def _toggle_sidebar(self) -> None:
        if not hasattr(self, "sidebar_visible") or self.sidebar_visible:
            self.sidebar.grid_remove()
            self.toggle_sidebar_button.configure(text="➡")
            self.sidebar_visible = False
        else:
            self.sidebar.grid()
            self.toggle_sidebar_button.configure(text="☰")
            self.sidebar_visible = True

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
            row=6, column=0, padx=20, pady=(5, 18), sticky="ew"
        )

        # Bouton d'édition des Personas
        self.edit_personas_button = ctk.CTkButton(
            self.sidebar, text="⚙️ Éditer Personas", fg_color="#3A3D40", hover_color="#4F5357", command=self._open_persona_editor
        )
        self.edit_personas_button.grid(row=7, column=0, padx=20, pady=(0, 10), sticky="ew")

        # 4. Bouton d'export
        self.save_button = ctk.CTkButton(
            self.sidebar, text="💾 Sauvegarder (MD)", command=self._save_chat
        )
        self.save_button.grid(row=8, column=0, padx=20, pady=10, sticky="ew")

        # 5. Label de statut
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
            # Récupérer l'historique global avant de redémarrer le chat
            global_history = []
            # On tente de récupérer l'historique du service précédent s'il existe
            # Pour simplifier, on peut maintenir un historique centralisé ou 
            # demander au service actuel son historique avant le reset.
            # Ici, on récupère l'historique du service qui était actif.
            # Comme current_provider change juste avant, on doit être prudent.
            
            # Stratégie : On utilise l'historique du service qui a été utilisé en dernier
            # Mais comme on ne sait pas lequel, on peut essayer de le récupérer 
            # depuis l'un des services. 
            # Mieux : on passe l'historique actuel du service actif avant le changement.
            
            # Pour l'instant, on récupère l'historique du service actif
            # (qui est peut-être déjà le nouveau, donc vide, ou l'ancien)
            # Pour être robuste, on pourrait stocker l'historique dans GeminiChatGUI
            
            # Pour cette implémentation, on récupère l'historique du service
            # avant d'appeler start_chat.
            history = service.get_history()
            service.start_chat(self.current_persona, history=history)
            
            self._append_system_msg(
                f"Agent actif : {self.current_persona.name} | Moteur : {service.provider_name}"
            )
            self.status_label.configure(
                text=f"Prêt ({self.current_provider} - {service.model_name})",
                text_color="green",
            )

    def _on_provider_change(self, selected_provider: str) -> None:
        # Sauvegarder l'historique du fournisseur actuel avant de changer
        current_history = self.current_service.get_history()
        
        self.current_provider = selected_provider
        self._refresh_model_options()
        
        # Appliquer le nouveau service avec l'ancien historique
        service = self.current_service
        service.start_chat(self.current_persona, history=current_history)
        
        # Mettre à jour le statut et les messages
        is_ready, message = service.check_availability()
        if is_ready:
            self._append_system_msg(
                f"Changement de moteur -> {service.provider_name} (Contexte préservé)"
            )
            self.status_label.configure(
                text=f"Prêt ({self.current_provider} - {service.model_name})",
                text_color="green",
            )
        else:
            self.status_label.configure(text=message, text_color="red")

    def _on_model_change(self, selected_model: str) -> None:
        # Sauvegarder l'historique actuel
        current_history = self.current_service.get_history()
        
        self.current_service.set_model(selected_model)
        
        # Redémarrer le chat avec l'historique préservé
        self.current_service.start_chat(self.current_persona, history=current_history)
        
        self._append_system_msg(
            f"Modèle actif modifié -> {self.current_service.provider_name} (Contexte préservé)"
        )
        self.status_label.configure(
            text=f"Prêt ({self.current_provider} - {self.current_service.model_name})",
            text_color="green",
        )

    def _on_persona_change(self, selected_name: str) -> None:
        # Sauvegarder l'historique actuel
        current_history = self.current_service.get_history()
        
        for persona in self.personas.values():
            if persona.name == selected_name:
                self.current_persona = persona
                break

        self.current_service.start_chat(self.current_persona, history=current_history)
        self._append_system_msg(
            f"Changement d'agent -> {self.current_persona.name} ({self.current_service.provider_name}) (Contexte préservé)"
        )

    def _open_persona_editor(self) -> None:
        PersonaEditorWindow(self, self.config, self._update_personas_after_edit)

    def _update_personas_after_edit(self, updated_personas: Dict[str, Persona]) -> None:
        self.personas = updated_personas
        persona_names = [p.name for p in self.personas.values()]
        self.persona_dropdown.configure(values=persona_names)
        self.persona_dropdown.set(self.current_persona.name if self.current_persona.name in persona_names else persona_names[0])
        self._append_system_msg("Liste des personas mise à jour.")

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


if __name__ == "__main__":
    app = GeminiChatGUI()
    app.mainloop()
