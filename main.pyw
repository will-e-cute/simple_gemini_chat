import threading
from typing import Dict, List
import customtkinter as ctk
from src.base_client import BaseLLMService
from src.config import AppConfig, Persona
from src.export import MarkdownExporter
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
        self.geometry("940x700")
        self.minsize(740, 540)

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
        self.sidebar.grid_rowconfigure(8, weight=1)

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

        # 2. Sélecteur Dynamique de Modèle (ex: llama3, deepseek, etc.)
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

        # 4. Bouton d'export
        self.save_button = ctk.CTkButton(
            self.sidebar, text="💾 Sauvegarder (MD)", command=self._save_chat
        )
        self.save_button.grid(row=7, column=0, padx=20, pady=10, sticky="ew")

        # 5. Label de statut
        self.status_label = ctk.CTkLabel(
            self.sidebar, text="", font=ctk.CTkFont(size=11), wraplength=200
        )
        self.status_label.grid(row=9, column=0, padx=20, pady=20, sticky="ew")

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

        self.input_frame = ctk.CTkFrame(self.main_frame)
        self.input_frame.grid(row=1, column=0, padx=10, pady=(5, 10), sticky="ew")
        self.input_frame.grid_columnconfigure(0, weight=1)

        self.entry = ctk.CTkEntry(
            self.input_frame, placeholder_text="Tapez votre message..."
        )
        self.entry.grid(row=0, column=0, padx=(10, 5), pady=10, sticky="ew")
        self.entry.bind("<Return>", lambda e: self._send_message())

        self.send_button = ctk.CTkButton(
            self.input_frame, text="Envoyer", width=100, command=self._send_message
        )
        self.send_button.grid(row=0, column=1, padx=(5, 10), pady=10)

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

    def _send_message(self) -> None:
        user_text = self.entry.get().strip()
        if not user_text:
            return

        self.entry.delete(0, "end")
        self._append_user_msg(user_text)

        self.send_button.configure(state="disabled")
        self.status_label.configure(
            text=f"{self.current_service.provider_name} réfléchit...",
            text_color="yellow",
        )

        threading.Thread(
            target=self._async_send_worker, args=(user_text,), daemon=True
        ).start()

    def _async_send_worker(self, message: str) -> None:
        response_text = self.current_service.send_message(message)
        self.after(0, self._handle_response, response_text)

    def _handle_response(self, response_text: str) -> None:
        self._append_agent_msg(
            self.current_service.provider_name,
            self.current_persona.name,
            response_text,
        )
        self.send_button.configure(state="normal")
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