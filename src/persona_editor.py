import customtkinter as ctk
from typing import Dict, Optional
from src.config import Persona

class PersonaEditorWindow(ctk.CTkToplevel):
    def __init__(self, parent, config, on_save_callback):
        super().__init__(parent)
        self.parent = parent
        self.config = config
        self.on_save_callback = on_save_callback
        
        # Load current personas from parent's state to ensure sync
        self.personas: Dict[str, Persona] = self.parent.personas.copy()
        
        self.title("Édition des Personas")
        self.geometry("800x600")
        self.after(10, self.lift) # Bring to front

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # --- LEFT PANEL: List of Personas ---
        self.list_frame = ctk.CTkFrame(self, width=250)
        self.list_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        
        self.list_label = ctk.CTkLabel(self.list_frame, text="Personas", font=ctk.CTkFont(weight="bold"))
        self.list_label.pack(pady=10)

        self.persona_listbox = ctk.CTkScrollableFrame(self.list_frame, width=220)
        self.persona_listbox.pack(expand=True, fill="both", padx=5, pady=5)
        
        self.add_btn = ctk.CTkButton(self.list_frame, text="+ Ajouter", command=self._add_new_persona)
        self.add_btn.pack(pady=10, padx=10)

        # --- RIGHT PANEL: Editor ---
        self.edit_frame = ctk.CTkFrame(self)
        self.edit_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        self.edit_frame.grid_columnconfigure(0, weight=1)

        self.key_label = ctk.CTkLabel(self.edit_frame, text="Clé (ID unique, non modifiable après création) :")
        self.key_label.grid(row=0, column=0, padx=10, pady=(10, 0), sticky="w")
        self.key_entry = ctk.CTkEntry(self.edit_frame)
        self.key_entry.grid(row=1, column=0, padx=10, pady=(0, 10), sticky="ew")

        self.name_label = ctk.CTkLabel(self.edit_frame, text="Nom :")
        self.name_label.grid(row=2, column=0, padx=10, pady=(10, 0), sticky="w")
        self.name_entry = ctk.CTkEntry(self.edit_frame)
        self.name_entry.grid(row=3, column=0, padx=10, pady=(0, 10), sticky="ew")

        self.desc_label = ctk.CTkLabel(self.edit_frame, text="Description :")
        self.desc_label.grid(row=4, column=0, padx=10, pady=(10, 0), sticky="w")
        self.desc_entry = ctk.CTkEntry(self.edit_frame)
        self.desc_entry.grid(row=5, column=0, padx=10, pady=(0, 10), sticky="ew")

        self.inst_label = ctk.CTkLabel(self.edit_frame, text="Instructions Système :")
        self.inst_label.grid(row=6, column=0, padx=10, pady=(10, 0), sticky="w")
        self.inst_text = ctk.CTkTextbox(self.edit_frame, height=200)
        self.inst_text.grid(row=7, column=0, padx=10, pady=(0, 10), sticky="nsew")

        self.edit_frame.grid_rowconfigure(7, weight=1)

        # Buttons Frame
        self.btn_frame = ctk.CTkFrame(self.edit_frame, fg_color="transparent")
        self.btn_frame.grid(row=8, column=0, padx=10, pady=20, sticky="e")

        self.del_btn = ctk.CTkButton(self.btn_frame, text="Supprimer", fg_color="#C0392B", hover_color="#A93226", command=self._delete_persona)
        self.del_btn.pack(side="left", padx=5)

        self.save_btn = ctk.CTkButton(self.btn_frame, text="Appliquer", command=self._apply_changes)
        self.save_btn.pack(side="left", padx=5)

        self.global_save_btn = ctk.CTkButton(self, text="💾 Sauvegarder tout sur disque", fg_color="green", hover_color="darkgreen", command=self._save_to_disk)
        self.global_save_btn.grid(row=1, column=0, columnspan=2, pady=10)

        self._refresh_list()
        self._clear_editor()

    def _refresh_list(self):
        for child in self.persona_listbox.winfo_children():
            child.destroy()

        for key, p in self.personas.items():
            btn = ctk.CTkButton(
                self.persona_listbox, 
                text=f"{p.name} ({key})", 
                anchor="w",
                fg_color="transparent",
                text_color=("gray10", "gray85"),
                hover_color=("#D1D1D1", "#3D3D3D"),
                command=lambda k=key: self._load_persona(k)
            )
            btn.pack(fill="x", pady=2)

    def _clear_editor(self):
        self.key_entry.configure(state="disabled")
        self.key_entry.delete(0, "end")
        self.name_entry.delete(0, "end")
        self.desc_entry.delete(0, "end")
        self.inst_text.delete("1.0", "end")
        self.del_btn.configure(state="disabled")

    def _load_persona(self, key: str):
        p = self.personas[key]
        self.key_entry.configure(state="normal")
        self.key_entry.delete(0, "end")
        self.key_entry.insert(0, p.key)
        self.key_entry.configure(state="disabled")
        
        self.name_entry.delete(0, "end")
        self.name_entry.insert(0, p.name)
        
        self.desc_entry.delete(0, "end")
        self.desc_entry.insert(0, p.description)
        
        self.inst_text.delete("1.0", "end")
        self.inst_text.insert("1.0", p.system_instruction)
        
        self.del_btn.configure(state="normal")

    def _add_new_persona(self):
        self._clear_editor()
        self.key_entry.configure(state="normal")
        self.key_entry.insert(0, "nouveau_persona")
        self.name_entry.insert(0, "Nouveau Persona")
        self.del_btn.configure(state="disabled")
        self.key_entry.focus_set()

    def _apply_changes(self):
        key = self.key_entry.get().strip()
        name = self.name_entry.get().strip()
        desc = self.desc_entry.get().strip()
        inst = self.inst_text.get("1.0", "end-1c").strip()

        if not key or not name:
            return

        # If it's a new persona, the key might have been edited
        self.personas[key] = Persona(key=key, name=name, description=desc, system_instruction=inst)
        self._refresh_list()
        self._clear_editor()

    def _delete_persona(self):
        key = self.key_entry.get().strip()
        if key in self.personas:
            del self.personas[key]
            self._refresh_list()
            self._clear_editor()

    def _save_to_disk(self):
        self.config.save_personas(self.personas)
        self.on_save_callback(self.personas)
        self.destroy()
