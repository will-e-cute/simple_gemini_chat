import sys
from typing import Dict, Optional
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, 
    QTextEdit, QPushButton, QListWidget, QListWidgetItem, QWidget, QFrame
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont

from src.config import Persona

class PersonaEditorWindow(QDialog):
    def __init__(self, parent, config, on_save_callback):
        super().__init__(parent)
        self.parent = parent
        self.config = config
        self.on_save_callback = on_save_callback
        
        # Load current personas from parent
        self.personas: Dict[str, Persona] = self.parent.personas.copy()
        
        self.setWindowTitle("Édition des Personas")
        self.resize(800, 600)
        
        self._setup_style()
        self._init_ui()
        self._refresh_list()
        self._clear_editor()

    def _setup_style(self):
        self.setStyleSheet("""
            QDialog { background-color: #1E1E1E; color: #E0E0E0; }
            QLabel { font-size: 13px; }
            QLineEdit, QTextEdit { 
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
            QPushButton#DeleteButton { background-color: #C0392B; }
            QPushButton#DeleteButton:hover { background-color: #A93226; }
            
            QListWidget { 
                background-color: #252526; 
                border: 1px solid #333333; 
                color: white; 
                font-size: 13px; 
            }
            QListWidget::item:selected { background-color: #3E3E42; }
        """)

    def _init_ui(self) -> None:
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(15)

        # --- LEFT PANEL: List of Personas ---
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        list_label = QLabel("Personas")
        list_label.setStyleSheet("font-weight: bold; font-size: 15px;")
        left_layout.addWidget(list_label)

        self.persona_list = QListWidget()
        self.persona_list.itemClicked.connect(self._load_persona)
        left_layout.addWidget(self.persona_list)

        self.add_btn = QPushButton("+ Ajouter")
        self.add_btn.clicked.connect(self._add_new_persona)
        left_layout.addWidget(self.add_btn)
        
        main_layout.addWidget(left_panel, 1)

        # --- RIGHT PANEL: Editor ---
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(10)

        # Key
        right_layout.addWidget(QLabel("Clé (ID unique, non modifiable après création) :"))
        self.key_entry = QLineEdit()
        self.key_entry.setReadOnly(True)
        right_layout.addWidget(self.key_entry)

        # Name
        right_layout.addWidget(QLabel("Nom :"))
        self.name_entry = QLineEdit()
        right_layout.addWidget(self.name_entry)

        # Description
        right_layout.addWidget(QLabel("Description :"))
        self.desc_entry = QLineEdit()
        right_layout.addWidget(self.desc_entry)

        # Instructions
        right_layout.addWidget(QLabel("Instructions Système :"))
        self.inst_text = QTextEdit()
        right_layout.addWidget(self.inst_text)

        # Buttons
        btn_layout = QHBoxLayout()
        self.del_btn = QPushButton("Supprimer")
        self.del_btn.setObjectName("DeleteButton")
        self.del_btn.setEnabled(False)
        self.del_btn.clicked.connect(self._delete_persona)
        
        self.apply_btn = QPushButton("Appliquer")
        self.apply_btn.clicked.connect(self._apply_changes)
        
        btn_layout.addWidget(self.del_btn)
        btn_layout.addWidget(self.apply_btn)
        right_layout.addLayout(btn_layout)

        right_layout.addStretch()
        main_layout.addWidget(right_panel, 2)

        # Global Save
        self.global_save_btn = QPushButton("💾 Sauvegarder tout sur disque")
        self.global_save_btn.setStyleSheet("background-color: green; color: white;")
        self.global_save_btn.clicked.connect(self._save_to_disk)
        
        # We put the global save button at the bottom of the dialog
        outer_layout = QVBoxLayout(self)
        outer_layout.addLayout(main_layout)
        
        save_container = QWidget()
        save_layout = QHBoxLayout(save_container)
        save_layout.addWidget(self.global_save_btn, alignment=Qt.AlignCenter)
        outer_layout.addWidget(save_container)

    def _refresh_list(self):
        self.persona_list.clear()
        for key, p in self.personas.items():
            item = QListWidgetItem(f"{p.name} ({key})")
            item.setData(Qt.UserRole, key)
            self.persona_list.addItem(item)

    def _clear_editor(self):
        self.key_entry.clear()
        self.name_entry.clear()
        self.desc_entry.clear()
        self.inst_text.clear()
        self.del_btn.setEnabled(False)

    def _load_persona(self, item):
        key = item.data(Qt.UserRole)
        p = self.personas[key]
        
        self.key_entry.setText(p.key)
        self.name_entry.setText(p.name)
        self.desc_entry.setText(p.description)
        self.inst_text.setPlainText(p.system_instruction)
        
        self.del_btn.setEnabled(True)

    def _add_new_persona(self):
        self._clear_editor()
        self.key_entry.setReadOnly(False)
        self.key_entry.setText("nouveau_persona")
        self.name_entry.setText("Nouveau Persona")
        self.key_entry.setFocus()

    def _apply_changes(self):
        key = self.key_entry.text().strip()
        name = self.name_entry.text().strip()
        desc = self.desc_entry.text().strip()
        inst = self.inst_text.toPlainText().strip()

        if not key or not name:
            return

        self.personas[key] = Persona(key=key, name=name, description=desc, system_instruction=inst)
        self.key_entry.setReadOnly(True)
        self._refresh_list()
        self._clear_editor()

    def _delete_persona(self):
        key = self.key_entry.text().strip()
        if key in self.personas:
            del self.personas[key]
            self._refresh_list()
            self._clear_editor()

    def _save_to_disk(self):
        self.config.save_personas(self.personas)
        self.on_save_callback(self.personas)
        self.accept()
