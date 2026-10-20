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
            QDialog { background-color: #18191C; color: #E0E0E0; font-family: 'Segoe UI', Arial, sans-serif; }
            QLabel { font-size: 13px; color: #CCCCCC; }
            QLineEdit, QTextEdit { 
                background-color: #27282D; 
                border: 1px solid #383A40; 
                border-radius: 6px; 
                padding: 8px; 
                color: #FFFFFF; 
                font-size: 13px;
            }
            QLineEdit:focus, QTextEdit:focus {
                border: 1px solid #0078D4;
            }
            QPushButton { 
                background-color: #0078D4; 
                color: white;
                border: none; 
                border-radius: 6px; 
                padding: 8px 14px; 
                font-weight: 600; 
                font-size: 13px;
            }
            QPushButton:hover { background-color: #1084E3; }
            QPushButton#SecondaryButton { background-color: #2B2D31; color: #E0E0E0; border: 1px solid #383A40; }
            QPushButton#SecondaryButton:hover { background-color: #383A40; }
            QPushButton#DeleteButton { background-color: #D32F2F; color: white; }
            QPushButton#DeleteButton:hover { background-color: #B71C1C; }
            QPushButton#DeleteButton:disabled { background-color: #333338; color: #666666; }
            
            QListWidget { 
                background-color: #1E1F24; 
                border: 1px solid #2B2D31; 
                border-radius: 6px;
                color: #E0E0E0; 
                font-size: 13px; 
                padding: 4px;
            }
            QListWidget::item {
                padding: 8px;
                border-radius: 4px;
                margin-bottom: 2px;
            }
            QListWidget::item:hover {
                background-color: #27282D;
            }
            QListWidget::item:selected { 
                background-color: #0078D4; 
                color: white;
            }
        """)

    def _init_ui(self) -> None:
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(16, 16, 16, 16)
        outer_layout.setSpacing(12)

        main_layout = QHBoxLayout()
        main_layout.setSpacing(16)

        # --- LEFT PANEL: List of Personas ---
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)
        
        list_label = QLabel("Personas")
        list_label.setStyleSheet("font-weight: bold; font-size: 15px; color: #FFFFFF;")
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
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)

        # Key
        right_layout.addWidget(QLabel("Clé (ID unique) :"))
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

        outer_layout.addLayout(main_layout)

        # Global Save
        save_container = QWidget()
        save_layout = QHBoxLayout(save_container)
        save_layout.setContentsMargins(0, 8, 0, 0)
        self.global_save_btn = QPushButton("💾 Sauvegarder tout sur disque")
        self.global_save_btn.setStyleSheet("background-color: #2E7D32; color: white; padding: 10px 20px; font-size: 14px;")
        self.global_save_btn.clicked.connect(self._save_to_disk)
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
