import re
from typing import Dict, Optional
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.config import AppConfig, Persona

_PERSONA_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class PersonaEditorWindow(QDialog):
    def __init__(self, parent, config: AppConfig, on_save_callback):
        super().__init__(parent)
        self.main_window = parent
        self.config = config
        self.on_save_callback = on_save_callback

        self.personas: Dict[str, Persona] = dict(self.main_window.personas)
        self._dirty = False
        self._loading_fields = False

        self.setWindowTitle("Édition des Personas")
        self.setModal(True)
        self.resize(840, 640)

        self._setup_style()
        self._init_ui()
        self._connect_dirty_signals()
        self._refresh_list()
        self._clear_editor()

    def _setup_style(self) -> None:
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
            QLineEdit:read-only {
                background-color: #1E1F24;
                color: #9BA1A6;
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

        right_layout.addWidget(QLabel("Clé (ID unique) :"))
        self.key_entry = QLineEdit()
        self.key_entry.setReadOnly(True)
        right_layout.addWidget(self.key_entry)

        right_layout.addWidget(QLabel("Nom :"))
        self.name_entry = QLineEdit()
        right_layout.addWidget(self.name_entry)

        right_layout.addWidget(QLabel("Description :"))
        self.desc_entry = QLineEdit()
        right_layout.addWidget(self.desc_entry)

        # Temperature & Top P row
        params_layout = QHBoxLayout()
        params_layout.setSpacing(12)

        temp_col = QVBoxLayout()
        temp_col.setSpacing(4)
        temp_col.addWidget(QLabel("Température (0.0 – 2.0, optionnel) :"))
        self.temp_entry = QLineEdit()
        self.temp_entry.setPlaceholderText("Défaut (0.7)")
        temp_col.addWidget(self.temp_entry)

        top_p_col = QVBoxLayout()
        top_p_col.setSpacing(4)
        top_p_col.addWidget(QLabel("Top P (0.0 – 1.0, optionnel) :"))
        self.top_p_entry = QLineEdit()
        self.top_p_entry.setPlaceholderText("Défaut (auto)")
        top_p_col.addWidget(self.top_p_entry)

        params_layout.addLayout(temp_col)
        params_layout.addLayout(top_p_col)
        right_layout.addLayout(params_layout)

        right_layout.addWidget(QLabel("Instructions Système :"))
        self.inst_text = QTextEdit()
        right_layout.addWidget(self.inst_text, 1)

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

        main_layout.addWidget(right_panel, 2)
        outer_layout.addLayout(main_layout, 1)

        # Global Save
        save_container = QWidget()
        save_layout = QHBoxLayout(save_container)
        save_layout.setContentsMargins(0, 8, 0, 0)
        self.global_save_btn = QPushButton("💾 Sauvegarder tout sur disque")
        self.global_save_btn.setStyleSheet(
            "background-color: #2E7D32; color: white; padding: 10px 20px; font-size: 14px;"
        )
        self.global_save_btn.clicked.connect(self._save_to_disk)
        save_layout.addWidget(self.global_save_btn, alignment=Qt.AlignCenter)
        outer_layout.addWidget(save_container)

    def _connect_dirty_signals(self) -> None:
        for line_edit in (
            self.key_entry,
            self.name_entry,
            self.desc_entry,
            self.temp_entry,
            self.top_p_entry,
        ):
            line_edit.textChanged.connect(self._mark_dirty)
        self.inst_text.textChanged.connect(self._mark_dirty)

    def _mark_dirty(self) -> None:
        if not self._loading_fields:
            self._dirty = True

    def _confirm_discard_dirty(self) -> bool:
        if not self._dirty:
            return True
        reply = QMessageBox.question(
            self,
            "Modifications non appliquées",
            "Des modifications n'ont pas été appliquées. Continuer et perdre ces modifications ?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return reply == QMessageBox.Yes

    def _generate_unique_key(self, base: str = "nouveau_persona") -> str:
        if base not in self.personas:
            return base
        idx = 2
        while f"{base}_{idx}" in self.personas:
            idx += 1
        return f"{base}_{idx}"

    def _refresh_list(self) -> None:
        self.persona_list.clear()
        for key, p in self.personas.items():
            item = QListWidgetItem(f"{p.name} ({key})")
            item.setData(Qt.UserRole, key)
            self.persona_list.addItem(item)

    def _clear_editor(self) -> None:
        self._loading_fields = True
        try:
            self.key_entry.setReadOnly(True)
            self.key_entry.clear()
            self.name_entry.clear()
            self.desc_entry.clear()
            self.temp_entry.clear()
            self.top_p_entry.clear()
            self.inst_text.clear()
            self.del_btn.setEnabled(False)
        finally:
            self._loading_fields = False
            self._dirty = False

    def _load_persona(self, item: QListWidgetItem) -> None:
        if not self._confirm_discard_dirty():
            return
        key = item.data(Qt.UserRole)
        p = self.personas[key]

        self._loading_fields = True
        try:
            self.key_entry.setReadOnly(True)
            self.key_entry.setText(p.key)
            self.name_entry.setText(p.name)
            self.desc_entry.setText(p.description)
            self.temp_entry.setText("" if p.temperature is None else str(p.temperature))
            self.top_p_entry.setText("" if p.top_p is None else str(p.top_p))
            self.inst_text.setPlainText(p.system_instruction)
            self.del_btn.setEnabled(True)
        finally:
            self._loading_fields = False
            self._dirty = False

    def _add_new_persona(self) -> None:
        if not self._confirm_discard_dirty():
            return
        self._clear_editor()
        self._loading_fields = True
        try:
            self.key_entry.setReadOnly(False)
            self.key_entry.setText(self._generate_unique_key())
            self.name_entry.setText("Nouveau Persona")
            self.key_entry.setFocus()
            self.key_entry.selectAll()
        finally:
            self._loading_fields = False
            self._dirty = False

    @staticmethod
    def _parse_optional_float(raw: str, min_val: float, max_val: float, label: str) -> Optional[float]:
        text = raw.strip().replace(",", ".")
        if not text:
            return None
        value = float(text)
        if not (min_val <= value <= max_val):
            raise ValueError(f"{label} doit être compris entre {min_val} et {max_val}.")
        return value

    def _apply_changes(self, silent_if_empty: bool = False) -> bool:
        key = self.key_entry.text().strip()
        name = self.name_entry.text().strip()
        desc = self.desc_entry.text().strip()
        inst = self.inst_text.toPlainText().strip()

        if not key and not name and silent_if_empty:
            return True

        if not key or not name:
            QMessageBox.warning(
                self,
                "Champs requis",
                "La clé (ID unique) et le nom du persona sont obligatoires.",
            )
            return False

        if not _PERSONA_KEY_RE.match(key):
            QMessageBox.warning(
                self,
                "Clé invalide",
                "La clé ne doit contenir que des lettres, chiffres, tirets (-) ou underscores (_).",
            )
            return False

        if not self.key_entry.isReadOnly() and key in self.personas:
            reply = QMessageBox.question(
                self,
                "Écraser le persona",
                f"La clé '{key}' existe déjà. Voulez-vous écraser ce persona ?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return False

        try:
            temperature = self._parse_optional_float(self.temp_entry.text(), 0.0, 2.0, "La température")
            top_p = self._parse_optional_float(self.top_p_entry.text(), 0.0, 1.0, "Top P")
        except ValueError as e:
            QMessageBox.warning(self, "Paramètre invalide", str(e))
            return False

        self.personas[key] = Persona(
            key=key,
            name=name,
            description=desc,
            system_instruction=inst,
            temperature=temperature,
            top_p=top_p,
        )
        self.key_entry.setReadOnly(True)
        self._dirty = False
        self._refresh_list()
        if not silent_if_empty:
            self._clear_editor()
        return True

    def _delete_persona(self) -> None:
        key = self.key_entry.text().strip()
        if key not in self.personas:
            return
        if len(self.personas) <= 1:
            QMessageBox.warning(
                self,
                "Suppression impossible",
                "Vous devez conserver au moins un persona.",
            )
            return

        reply = QMessageBox.question(
            self,
            "Supprimer le persona",
            f"Supprimer définitivement le persona '{self.personas[key].name}' ({key}) ?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        del self.personas[key]
        self._dirty = False
        self._refresh_list()
        self._clear_editor()

    def _save_to_disk(self) -> None:
        # Appliquer automatiquement les modifications en cours dans le formulaire
        if not self._apply_changes(silent_if_empty=True):
            return

        try:
            self.config.save_personas(self.personas)
        except OSError as exc:
            QMessageBox.critical(
                self,
                "Erreur de sauvegarde",
                f"Impossible d'enregistrer les personas : {exc}",
            )
            return

        self.on_save_callback(self.personas)
        self.accept()
