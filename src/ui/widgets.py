from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QPlainTextEdit, QTextEdit


class SafeChatDisplay(QTextEdit):
    """QTextEdit sécurisé empêchant tout chargement de ressource locale ou distante."""

    def loadResource(self, resource_type: int, name: QUrl):  # type: ignore[override]
        return None


class ChatInputEdit(QPlainTextEdit):
    """Zone de saisie multi-lignes : Entrée envoie, Maj+Entrée insère un saut de ligne."""

    submit_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("MessageInput")
        self.setPlaceholderText("Écrivez votre message... (Maj+Entrée pour nouvelle ligne)")
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setTabChangesFocus(True)
        self._min_height = 38
        self._max_height = 130
        self.setFixedHeight(self._min_height)
        self.textChanged.connect(self._adjust_height)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            if event.modifiers() & Qt.ShiftModifier:
                super().keyPressEvent(event)
            else:
                event.accept()
                self.submit_requested.emit()
            return
        super().keyPressEvent(event)

    def _adjust_height(self) -> None:
        doc_height = int(self.document().size().height())
        line_height = self.fontMetrics().lineSpacing()
        target = max(self._min_height, min(self._max_height, doc_height * line_height + 16))
        self.setFixedHeight(target)
