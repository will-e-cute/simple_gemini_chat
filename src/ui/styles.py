MAIN_STYLESHEET = """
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
    padding: 10px;
}

/* Floating Input Pill */
#InputPill {
    background-color: #22242A;
    border: 1px solid #2F3238;
    border-radius: 20px;
    padding: 4px 8px;
}

QPlainTextEdit#MessageInput {
    background-color: transparent;
    border: none;
    padding: 6px 8px;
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

QPushButton#StopBtn {
    background-color: #C0392B;
    color: #FFFFFF;
    font-size: 14px;
    border-radius: 18px;
    padding: 6px 14px;
    min-width: 36px;
    min-height: 36px;
}
QPushButton#StopBtn:hover {
    background-color: #E74C3C;
}

/* Bottom status bar */
#BottomBar {
    background-color: #0078D4;
    color: #FFFFFF;
    font-weight: 600;
    font-size: 12px;
    padding: 4px 14px;
}
"""
