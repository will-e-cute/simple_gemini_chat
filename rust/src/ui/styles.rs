pub const APP_CSS: &str = r#"
* {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
}

html, body, #main {
    width: 100%;
    height: 100%;
    overflow: hidden;
    background-color: #18191C;
    color: #E3E5E8;
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, Arial, sans-serif;
    font-size: 13.5px;
}

.splash-screen {
    width: 100vw;
    height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    background-color: #18191C;
    overflow: hidden;
    user-select: none;
}

.splash-img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    pointer-events: none;
}

.app-root {
    display: flex;
    flex-direction: column;
    width: 100vw;
    height: 100vh;
    background-color: #18191C;
}

.content-splitter {
    display: flex;
    flex: 1 1 auto;
    min-height: 0;
    overflow: hidden;
}

/* Sidebar */
.sidebar {
    width: 280px;
    min-width: 280px;
    background-color: #121315;
    border-right: 1px solid #232529;
    padding: 16px 14px 14px 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    overflow-y: auto;
}

.sidebar-header {
    display: flex;
    align-items: center;
    gap: 10px;
    padding-bottom: 12px;
    border-bottom: 1px solid #232529;
}

.avatar-icon {
    width: 32px;
    height: 32px;
    border-radius: 16px;
    background-color: #0078D4;
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 14px;
    flex-shrink: 0;
}

.sidebar-title {
    font-weight: 700;
    font-size: 16px;
    color: #FFFFFF;
}

.icon-btn {
    margin-left: auto;
    width: 28px;
    height: 28px;
    background: transparent;
    border: none;
    color: #9BA1A6;
    font-size: 13px;
    border-radius: 6px;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
}

.icon-btn:hover {
    background-color: #1E2024;
    color: #FFFFFF;
}

.section-label {
    font-size: 12px;
    font-weight: 600;
    color: #72767D;
    margin-top: 2px;
}

.search-box {
    width: 100%;
    background-color: #1E2024;
    border: 1px solid #2C2E33;
    border-radius: 8px;
    padding: 8px 12px;
    color: #FFFFFF;
    font-size: 13px;
    outline: none;
}

.search-box:focus {
    border-color: #0078D4;
    background-color: #23252A;
}

.persona-list {
    flex: 1 1 auto;
    min-height: 120px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 4px;
}

.persona-item {
    width: 100%;
    text-align: left;
    background: transparent;
    border: none;
    color: #9BA1A6;
    padding: 10px 14px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.persona-item:hover:not(:disabled) {
    background-color: #1E2024;
    color: #FFFFFF;
}

.persona-item.selected {
    background-color: #0078D4;
    color: #FFFFFF;
    font-weight: 600;
}

.persona-item:disabled {
    opacity: 0.6;
    cursor: not-allowed;
}

.new-chat-btn {
    background-color: #1E2024;
    color: #E3E5E8;
    border: 1px dashed #3A3D44;
    padding: 9px 12px;
    font-size: 13px;
    font-weight: 600;
    border-radius: 8px;
    cursor: pointer;
    text-align: center;
}

.new-chat-btn:hover:not(:disabled) {
    background-color: #272A30;
    border-color: #0078D4;
    color: #FFFFFF;
}

.new-chat-btn:disabled {
    opacity: 0.5;
    cursor: not-allowed;
}

.sidebar-sep {
    height: 1px;
    background-color: #232529;
    border: none;
    margin: 2px 0;
}

.field-label {
    font-size: 11px;
    color: #72767D;
    font-weight: 600;
}

.model-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.refresh-btn {
    width: 22px;
    height: 22px;
    background: transparent;
    border: none;
    color: #9BA1A6;
    font-size: 13px;
    border-radius: 6px;
    cursor: pointer;
}

.refresh-btn:hover:not(:disabled) {
    background-color: #1E2024;
    color: #FFFFFF;
}

.refresh-btn:disabled {
    opacity: 0.45;
    cursor: not-allowed;
}

.combo-select {
    width: 100%;
    background-color: #1E2024;
    border: 1px solid #2C2E33;
    border-radius: 8px;
    padding: 7px 10px;
    color: #FFFFFF;
    font-size: 13px;
    outline: none;
}

.combo-select:hover:not(:disabled) {
    border-color: #3E4249;
}

.combo-select:disabled {
    opacity: 0.55;
    cursor: not-allowed;
}

.sidebar-action-btn {
    background: transparent;
    color: #9BA1A6;
    border: none;
    text-align: left;
    padding: 8px 12px;
    font-size: 13px;
    font-weight: 500;
    border-radius: 8px;
    cursor: pointer;
}

.sidebar-action-btn:hover:not(:disabled) {
    background-color: #1E2024;
    color: #FFFFFF;
}

.sidebar-action-btn:disabled {
    opacity: 0.5;
    cursor: not-allowed;
}

/* Main Chat Container */
.chat-container {
    flex: 1 1 auto;
    min-width: 0;
    display: flex;
    flex-direction: column;
    background-color: #18191C;
    padding-bottom: 10px;
    gap: 8px;
}

.top-bar {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 10px 16px;
    background-color: #18191C;
    border-bottom: 1px solid #232529;
}

.expand-btn {
    width: 32px;
    height: 32px;
    background: transparent;
    border: none;
    color: #FFFFFF;
    font-size: 18px;
    border-radius: 6px;
    cursor: pointer;
}

.expand-btn:hover {
    background-color: #1E2024;
}

.chat-title {
    font-size: 16px;
    font-weight: 700;
    color: #FFFFFF;
}

.privacy-badge {
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
    white-space: nowrap;
}

.privacy-cloud {
    background-color: #2A2418;
    color: #F5B041;
    border: 1px solid #6E5120;
}

.privacy-local {
    background-color: #172B22;
    color: #58D68D;
    border: 1px solid #245B42;
}

.privacy-remote {
    background-color: #2D2118;
    color: #F39C12;
    border: 1px solid #7E5109;
}

.chat-desc {
    margin-left: auto;
    font-size: 12px;
    color: #9BA1A6;
    text-align: right;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

/* Chat Display */
.chat-display {
    flex: 1 1 auto;
    overflow-y: auto;
    padding: 12px 20px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    user-select: text;
}

.bubble-row {
    margin: 6px 0;
    display: flex;
    flex-direction: column;
}

.user-row {
    align-items: flex-end;
}

.user-bubble {
    background-color: #0078D4;
    color: #FFFFFF;
    border-radius: 12px;
    padding: 10px 14px;
    max-width: 80%;
    word-wrap: break-word;
    line-height: 1.45;
}

.user-files {
    font-size: 12px;
    color: #CFE4FF;
    margin-bottom: 4px;
}

.agent-row {
    align-items: flex-start;
}

.agent-header {
    font-size: 11px;
    font-weight: 600;
    color: #9BA1A6;
    margin-bottom: 4px;
}

.agent-persona {
    color: #4DA6FF;
}

.agent-bubble {
    background-color: #27282D;
    color: #E3E5E8;
    border: 1px solid #33353A;
    border-radius: 10px;
    padding: 12px 14px;
    max-width: 88%;
    word-wrap: break-word;
    line-height: 1.5;
}

.agent-bubble pre {
    background-color: #16171B;
    border: 1px solid #303238;
    border-radius: 6px;
    padding: 8px 10px;
    font-family: 'Cascadia Code', 'Consolas', monospace;
    font-size: 12.5px;
    color: #DCE3EA;
    white-space: pre-wrap;
    margin: 6px 0;
    overflow-x: auto;
}

.agent-bubble code {
    background-color: #1A1C22;
    font-family: 'Cascadia Code', 'Consolas', monospace;
    font-size: 12.5px;
    color: #8CC8FF;
    padding: 1px 4px;
    border-radius: 4px;
}

.agent-bubble pre code {
    background-color: transparent;
    padding: 0;
    color: #DCE3EA;
}

.agent-bubble table {
    border-collapse: collapse;
    margin: 6px 0;
}

.agent-bubble th, .agent-bubble td {
    border: 1px solid #3A3D44;
    padding: 4px 8px;
}

.agent-bubble th {
    background-color: #1E2026;
    color: #FFFFFF;
}

.agent-bubble blockquote {
    border-left: 3px solid #0078D4;
    margin: 6px 0;
    padding-left: 10px;
    color: #B9BDC4;
}

.agent-bubble a {
    color: #4DA6FF;
}

.agent-bubble h1, .agent-bubble h2, .agent-bubble h3, .agent-bubble h4 {
    color: #FFFFFF;
    margin: 8px 0 4px 0;
}

.agent-bubble ul, .agent-bubble ol {
    margin: 4px 0 4px 20px;
}

.agent-bubble p {
    margin: 4px 0;
}

.stream-cursor {
    color: #0078D4;
    font-weight: bold;
}

.system-row {
    text-align: center;
    margin: 8px 0;
}

.system-pill {
    display: inline-block;
    background-color: #1E2024;
    border: 1px solid #2B2D31;
    color: #9BA1A6;
    font-size: 11.5px;
    padding: 4px 12px;
    border-radius: 8px;
}

/* Attachments */
.attachments-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    padding: 0 20px;
}

.attachment-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background-color: #26282E;
    border: 1px solid #36393F;
    border-radius: 12px;
    padding: 3px 8px;
    font-size: 11px;
    color: #E3E5E8;
}

.chip-remove {
    background: transparent;
    border: none;
    color: #A0A4A8;
    font-size: 10px;
    font-weight: bold;
    cursor: pointer;
    padding: 0 2px;
}

.chip-remove:hover {
    color: #FFFFFF;
}

.cloud-attach-note {
    font-size: 11px;
    color: #F5B041;
    font-weight: 600;
}

/* Input Pill */
.input-container {
    padding: 0 20px 4px 20px;
}

.input-pill {
    display: flex;
    align-items: flex-end;
    gap: 6px;
    background-color: #22242A;
    border: 1px solid #2F3238;
    border-radius: 20px;
    padding: 6px 10px;
}

.attach-btn {
    background: transparent;
    border: none;
    color: #9BA1A6;
    font-size: 18px;
    border-radius: 16px;
    padding: 4px 10px;
    cursor: pointer;
    height: 36px;
}

.attach-btn:hover:not(:disabled) {
    background-color: #2D3037;
    color: #FFFFFF;
}

.attach-btn:disabled {
    opacity: 0.45;
    cursor: not-allowed;
}

.message-input {
    flex: 1 1 auto;
    background: transparent;
    border: none;
    outline: none;
    resize: none;
    color: #FFFFFF;
    font-family: inherit;
    font-size: 14px;
    line-height: 1.4;
    padding: 6px 8px;
    min-height: 36px;
    max-height: 130px;
    overflow-y: auto;
}

.send-btn {
    background-color: #0078D4;
    color: #FFFFFF;
    border: none;
    font-size: 15px;
    font-weight: 600;
    border-radius: 18px;
    min-width: 38px;
    height: 36px;
    padding: 0 12px;
    cursor: pointer;
}

.send-btn:hover:not(:disabled) {
    background-color: #1084E3;
}

.send-btn:disabled {
    background-color: #26282D;
    color: #555A60;
    cursor: not-allowed;
}

.stop-btn {
    background-color: #C0392B;
    color: #FFFFFF;
    border: none;
    font-size: 14px;
    font-weight: 600;
    border-radius: 18px;
    min-width: 38px;
    height: 36px;
    padding: 0 12px;
    cursor: pointer;
}

.stop-btn:hover:not(:disabled) {
    background-color: #E74C3C;
}

.stop-btn:disabled {
    background-color: #5C2822;
    color: #AAAAAA;
    cursor: not-allowed;
}

/* Bottom Status Bar */
.bottom-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 5px 14px;
    background-color: #0078D4;
    color: #FFFFFF;
    font-size: 12px;
    font-weight: 600;
}

.bottom-bar.error {
    background-color: #C0392B;
}

/* Modal Persona Editor */
.modal-backdrop {
    position: fixed;
    inset: 0;
    background-color: rgba(0, 0, 0, 0.7);
    display: flex;
    align-items: center;
    justify-content: center;
    z-index: 1000;
}

.modal-dialog {
    width: 840px;
    max-width: 94vw;
    height: 640px;
    max-height: 92vh;
    background-color: #18191C;
    border: 1px solid #383A40;
    border-radius: 10px;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
}

.modal-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.modal-title {
    font-size: 16px;
    font-weight: 700;
    color: #FFFFFF;
}

.modal-body {
    flex: 1 1 auto;
    min-height: 0;
    display: flex;
    gap: 16px;
}

.modal-left {
    width: 260px;
    display: flex;
    flex-direction: column;
    gap: 8px;
}

.modal-persona-list {
    flex: 1 1 auto;
    overflow-y: auto;
    background-color: #1E1F24;
    border: 1px solid #2B2D31;
    border-radius: 6px;
    padding: 4px;
    display: flex;
    flex-direction: column;
    gap: 2px;
}

.modal-persona-item {
    text-align: left;
    background: transparent;
    border: none;
    color: #E0E0E0;
    padding: 8px;
    border-radius: 4px;
    font-size: 13px;
    cursor: pointer;
}

.modal-persona-item:hover {
    background-color: #27282D;
}

.modal-persona-item.selected {
    background-color: #0078D4;
    color: #FFFFFF;
}

.modal-right {
    flex: 1 1 auto;
    display: flex;
    flex-direction: column;
    gap: 8px;
    min-width: 0;
}

.form-input {
    background-color: #27282D;
    border: 1px solid #383A40;
    border-radius: 6px;
    padding: 8px;
    color: #FFFFFF;
    font-size: 13px;
    outline: none;
}

.form-input:read-only {
    background-color: #1E1F24;
    color: #9BA1A6;
}

.form-input:focus:not(:read-only) {
    border-color: #0078D4;
}

.form-row {
    display: flex;
    gap: 12px;
}

.form-col {
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 4px;
}

.form-textarea {
    flex: 1 1 auto;
    min-height: 120px;
    background-color: #27282D;
    border: 1px solid #383A40;
    border-radius: 6px;
    padding: 8px;
    color: #FFFFFF;
    font-family: inherit;
    font-size: 13px;
    resize: none;
    outline: none;
}

.form-textarea:focus {
    border-color: #0078D4;
}

.btn-primary {
    background-color: #0078D4;
    color: #FFFFFF;
    border: none;
    border-radius: 6px;
    padding: 8px 14px;
    font-weight: 600;
    font-size: 13px;
    cursor: pointer;
}

.btn-primary:hover {
    background-color: #1084E3;
}

.btn-secondary {
    background-color: #2B2D31;
    color: #E0E0E0;
    border: 1px solid #383A40;
    border-radius: 6px;
    padding: 8px 14px;
    font-weight: 600;
    font-size: 13px;
    cursor: pointer;
}

.btn-secondary:hover {
    background-color: #383A40;
}

.btn-danger {
    background-color: #D32F2F;
    color: #FFFFFF;
    border: none;
    border-radius: 6px;
    padding: 8px 14px;
    font-weight: 600;
    font-size: 13px;
    cursor: pointer;
}

.btn-danger:hover:not(:disabled) {
    background-color: #B71C1C;
}

.btn-danger:disabled {
    background-color: #333338;
    color: #666666;
    cursor: not-allowed;
}

.btn-save-disk {
    background-color: #2E7D32;
    color: #FFFFFF;
    border: none;
    border-radius: 6px;
    padding: 10px 20px;
    font-weight: 600;
    font-size: 14px;
    cursor: pointer;
    align-self: center;
}

.btn-save-disk:hover {
    background-color: #388E3C;
}

.modal-banner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 8px 12px;
    border-radius: 6px;
    font-size: 12.5px;
    background-color: #2A2418;
    border: 1px solid #6E5120;
    color: #F5B041;
}

.modal-banner.error {
    background-color: #2D1818;
    border-color: #8E2424;
    color: #FF8A80;
}

.banner-actions {
    display: flex;
    gap: 8px;
}

.modal-actions-row {
    display: flex;
    gap: 10px;
    justify-content: flex-end;
}
"#;
