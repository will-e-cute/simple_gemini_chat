pub mod gemini;
pub mod ollama;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HistoryEntry {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrivacyMode {
    CloudGemini,
    LocalOllama,
    RemoteOllamaUnencrypted { base_url: String },
}

#[derive(Debug, Clone, Default)]
pub struct StreamOutcome {
    pub text: String,
    pub cancelled: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ServiceInitReport {
    pub is_ready: bool,
    pub message: String,
    pub models: Vec<String>,
}
