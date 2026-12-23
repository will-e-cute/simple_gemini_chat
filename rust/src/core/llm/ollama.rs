use std::path::PathBuf;
use std::time::Duration;

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;
use url::Url;

use crate::core::config::Persona;
use crate::core::files::{FileProcessError, FileProcessor, ATTACHED_FILE_SAFETY_NOTE};
use crate::core::llm::{HistoryEntry, PrivacyMode, StreamOutcome};

pub const IMAGE_CHAR_ESTIMATE: usize = 2_000;
const MAX_CONTEXT_CHARS: usize = 32_000;
const CHAT_TIMEOUT_SECS: u64 = 120;
const TAGS_TIMEOUT_SECS: u64 = 2;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OllamaMessage {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct OllamaOptions {
    pub temperature: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct TagsResponse {
    #[serde(default)]
    models: Vec<TagModel>,
}

#[derive(Debug, Deserialize)]
struct TagModel {
    #[serde(default)]
    name: String,
    #[serde(default)]
    capabilities: Vec<String>,
    #[serde(default)]
    details: TagDetails,
}

#[derive(Debug, Default, Deserialize)]
struct TagDetails {
    #[serde(default)]
    family: String,
}

#[derive(Debug, Deserialize)]
struct ChatStreamLine {
    #[serde(default)]
    message: ChatStreamMessage,
}

#[derive(Debug, Default, Deserialize)]
struct ChatStreamMessage {
    #[serde(default)]
    content: String,
}

pub struct PreparedOllamaStream {
    http_client: reqwest::Client,
    url: String,
    payload: serde_json::Value,
}

impl PreparedOllamaStream {
    pub async fn run<F>(self, cancel: CancellationToken, mut on_chunk: F) -> StreamOutcome
    where
        F: FnMut(&str) + Send,
    {
        let mut outcome = StreamOutcome::default();

        let send_fut = self
            .http_client
            .post(&self.url)
            .json(&self.payload)
            .timeout(Duration::from_secs(CHAT_TIMEOUT_SECS))
            .send();

        let response = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                outcome.cancelled = true;
                return outcome;
            }
            res = send_fut => match res {
                Ok(resp) => resp,
                Err(err) => {
                    if cancel.is_cancelled() {
                        outcome.cancelled = true;
                    } else if err.is_timeout() {
                        outcome.error = Some(
                            "[Erreur Ollama]: Le modèle a mis trop de temps à répondre (Timeout)."
                                .to_string(),
                        );
                    } else if err.is_connect() {
                        outcome.error = Some(format!(
                            "[Erreur Ollama]: Impossible de joindre {}. Vérifiez qu'Ollama est en cours d'exécution.",
                            self.url.trim_end_matches("/api/chat")
                        ));
                    } else {
                        outcome.error = Some(format!("[Erreur Ollama]: {err}"));
                    }
                    return outcome;
                }
            }
        };

        if let Err(err) = response.error_for_status_ref() {
            outcome.error = Some(format!("[Erreur Ollama]: {err}"));
            return outcome;
        }

        let mut byte_stream = response.bytes_stream();
        let mut line_buf: Vec<u8> = Vec::new();

        loop {
            tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    outcome.cancelled = true;
                    return outcome;
                }
                next_item = byte_stream.next() => {
                    match next_item {
                        Some(Ok(bytes)) => {
                            line_buf.extend_from_slice(&bytes);
                            while let Some(pos) = line_buf.iter().position(|&b| b == b'\n') {
                                let raw_line: Vec<u8> = line_buf.drain(..=pos).collect();
                                let line_str = String::from_utf8_lossy(&raw_line);
                                let trimmed = line_str.trim();
                                if trimmed.is_empty() {
                                    continue;
                                }
                                match serde_json::from_str::<ChatStreamLine>(trimmed) {
                                    Ok(parsed) => {
                                        if !parsed.message.content.is_empty() {
                                            outcome.text.push_str(&parsed.message.content);
                                            on_chunk(&parsed.message.content);
                                        }
                                    }
                                    Err(err) => {
                                        outcome.error = Some(format!("[Erreur Ollama]: {err}"));
                                        return outcome;
                                    }
                                }
                                if cancel.is_cancelled() {
                                    outcome.cancelled = true;
                                    return outcome;
                                }
                            }
                        }
                        Some(Err(err)) => {
                            if cancel.is_cancelled() {
                                outcome.cancelled = true;
                            } else if err.is_timeout() {
                                outcome.error = Some(
                                    "[Erreur Ollama]: Le modèle a mis trop de temps à répondre (Timeout)."
                                        .to_string(),
                                );
                            } else {
                                outcome.error = Some(format!("[Erreur Ollama]: {err}"));
                            }
                            return outcome;
                        }
                        None => {
                            let trailing = String::from_utf8_lossy(&line_buf).trim().to_string();
                            if !trailing.is_empty() {
                                match serde_json::from_str::<ChatStreamLine>(&trailing) {
                                    Ok(parsed) => {
                                        if !parsed.message.content.is_empty() {
                                            outcome.text.push_str(&parsed.message.content);
                                            on_chunk(&parsed.message.content);
                                        }
                                    }
                                    Err(err) => {
                                        outcome.error = Some(format!("[Erreur Ollama]: {err}"));
                                        return outcome;
                                    }
                                }
                            }
                            if cancel.is_cancelled() {
                                outcome.cancelled = true;
                            }
                            return outcome;
                        }
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct OllamaService {
    pub base_url: String,
    pub model_name: String,
    pub current_persona: Option<Persona>,
    pub messages: Vec<OllamaMessage>,
    http_client: reqwest::Client,
}

impl OllamaService {
    pub fn new(base_url: impl Into<String>, model_name: impl Into<String>) -> Self {
        let base = base_url.into().trim_end_matches('/').to_string();
        let http_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            base_url: base,
            model_name: model_name.into(),
            current_persona: None,
            messages: Vec::new(),
            http_client,
        }
    }

    pub fn provider_name(&self) -> String {
        format!("Ollama ({})", self.model_name)
    }

    pub fn validate_base_url(&self) -> Result<(), String> {
        match Url::parse(&self.base_url) {
            Ok(parsed) => {
                let scheme = parsed.scheme().to_ascii_lowercase();
                if (scheme == "http" || scheme == "https")
                    && parsed.host_str().is_some_and(|h| !h.is_empty())
                {
                    Ok(())
                } else {
                    Err(format!(
                        "URL Ollama invalide : '{}' (schéma http:// ou https:// attendu)",
                        self.base_url
                    ))
                }
            }
            Err(_) => Err(format!(
                "URL Ollama invalide : '{}' (schéma http:// ou https:// attendu)",
                self.base_url
            )),
        }
    }

    pub fn is_remote_unencrypted(&self) -> bool {
        let Ok(parsed) = Url::parse(&self.base_url) else {
            return false;
        };
        let scheme = parsed.scheme().to_ascii_lowercase();
        let host = parsed.host_str().unwrap_or("").to_ascii_lowercase();
        scheme == "http" && !matches!(host.as_str(), "localhost" | "127.0.0.1" | "::1" | "[::1]")
    }

    pub fn privacy_mode(&self) -> PrivacyMode {
        if self.is_remote_unencrypted() {
            PrivacyMode::RemoteOllamaUnencrypted {
                base_url: self.base_url.clone(),
            }
        } else {
            PrivacyMode::LocalOllama
        }
    }

    pub async fn get_available_models(&self) -> Vec<String> {
        if self.validate_base_url().is_err() {
            return vec![self.model_name.clone()];
        }
        let url = format!("{}/api/tags", self.base_url);
        let Ok(resp) = self
            .http_client
            .get(&url)
            .timeout(Duration::from_secs(TAGS_TIMEOUT_SECS))
            .send()
            .await
        else {
            return vec![self.model_name.clone()];
        };

        if !resp.status().is_success() {
            return vec![self.model_name.clone()];
        }

        let Ok(data) = resp.json::<TagsResponse>().await else {
            return vec![self.model_name.clone()];
        };

        let mut models = Vec::new();
        for m in data.models {
            if m.name.is_empty() {
                continue;
            }
            let is_embedding_only =
                m.capabilities.len() == 1 && m.capabilities[0].eq_ignore_ascii_case("embedding");
            let is_rerank = m.name.to_ascii_lowercase().contains("rerank");
            let is_bert = m.details.family.eq_ignore_ascii_case("bert");
            if is_embedding_only || is_rerank || is_bert {
                continue;
            }
            models.push(m.name);
        }

        if models.is_empty() {
            vec![self.model_name.clone()]
        } else {
            models
        }
    }

    pub async fn check_availability(&self) -> (bool, String) {
        if let Err(err) = self.validate_base_url() {
            return (false, err);
        }
        let remote_warning = if self.is_remote_unencrypted() {
            " (Attention : connexion HTTP distante non chiffrée)"
        } else {
            ""
        };
        let url = format!("{}/api/tags", self.base_url);
        match self
            .http_client
            .get(&url)
            .timeout(Duration::from_secs(TAGS_TIMEOUT_SECS))
            .send()
            .await
        {
            Ok(resp) => {
                let status = resp.status();
                if status.is_success() {
                    let models: Vec<String> = match resp.json::<TagsResponse>().await {
                        Ok(data) => data.models.into_iter().map(|m| m.name).collect(),
                        Err(_) => Vec::new(),
                    };
                    let model_found = models.iter().any(|m| {
                        self.model_name == *m
                            || self.model_name == m.split(':').next().unwrap_or("")
                    });
                    if !model_found && !models.is_empty() {
                        return (
                            true,
                            format!(
                                "Ollama connecté (Note: '{}' non trouvé dans {:?}){remote_warning}",
                                self.model_name, models
                            ),
                        );
                    }
                    (true, format!("Prêt{remote_warning}"))
                } else {
                    (
                        false,
                        format!("Ollama a répondu avec le statut {}", status.as_u16()),
                    )
                }
            }
            Err(_) => (
                false,
                format!(
                    "Serveur Ollama non joignable sur {} (lancez l'application Ollama)",
                    self.base_url
                ),
            ),
        }
    }

    pub fn start_chat(&mut self, persona: Persona, history: Option<&[HistoryEntry]>) {
        self.messages.clear();
        if !persona.system_instruction.is_empty() {
            self.messages.push(OllamaMessage {
                role: "system".to_string(),
                content: persona.system_instruction.clone(),
                images: Vec::new(),
            });
        }
        if let Some(entries) = history {
            for turn in entries {
                let role = if turn.role == "Utilisateur" {
                    "user"
                } else {
                    "assistant"
                };
                self.messages.push(OllamaMessage {
                    role: role.to_string(),
                    content: turn.content.clone(),
                    images: Vec::new(),
                });
            }
        }
        self.current_persona = Some(persona);
    }

    pub fn set_model(&mut self, model_name: impl Into<String>, preserve_history: bool) {
        let history = if preserve_history {
            Some(self.get_history())
        } else {
            None
        };
        self.model_name = model_name.into();
        if let Some(persona) = self.current_persona.clone() {
            self.start_chat(persona, history.as_deref());
        }
    }

    pub fn build_options(&self) -> OllamaOptions {
        match &self.current_persona {
            Some(p) => OllamaOptions {
                temperature: p.effective_temperature(0.7),
                top_p: p.effective_top_p(),
            },
            None => OllamaOptions {
                temperature: 0.7,
                top_p: None,
            },
        }
    }

    fn prepare_user_payload(
        &self,
        message: &str,
        files: &[PathBuf],
        cancel: &CancellationToken,
    ) -> Result<Option<OllamaMessage>, String> {
        let mut images_b64 = Vec::new();
        let mut text_context_blocks = Vec::new();

        for fpath in files {
            if cancel.is_cancelled() {
                return Ok(None);
            }
            let processed = FileProcessor::process_file(fpath, true).map_err(|e| match e {
                FileProcessError::NotFound(_)
                | FileProcessError::NotAFile(_)
                | FileProcessError::TooLarge { .. }
                | FileProcessError::Io(_, _) => format!("[Erreur Fichier]: {e}"),
            })?;
            if processed.is_image() {
                images_b64.push(processed.base64_str());
            } else if let Some(txt) = processed.text_representation {
                text_context_blocks.push(txt);
            }
        }

        if cancel.is_cancelled() {
            return Ok(None);
        }

        let user_text = message.trim();
        let final_content = if !text_context_blocks.is_empty() {
            let combined_context = text_context_blocks.join("\n\n");
            if !user_text.is_empty() {
                format!(
                    "{ATTACHED_FILE_SAFETY_NOTE}\n\n\
                     {combined_context}\n\n\
                     [Instruction de l'utilisateur] :\n{user_text}"
                )
            } else {
                format!(
                    "{ATTACHED_FILE_SAFETY_NOTE}\n\n\
                     {combined_context}\n\n\
                     Veuillez analyser les données ci-dessus."
                )
            }
        } else if !user_text.is_empty() {
            user_text.to_string()
        } else if !images_b64.is_empty() {
            "Veuillez analyser cette/ces image(s).".to_string()
        } else {
            return Err("[Erreur]: Message ou fichier vide.".to_string());
        };

        Ok(Some(OllamaMessage {
            role: "user".to_string(),
            content: final_content,
            images: images_b64,
        }))
    }

    pub fn prune_history(&mut self) {
        let total_size = |msgs: &[OllamaMessage]| -> usize {
            msgs.iter()
                .map(|m| m.content.chars().count() + m.images.len() * IMAGE_CHAR_ESTIMATE)
                .sum()
        };

        while total_size(&self.messages) > MAX_CONTEXT_CHARS {
            let start_idx = if self.messages.first().is_some_and(|m| m.role == "system") {
                1
            } else {
                0
            };
            // Ne jamais supprimer le dernier message (message utilisateur courant)
            let removable_count = self.messages.len().saturating_sub(start_idx + 1);
            if removable_count == 0 {
                break;
            }
            let remove_count = 2.min(removable_count);
            self.messages.drain(start_idx..start_idx + remove_count);
        }
    }

    fn rollback_last_user_message(&mut self) {
        if self.messages.last().is_some_and(|m| m.role == "user") {
            self.messages.pop();
        }
    }

    pub fn prepare_stream(
        &mut self,
        message: &str,
        files: &[PathBuf],
        cancel: &CancellationToken,
    ) -> Result<Option<PreparedOllamaStream>, String> {
        if let Err(err) = self.validate_base_url() {
            return Err(format!("[Erreur Configuration]: {err}"));
        }
        if self.current_persona.is_none() {
            return Err("[Erreur Session]: Aucun persona sélectionné.".to_string());
        }
        if cancel.is_cancelled() {
            return Ok(None);
        }

        let Some(user_payload) = self.prepare_user_payload(message, files, cancel)? else {
            return Ok(None);
        };

        self.messages.push(user_payload);
        self.prune_history();

        let url = format!("{}/api/chat", self.base_url);
        let payload = serde_json::json!({
            "model": self.model_name,
            "messages": self.messages,
            "stream": true,
            "options": self.build_options(),
        });

        Ok(Some(PreparedOllamaStream {
            http_client: self.http_client.clone(),
            url,
            payload,
        }))
    }

    pub fn commit_stream(&mut self, outcome: &StreamOutcome) {
        if outcome.error.is_some() || (outcome.cancelled && outcome.text.is_empty()) {
            self.rollback_last_user_message();
        } else {
            self.messages.push(OllamaMessage {
                role: "assistant".to_string(),
                content: outcome.text.clone(),
                images: Vec::new(),
            });
        }
    }

    pub async fn send_message_stream<F>(
        &mut self,
        message: &str,
        files: &[PathBuf],
        cancel: CancellationToken,
        on_chunk: F,
    ) -> StreamOutcome
    where
        F: FnMut(&str) + Send,
    {
        match self.prepare_stream(message, files, &cancel) {
            Ok(Some(prepared)) => {
                let outcome = prepared.run(cancel, on_chunk).await;
                self.commit_stream(&outcome);
                outcome
            }
            Ok(None) => StreamOutcome {
                text: String::new(),
                cancelled: true,
                error: None,
            },
            Err(err_msg) => StreamOutcome {
                text: String::new(),
                cancelled: false,
                error: Some(err_msg),
            },
        }
    }

    pub fn get_history(&self) -> Vec<HistoryEntry> {
        let mut history = Vec::new();
        for msg in &self.messages {
            if msg.role == "system" {
                continue;
            }
            let role = if msg.role == "user" {
                "Utilisateur".to_string()
            } else {
                "Ollama".to_string()
            };
            let content = if !msg.images.is_empty() {
                let img_note = format!("[Image(s) jointe(s) : {}]", msg.images.len());
                if msg.content.is_empty() {
                    img_note
                } else {
                    format!("{img_note}\n{}", msg.content)
                }
            } else {
                msg.content.clone()
            };
            history.push(HistoryEntry { role, content });
        }
        history
    }
}
