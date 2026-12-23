use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use regex::Regex;
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

use crate::core::config::Persona;
use crate::core::files::{FileProcessError, FileProcessor, ATTACHED_FILE_SAFETY_NOTE};
use crate::core::llm::{HistoryEntry, StreamOutcome};

pub const DEFAULT_GEMINI_MODEL: &str = "gemini-3.8-flash";
pub const DEFAULT_GEMINI_FALLBACK_MODELS: &[&str] = &[
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
];
pub const DEFAULT_GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com";
pub const MEDIA_CHAR_ESTIMATE: usize = 2_000;
const CHAT_HTTP_TIMEOUT_SECS: u64 = 120;
const PROBE_HTTP_TIMEOUT_SECS: u64 = 10;
const PROBE_MIN_WAIT_SECS: f64 = 3.5;
const PROBE_MAX_WAIT_SECS: f64 = 8.0;
const PROBE_MAX_WORKERS: usize = 32;
const MAX_CONTEXT_CHARS: usize = 200_000;

const EXCLUDED_MODEL_TOKENS: &[&str] = &[
    "embedding",
    "tts",
    "-image",
    "imagen",
    "veo",
    "lyria",
    "transcribe",
    "nano-banana",
    "robotics",
    "computer-use",
    "deep-research",
    "omni",
    "antigravity",
    "aqa",
];

static ZERO_QUOTA_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\blimit\s*:\s*0\b").unwrap());
static MODEL_VERSION_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:gemini|gemma)-(\d+)(?:\.(\d+))?").unwrap());

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiInlineData {
    pub mime_type: String,
    pub data: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum GeminiPart {
    Text {
        text: String,
    },
    InlineData {
        #[serde(rename = "inlineData")]
        inline_data: GeminiInlineData,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeminiTurn {
    pub role: String,
    #[serde(default)]
    pub parts: Vec<GeminiPart>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiGenerationConfig {
    pub temperature: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ModelsListResponse {
    #[serde(default)]
    models: Vec<ModelListItem>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ModelListItem {
    #[serde(default)]
    name: String,
    #[serde(default)]
    supported_generation_methods: Option<Vec<String>>,
    #[serde(default)]
    supported_actions: Option<Vec<String>>,
    #[serde(default, rename = "supported_actions")]
    supported_actions_snake: Option<Vec<String>>,
}

impl ModelListItem {
    fn supports_generate_content(&self) -> bool {
        let check = |list: &Option<Vec<String>>| -> bool {
            list.as_ref()
                .is_some_and(|v| v.iter().any(|a| a == "generateContent"))
        };
        check(&self.supported_generation_methods)
            || check(&self.supported_actions)
            || check(&self.supported_actions_snake)
    }
}

#[derive(Debug, Deserialize)]
struct ErrorEnvelope {
    error: Option<ErrorBody>,
}

#[derive(Debug, Deserialize)]
struct ErrorBody {
    code: Option<u16>,
    message: Option<String>,
    status: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiResponseJson {
    #[serde(default)]
    pub prompt_feedback: Option<PromptFeedbackJson>,
    #[serde(default)]
    pub candidates: Option<Vec<CandidateJson>>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PromptFeedbackJson {
    #[serde(default)]
    pub block_reason: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CandidateJson {
    #[serde(default)]
    pub content: Option<CandidateContentJson>,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct CandidateContentJson {
    #[serde(default)]
    pub parts: Vec<CandidatePartJson>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct CandidatePartJson {
    #[serde(default)]
    pub text: Option<String>,
}

pub struct PreparedGeminiStream {
    http_client: reqwest::Client,
    url: String,
    api_key: String,
    payload: serde_json::Value,
    pub user_turn: GeminiTurn,
}

impl PreparedGeminiStream {
    pub async fn run<F>(self, cancel: CancellationToken, mut on_chunk: F) -> StreamOutcome
    where
        F: FnMut(&str) + Send,
    {
        let mut outcome = StreamOutcome::default();

        let send_fut = self
            .http_client
            .post(&self.url)
            .header("x-goog-api-key", &self.api_key)
            .json(&self.payload)
            .timeout(Duration::from_secs(CHAT_HTTP_TIMEOUT_SECS))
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
                    } else {
                        outcome.error = Some(format!("[Erreur API Gemini]: {err}"));
                    }
                    return outcome;
                }
            }
        };

        let status = response.status();
        if !status.is_success() {
            let body = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    outcome.cancelled = true;
                    return outcome;
                }
                b = response.text() => b.unwrap_or_default()
            };
            let msg = GeminiService::format_http_error(status.as_u16(), &body);
            outcome.error = Some(format!("[Erreur API Gemini]: {msg}"));
            return outcome;
        }

        let mut byte_stream = response.bytes_stream();
        let mut sse_buf: Vec<u8> = Vec::new();
        let mut data_lines: Vec<String> = Vec::new();
        let mut raw_fallback_lines: Vec<String> = Vec::new();
        let mut last_resp: Option<GeminiResponseJson> = None;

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
                            sse_buf.extend_from_slice(&bytes);
                            while let Some(pos) = sse_buf.iter().position(|&b| b == b'\n') {
                                let raw_line: Vec<u8> = sse_buf.drain(..=pos).collect();
                                let line = String::from_utf8_lossy(&raw_line)
                                    .trim_end_matches(['\r', '\n'])
                                    .to_string();

                                if line.is_empty() {
                                    if !data_lines.is_empty() {
                                        let event_payload = data_lines.join("\n");
                                        data_lines.clear();
                                        if let Err(err_msg) = Self::process_sse_json(
                                            &event_payload,
                                            &mut last_resp,
                                            &mut outcome,
                                            &mut on_chunk,
                                        ) {
                                            outcome.error = Some(err_msg);
                                            return outcome;
                                        }
                                    }
                                    continue;
                                }

                                if let Some(stripped) = line.strip_prefix("data:") {
                                    let payload_part = stripped.strip_prefix(' ').unwrap_or(stripped);
                                    data_lines.push(payload_part.to_string());
                                } else if !line.starts_with(':') {
                                    raw_fallback_lines.push(line);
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
                            } else {
                                outcome.error = Some(format!("[Erreur API Gemini]: {err}"));
                            }
                            return outcome;
                        }
                        None => {
                            if !sse_buf.is_empty() {
                                let rem = String::from_utf8_lossy(&sse_buf)
                                    .trim_end_matches(['\r', '\n'])
                                    .to_string();
                                if let Some(stripped) = rem.strip_prefix("data:") {
                                    let payload_part = stripped.strip_prefix(' ').unwrap_or(stripped);
                                    data_lines.push(payload_part.to_string());
                                } else if !rem.trim().is_empty() {
                                    raw_fallback_lines.push(rem);
                                }
                            }
                            if !data_lines.is_empty() {
                                let event_payload = data_lines.join("\n");
                                data_lines.clear();
                                if let Err(err_msg) = Self::process_sse_json(
                                    &event_payload,
                                    &mut last_resp,
                                    &mut outcome,
                                    &mut on_chunk,
                                ) {
                                    outcome.error = Some(err_msg);
                                    return outcome;
                                }
                            } else if !raw_fallback_lines.is_empty() && outcome.text.is_empty() {
                                let raw_joined = raw_fallback_lines.join("\n");
                                if let Ok(env) = serde_json::from_str::<ErrorEnvelope>(&raw_joined) {
                                    if let Some(err) = env.error {
                                        outcome.error = Some(format!(
                                            "[Erreur API Gemini]: {} {}",
                                            err.code.unwrap_or(500),
                                            err.message.unwrap_or_default()
                                        ));
                                        return outcome;
                                    }
                                }
                            }

                            if cancel.is_cancelled() {
                                outcome.cancelled = true;
                                return outcome;
                            }

                            if outcome.text.is_empty() && outcome.error.is_none() {
                                let diag = GeminiService::describe_empty_or_blocked_response(
                                    last_resp.as_ref(),
                                );
                                outcome.text = diag.clone();
                                on_chunk(&diag);
                            }
                            return outcome;
                        }
                    }
                }
            }
        }
    }

    fn process_sse_json<F>(
        raw_json: &str,
        last_resp: &mut Option<GeminiResponseJson>,
        outcome: &mut StreamOutcome,
        on_chunk: &mut F,
    ) -> Result<(), String>
    where
        F: FnMut(&str) + Send,
    {
        let trimmed = raw_json.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return Ok(());
        }

        if let Ok(env) = serde_json::from_str::<ErrorEnvelope>(trimmed) {
            if let Some(err) = env.error {
                return Err(format!(
                    "[Erreur API Gemini]: {} {}",
                    err.code.unwrap_or(500),
                    err.message.unwrap_or_else(|| "Erreur inconnue".to_string())
                ));
            }
        }

        let parsed: GeminiResponseJson = serde_json::from_str(trimmed)
            .map_err(|e| format!("[Erreur API Gemini]: Réponse JSON invalide ({e})"))?;

        let text = GeminiService::extract_response_text(&parsed);
        *last_resp = Some(parsed);
        if !text.is_empty() {
            outcome.text.push_str(&text);
            on_chunk(&text);
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct GeminiService {
    pub api_key: String,
    pub model_name: String,
    pub base_url: String,
    pub current_persona: Option<Persona>,
    pub chat_started: bool,
    pub turns: Vec<GeminiTurn>,
    cached_models: Option<Vec<String>>,
    http_client: reqwest::Client,
}

impl GeminiService {
    pub fn new(api_key: impl Into<String>, model_name: impl Into<String>) -> Self {
        let model = model_name.into();
        let effective_model = if model.is_empty() {
            DEFAULT_GEMINI_MODEL.to_string()
        } else {
            model
        };
        let http_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        Self {
            api_key: api_key.into().trim().to_string(),
            model_name: effective_model,
            base_url: DEFAULT_GEMINI_BASE_URL.to_string(),
            current_persona: None,
            chat_started: false,
            turns: Vec::new(),
            cached_models: None,
            http_client,
        }
    }

    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    pub fn provider_name(&self) -> String {
        format!("Gemini ({})", self.model_name)
    }

    pub fn fallback_models(&self) -> Vec<String> {
        let mut models: Vec<String> = DEFAULT_GEMINI_FALLBACK_MODELS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        if !self.model_name.is_empty() && !models.contains(&self.model_name) {
            models.insert(0, self.model_name.clone());
        }
        models
    }

    pub fn is_chat_model(model_name: &str) -> bool {
        let lower = model_name.to_ascii_lowercase();
        if !(lower.starts_with("gemini-") || lower.starts_with("gemma-")) {
            return false;
        }
        !EXCLUDED_MODEL_TOKENS.iter().any(|tok| lower.contains(tok))
    }

    pub fn sort_models(models: Vec<String>) -> Vec<String> {
        type SortKey = (u8, u8, i32, i32, u8, u8, usize);
        let mut keyed: Vec<(SortKey, String)> = models
            .into_iter()
            .enumerate()
            .map(|(index, name)| {
                let lower = name.to_ascii_lowercase();
                let is_gemma = u8::from(lower.starts_with("gemma-"));
                let is_latest_alias = u8::from(lower.ends_with("-latest"));
                let (major, minor) = if let Some(caps) = MODEL_VERSION_RE.captures(&lower) {
                    let maj = caps
                        .get(1)
                        .and_then(|m| m.as_str().parse::<i32>().ok())
                        .unwrap_or(0);
                    let min = caps
                        .get(2)
                        .and_then(|m| m.as_str().parse::<i32>().ok())
                        .unwrap_or(0);
                    (maj, min)
                } else {
                    (0, 0)
                };
                let is_preview = u8::from(lower.contains("preview") || lower.contains("-exp"));
                let is_lite = u8::from(lower.contains("lite"));
                (
                    (
                        is_gemma,
                        is_latest_alias,
                        -major,
                        -minor,
                        is_preview,
                        is_lite,
                        index,
                    ),
                    name,
                )
            })
            .collect();

        keyed.sort_by_key(|a| a.0);
        keyed.into_iter().map(|(_, name)| name).collect()
    }

    pub fn is_model_rejection_error(status_code: u16, body: &str) -> bool {
        let upper_status = serde_json::from_str::<ErrorEnvelope>(body)
            .ok()
            .and_then(|e| e.error)
            .and_then(|e| e.status)
            .unwrap_or_default()
            .to_ascii_uppercase();

        if matches!(status_code, 400 | 403 | 404)
            || matches!(
                upper_status.as_str(),
                "INVALID_ARGUMENT" | "PERMISSION_DENIED" | "NOT_FOUND"
            )
        {
            return true;
        }
        if (status_code == 429 || upper_status == "RESOURCE_EXHAUSTED")
            && ZERO_QUOTA_RE.is_match(body)
        {
            return true;
        }
        false
    }

    fn format_http_error(status_code: u16, body: &str) -> String {
        if let Ok(env) = serde_json::from_str::<ErrorEnvelope>(body) {
            if let Some(err) = env.error {
                let code = err.code.unwrap_or(status_code);
                let msg = err.message.unwrap_or_else(|| body.to_string());
                return format!("{code} {msg}");
            }
        }
        format!("HTTP {status_code}: {body}")
    }

    pub async fn fetch_models_from_api(&self) -> Result<Vec<String>, String> {
        if self.api_key.is_empty() {
            return Ok(Vec::new());
        }
        let url = format!("{}/v1beta/models?pageSize=1000", self.base_url);
        let resp = self
            .http_client
            .get(&url)
            .header("x-goog-api-key", &self.api_key)
            .timeout(Duration::from_secs(15))
            .send()
            .await
            .map_err(|e| e.to_string())?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(Self::format_http_error(status.as_u16(), &body));
        }

        let parsed: ModelsListResponse = resp.json().await.map_err(|e| e.to_string())?;
        let mut available = Vec::new();
        let mut seen = HashSet::new();
        for item in parsed.models {
            if !item.supports_generate_content() || item.name.is_empty() {
                continue;
            }
            let clean_name = item.name.trim_start_matches("models/").to_string();
            if Self::is_chat_model(&clean_name) && seen.insert(clean_name.clone()) {
                available.push(clean_name);
            }
        }
        Ok(available)
    }

    async fn probe_model(&self, model_name: &str) -> bool {
        if self.api_key.is_empty() {
            return false;
        }
        let url = format!("{}/v1beta/models/{model_name}:generateContent", self.base_url);
        let body = serde_json::json!({
            "contents": [{"parts": [{"text": "."}]}],
            "generationConfig": {"maxOutputTokens": 1}
        });

        let Ok(resp) = self
            .http_client
            .post(&url)
            .header("x-goog-api-key", &self.api_key)
            .json(&body)
            .timeout(Duration::from_secs(PROBE_HTTP_TIMEOUT_SECS))
            .send()
            .await
        else {
            return true;
        };

        let status = resp.status();
        if status.is_success() {
            return true;
        }
        let text = resp.text().await.unwrap_or_default();
        !Self::is_model_rejection_error(status.as_u16(), &text)
    }

    pub async fn validate_models(
        &self,
        candidates: Vec<String>,
        wait_timeout: Duration,
    ) -> Vec<String> {
        if candidates.is_empty() || self.api_key.is_empty() {
            return candidates;
        }

        let semaphore = Arc::new(Semaphore::new(PROBE_MAX_WORKERS.min(candidates.len())));
        let results = Arc::new(tokio::sync::Mutex::new(
            std::collections::HashMap::<String, bool>::new(),
        ));
        let notify = Arc::new(tokio::sync::Notify::new());
        let remaining = Arc::new(std::sync::atomic::AtomicUsize::new(candidates.len()));

        for model_name in &candidates {
            let permit_pool = Arc::clone(&semaphore);
            let results_ref = Arc::clone(&results);
            let notify_ref = Arc::clone(&notify);
            let remaining_ref = Arc::clone(&remaining);
            let svc = self.clone();
            let name = model_name.clone();

            tokio::spawn(async move {
                let _permit = permit_pool.acquire_owned().await;
                let ok = svc.probe_model(&name).await;
                {
                    let mut guard = results_ref.lock().await;
                    guard.insert(name, ok);
                }
                if remaining_ref.fetch_sub(1, std::sync::atomic::Ordering::SeqCst) == 1 {
                    notify_ref.notify_waiters();
                }
            });
        }

        let _ = tokio::time::timeout(wait_timeout, async {
            while remaining.load(std::sync::atomic::Ordering::SeqCst) > 0 {
                notify.notified().await;
            }
        })
        .await;

        let guard = results.lock().await;
        let valid: Vec<String> = candidates
            .into_iter()
            .filter(|m| *guard.get(m).unwrap_or(&true))
            .collect();
        Self::sort_models(valid)
    }

    async fn fetch_and_validate_models(&self) -> Result<Vec<String>, String> {
        let start = Instant::now();
        let candidates = self.fetch_models_from_api().await?;
        let list_elapsed = start.elapsed().as_secs_f64();
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let wait_secs = (list_elapsed * 8.0).clamp(PROBE_MIN_WAIT_SECS, PROBE_MAX_WAIT_SECS);
        Ok(self
            .validate_models(candidates, Duration::from_secs_f64(wait_secs))
            .await)
    }

    pub async fn get_available_models(&mut self, force_refresh: bool) -> Vec<String> {
        if !force_refresh {
            if let Some(cached) = &self.cached_models {
                return cached.clone();
            }
        }
        if self.api_key.is_empty() {
            return self.fallback_models();
        }
        if let Ok(available) = self.fetch_and_validate_models().await {
            if !available.is_empty() {
                self.cached_models = Some(available.clone());
                return available;
            }
        }
        self.fallback_models()
    }

    pub async fn check_availability(&mut self, force_refresh: bool) -> (bool, String) {
        if self.api_key.is_empty() {
            return (
                false,
                "Clé GEMINI_API_KEY non renseignée dans le fichier .env".to_string(),
            );
        }
        if !force_refresh {
            if let Some(cached) = &self.cached_models {
                return (true, format!("Prêt ({} modèles valides)", cached.len()));
            }
        }

        match self.fetch_and_validate_models().await {
            Ok(available) => {
                if available.is_empty() {
                    self.cached_models = None;
                    return (
                        false,
                        "Aucun modèle de chat Gemini valide accessible avec cette clé API."
                            .to_string(),
                    );
                }
                let count = available.len();
                self.cached_models = Some(available);
                (true, format!("Prêt ({count} modèles valides)"))
            }
            Err(err) => {
                self.cached_models = None;
                (false, format!("Accès API Gemini impossible : {err}"))
            }
        }
    }

    pub fn build_generation_config(&self, persona: Option<&Persona>) -> GeminiGenerationConfig {
        GeminiGenerationConfig {
            temperature: persona.map(|p| p.effective_temperature(0.7)).unwrap_or(0.7),
            top_p: persona.and_then(|p| p.effective_top_p()),
        }
    }

    pub fn start_chat(&mut self, persona: Persona, history: Option<&[HistoryEntry]>) {
        self.current_persona = Some(persona);
        self.turns.clear();
        if self.api_key.is_empty() {
            self.chat_started = false;
            return;
        }
        if let Some(entries) = history {
            for turn in entries {
                let role = if turn.role == "Utilisateur" {
                    "user"
                } else {
                    "model"
                };
                self.turns.push(GeminiTurn {
                    role: role.to_string(),
                    parts: vec![GeminiPart::Text {
                        text: turn.content.clone(),
                    }],
                });
            }
        }
        self.chat_started = true;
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

    pub fn prepare_payload_parts(
        &self,
        message: &str,
        files: &[PathBuf],
        cancel: &CancellationToken,
    ) -> Result<Option<Vec<GeminiPart>>, String> {
        let mut parts: Vec<GeminiPart> = Vec::new();
        let mut text_context_blocks: Vec<String> = Vec::new();

        for fpath in files {
            if cancel.is_cancelled() {
                return Ok(None);
            }
            let is_pdf = fpath
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("pdf"));
            let extract_pdf = !is_pdf;

            let processed =
                FileProcessor::process_file(fpath, extract_pdf).map_err(|e| match e {
                    FileProcessError::NotFound(_)
                    | FileProcessError::NotAFile(_)
                    | FileProcessError::TooLarge { .. }
                    | FileProcessError::Io(_, _) => format!("[Erreur Fichier]: {e}"),
                })?;

            if processed.is_image() || processed.is_pdf() {
                parts.push(GeminiPart::InlineData {
                    inline_data: GeminiInlineData {
                        mime_type: processed.mime_type.clone(),
                        data: processed.base64_str(),
                    },
                });
            } else if let Some(txt) = processed.text_representation {
                text_context_blocks.push(txt);
            }
        }

        if cancel.is_cancelled() {
            return Ok(None);
        }

        let user_msg = message.trim();
        if !text_context_blocks.is_empty() {
            let combined_tabular = text_context_blocks.join("\n\n");
            let final_text = if !user_msg.is_empty() {
                format!(
                    "{ATTACHED_FILE_SAFETY_NOTE}\n\n\
                     {combined_tabular}\n\n\
                     [Instruction de l'utilisateur] :\n{user_msg}"
                )
            } else {
                format!(
                    "{ATTACHED_FILE_SAFETY_NOTE}\n\n\
                     {combined_tabular}\n\n\
                     Veuillez analyser les données ci-dessus."
                )
            };
            parts.push(GeminiPart::Text { text: final_text });
        } else if !user_msg.is_empty() {
            parts.push(GeminiPart::Text {
                text: user_msg.to_string(),
            });
        } else if parts.is_empty() {
            return Err("[Erreur]: Message ou fichier vide.".to_string());
        }

        Ok(Some(parts))
    }

    pub fn extract_response_text(resp: &GeminiResponseJson) -> String {
        let Some(candidates) = &resp.candidates else {
            return String::new();
        };
        let Some(first) = candidates.first() else {
            return String::new();
        };
        let Some(content) = &first.content else {
            return String::new();
        };
        content
            .parts
            .iter()
            .filter_map(|p| p.text.as_deref())
            .collect::<String>()
    }

    pub fn describe_empty_or_blocked_response(resp: Option<&GeminiResponseJson>) -> String {
        let Some(r) = resp else {
            return "[Réponse vide ou bloquée par les filtres de sécurité]".to_string();
        };

        if let Some(pf) = &r.prompt_feedback {
            if let Some(reason) = &pf.block_reason {
                let upper = reason.to_ascii_uppercase();
                if !upper.is_empty() && upper != "BLOCK_REASON_UNSPECIFIED" {
                    return format!("[Requête bloquée par les filtres Gemini : {upper}]");
                }
            }
        }

        if let Some(candidates) = &r.candidates {
            if let Some(first) = candidates.first() {
                if let Some(reason) = &first.finish_reason {
                    let upper = reason.to_ascii_uppercase();
                    if matches!(
                        upper.as_str(),
                        "SAFETY" | "PROHIBITED_CONTENT" | "BLOCKLIST" | "SPII" | "IMAGE_SAFETY"
                    ) {
                        return format!(
                            "[Réponse bloquée par les filtres de sécurité Gemini ({upper})]"
                        );
                    }
                    if upper == "RECITATION" {
                        return "[Réponse bloquée pour risque de récitation de contenu protégé (RECITATION)]".to_string();
                    }
                    if upper == "MAX_TOKENS" {
                        return "[Réponse vide : limite de tokens atteinte avant la génération de texte (MAX_TOKENS)]".to_string();
                    }
                    if !upper.is_empty() && upper != "STOP" && upper != "FINISH_REASON_UNSPECIFIED"
                    {
                        return format!("[Réponse vide (motif : {upper})]");
                    }
                }
            }
        }

        "[Réponse vide ou bloquée par les filtres de sécurité]".to_string()
    }

    fn turn_char_size(turn: &GeminiTurn) -> usize {
        turn.parts
            .iter()
            .map(|p| match p {
                GeminiPart::Text { text } => text.chars().count(),
                GeminiPart::InlineData { .. } => MEDIA_CHAR_ESTIMATE,
            })
            .sum()
    }

    pub fn prune_history_for_turn(&mut self, new_turn: &GeminiTurn) {
        let new_payload_size = Self::turn_char_size(new_turn);
        let sys_size = self
            .current_persona
            .as_ref()
            .map(|p| p.system_instruction.chars().count())
            .unwrap_or(0);

        let mut total_size: usize = sys_size
            + new_payload_size
            + self.turns.iter().map(Self::turn_char_size).sum::<usize>();

        while total_size > MAX_CONTEXT_CHARS && !self.turns.is_empty() {
            let remove_count = 2.min(self.turns.len());
            let removed_size: usize = self.turns[..remove_count]
                .iter()
                .map(Self::turn_char_size)
                .sum();
            self.turns.drain(..remove_count);
            total_size = total_size.saturating_sub(removed_size);
        }

        while self.turns.first().is_some_and(|t| t.role != "user") {
            self.turns.remove(0);
        }
    }

    pub fn prepare_stream(
        &mut self,
        message: &str,
        files: &[PathBuf],
        cancel: &CancellationToken,
    ) -> Result<Option<PreparedGeminiStream>, String> {
        if self.api_key.is_empty() {
            return Err(
                "[Erreur Configuration]: Clé GEMINI_API_KEY non renseignée dans le fichier .env"
                    .to_string(),
            );
        }
        if !self.chat_started {
            return Err(
                "[Erreur Session]: Aucune session active. Sélectionnez un persona.".to_string(),
            );
        }
        if cancel.is_cancelled() {
            return Ok(None);
        }

        let Some(parts) = self.prepare_payload_parts(message, files, cancel)? else {
            return Ok(None);
        };

        let user_turn = GeminiTurn {
            role: "user".to_string(),
            parts,
        };
        self.prune_history_for_turn(&user_turn);

        let mut contents = self.turns.clone();
        contents.push(user_turn.clone());

        let gen_config = self.build_generation_config(self.current_persona.as_ref());
        let mut payload = serde_json::json!({
            "contents": contents,
            "generationConfig": gen_config,
        });
        if let Some(persona) = &self.current_persona {
            if !persona.system_instruction.is_empty() {
                payload["systemInstruction"] = serde_json::json!({
                    "parts": [{"text": persona.system_instruction}]
                });
            }
        }

        let url = format!(
            "{}/v1beta/models/{}:streamGenerateContent?alt=sse",
            self.base_url, self.model_name
        );

        Ok(Some(PreparedGeminiStream {
            http_client: self.http_client.clone(),
            url,
            api_key: self.api_key.clone(),
            payload,
            user_turn,
        }))
    }

    pub fn commit_stream(&mut self, user_turn: GeminiTurn, outcome: &StreamOutcome) {
        if outcome.error.is_some() || (outcome.cancelled && outcome.text.is_empty()) {
            return;
        }
        self.turns.push(user_turn);
        self.turns.push(GeminiTurn {
            role: "model".to_string(),
            parts: vec![GeminiPart::Text {
                text: outcome.text.clone(),
            }],
        });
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
                let user_turn = prepared.user_turn.clone();
                let outcome = prepared.run(cancel, on_chunk).await;
                self.commit_stream(user_turn, &outcome);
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
        for turn in &self.turns {
            let role = if turn.role == "user" {
                "Utilisateur".to_string()
            } else {
                "Gemini".to_string()
            };
            let mut parts_summary = Vec::new();
            for part in &turn.parts {
                match part {
                    GeminiPart::Text { text } => parts_summary.push(text.clone()),
                    GeminiPart::InlineData { inline_data } => {
                        parts_summary.push(format!("[Fichier joint : {}]", inline_data.mime_type));
                    }
                }
            }
            history.push(HistoryEntry {
                role,
                content: parts_summary.join("\n"),
            });
        }
        history
    }
}
