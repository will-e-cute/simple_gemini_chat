use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use indexmap::IndexMap;
use regex::Regex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const BUNDLED_PERSONAS_EXAMPLE_JSON: &str =
    include_str!("../../../config/personas.example.json");

static TEMP_DIRECTIVE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?im)^\s*TEMPERATURE\s*:\s*([0-9]*\.?[0-9]+)\s*$").unwrap());
static TOP_P_DIRECTIVE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?im)^\s*TOP_P\s*:\s*([0-9]*\.?[0-9]+)\s*$").unwrap());
static PERSONA_KEY_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Za-z0-9_-]+$").unwrap());

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("Fichier de personas introuvable: {0}")]
    NotFound(PathBuf),
    #[error("Erreur E/S sur {0}: {1}")]
    Io(PathBuf, #[source] std::io::Error),
    #[error("Erreur JSON dans {0}: {1}")]
    Json(String, #[source] serde_json::Error),
    #[error("{0}")]
    InvalidFormat(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProviderKind {
    Gemini,
    Ollama,
}

impl ProviderKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            ProviderKind::Gemini => "Gemini",
            ProviderKind::Ollama => "Ollama",
        }
    }

    pub fn from_name(name: &str) -> Self {
        if name.trim().eq_ignore_ascii_case("ollama") {
            ProviderKind::Ollama
        } else {
            ProviderKind::Gemini
        }
    }
}

impl fmt::Display for ProviderKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Persona {
    pub key: String,
    pub name: String,
    pub description: String,
    pub system_instruction: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
}

impl Persona {
    pub fn new(
        key: impl Into<String>,
        name: impl Into<String>,
        description: impl Into<String>,
        system_instruction: impl Into<String>,
    ) -> Self {
        Self {
            key: key.into(),
            name: name.into(),
            description: description.into(),
            system_instruction: system_instruction.into(),
            temperature: None,
            top_p: None,
        }
    }

    pub fn with_params(mut self, temperature: Option<f64>, top_p: Option<f64>) -> Self {
        self.temperature = temperature;
        self.top_p = top_p;
        self
    }

    pub fn effective_temperature(&self, default: f64) -> f64 {
        if let Some(explicit) = self.temperature.filter(|v| v.is_finite()) {
            return explicit.clamp(0.0, 2.0);
        }
        if let Some(caps) = TEMP_DIRECTIVE_RE.captures(&self.system_instruction) {
            if let Some(m) = caps.get(1) {
                if let Ok(parsed) = m.as_str().parse::<f64>() {
                    if parsed.is_finite() {
                        return parsed.clamp(0.0, 2.0);
                    }
                }
            }
        }
        default
    }

    pub fn effective_top_p(&self) -> Option<f64> {
        if let Some(explicit) = self.top_p.filter(|v| v.is_finite()) {
            return Some(explicit.clamp(0.0, 1.0));
        }
        if let Some(caps) = TOP_P_DIRECTIVE_RE.captures(&self.system_instruction) {
            if let Some(m) = caps.get(1) {
                if let Ok(parsed) = m.as_str().parse::<f64>() {
                    if parsed.is_finite() {
                        return Some(parsed.clamp(0.0, 1.0));
                    }
                }
            }
        }
        None
    }
}

pub fn parse_bounded_float_value(
    val: Option<&serde_json::Value>,
    min_val: f64,
    max_val: f64,
) -> Option<f64> {
    let v = val?;
    let parsed = match v {
        serde_json::Value::Null | serde_json::Value::Bool(_) => return None,
        serde_json::Value::Number(n) => n.as_f64()?,
        serde_json::Value::String(s) => s.trim().replace(',', ".").parse::<f64>().ok()?,
        _ => return None,
    };
    if !parsed.is_finite() {
        return None;
    }
    Some(parsed.clamp(min_val, max_val))
}

pub fn is_valid_persona_key(key: &str) -> bool {
    !key.is_empty() && PERSONA_KEY_RE.is_match(key)
}

pub fn generate_unique_persona_key(existing: &IndexMap<String, Persona>, base: &str) -> String {
    if !existing.contains_key(base) {
        return base.to_string();
    }
    let mut idx = 2usize;
    loop {
        let candidate = format!("{base}_{idx}");
        if !existing.contains_key(&candidate) {
            return candidate;
        }
        idx += 1;
    }
}

pub fn parse_optional_float_input(
    raw: &str,
    min_val: f64,
    max_val: f64,
    label: &str,
) -> Result<Option<f64>, String> {
    let text = raw.trim().replace(',', ".");
    if text.is_empty() {
        return Ok(None);
    }
    let value: f64 = text
        .parse()
        .map_err(|_| format!("{label} doit être un nombre valide."))?;
    if !value.is_finite() || value < min_val || value > max_val {
        return Err(format!(
            "{label} doit être compris entre {min_val} et {max_val}."
        ));
    }
    Ok(Some(value))
}

fn has_workspace_markers(dir: &Path) -> bool {
    dir.join(".env").is_file() || dir.join("config").is_dir()
}

pub fn resolve_project_root_from(exe_dir: Option<&Path>, cwd: Option<&Path>) -> PathBuf {
    if let Some(dir) = exe_dir {
        if has_workspace_markers(dir) {
            return dir.to_path_buf();
        }
        for ancestor in dir.ancestors().skip(1).take(3) {
            if has_workspace_markers(ancestor) {
                return ancestor.to_path_buf();
            }
        }
    }

    if let Some(dir) = cwd {
        for ancestor in dir.ancestors().take(4) {
            if has_workspace_markers(ancestor) {
                return ancestor.to_path_buf();
            }
        }
    }

    exe_dir
        .map(Path::to_path_buf)
        .or_else(|| cwd.map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn resolve_project_root() -> PathBuf {
    let exe_path = std::env::current_exe().ok();
    let exe_dir = exe_path.as_deref().and_then(Path::parent);
    let cwd = std::env::current_dir().ok();
    resolve_project_root_from(exe_dir, cwd.as_deref())
}

#[derive(Debug, Serialize)]
struct StoredPersona<'a> {
    name: &'a str,
    description: &'a str,
    system_instruction: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AppConfig {
    pub project_root: PathBuf,
    pub api_key: String,
    pub gemini_model: String,
    pub ollama_base_url: String,
    pub ollama_model: String,
    pub default_provider: String,
    pub config_dir: PathBuf,
    pub personas_path: PathBuf,
    pub last_load_warning: Option<String>,
    pub allow_bundled_fallback: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl AppConfig {
    pub fn new() -> Self {
        let project_root = resolve_project_root();
        let env_path = project_root.join(".env");
        let _ = dotenvy::from_path(&env_path);
        Self::from_env_map(&project_root, None, true)
    }

    pub fn from_env_map(
        project_root: &Path,
        overrides: Option<&HashMap<String, String>>,
        allow_bundled_fallback: bool,
    ) -> Self {
        let get_var = |key: &str, default: &str| -> String {
            if let Some(map) = overrides {
                if let Some(val) = map.get(key) {
                    return val.trim().to_string();
                }
            }
            std::env::var(key)
                .map(|v| v.trim().to_string())
                .unwrap_or_else(|_| default.to_string())
        };

        let config_dir = project_root.join("config");
        let personas_path = config_dir.join("personas.json");

        Self {
            project_root: project_root.to_path_buf(),
            api_key: get_var("GEMINI_API_KEY", ""),
            gemini_model: get_var("GEMINI_MODEL", "gemini-3.8-flash"),
            ollama_base_url: get_var("OLLAMA_BASE_URL", "http://localhost:11434"),
            ollama_model: get_var("OLLAMA_MODEL", "llama3"),
            default_provider: get_var("DEFAULT_PROVIDER", "gemini").to_lowercase(),
            config_dir,
            personas_path,
            last_load_warning: None,
            allow_bundled_fallback,
        }
    }

    pub fn with_config_dir(config_dir: PathBuf) -> Self {
        let project_root = config_dir
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| config_dir.clone());
        let personas_path = config_dir.join("personas.json");
        Self {
            project_root,
            api_key: String::new(),
            gemini_model: "gemini-3.8-flash".to_string(),
            ollama_base_url: "http://localhost:11434".to_string(),
            ollama_model: "llama3".to_string(),
            default_provider: "gemini".to_string(),
            config_dir,
            personas_path,
            last_load_warning: None,
            allow_bundled_fallback: false,
        }
    }

    pub fn default_provider_kind(&self) -> ProviderKind {
        ProviderKind::from_name(&self.default_provider)
    }

    pub fn parse_personas_json(
        raw: &str,
        source_name: &str,
    ) -> Result<IndexMap<String, Persona>, ConfigError> {
        let root: IndexMap<String, serde_json::Value> = serde_json::from_str(raw)
            .map_err(|e| ConfigError::Json(source_name.to_string(), e))?;

        let mut personas = IndexMap::new();
        for (key, val) in root {
            let Some(obj) = val.as_object() else {
                continue;
            };
            let name = obj
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or(&key)
                .to_string();
            let description = obj
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let system_instruction = obj
                .get("system_instruction")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let temperature = parse_bounded_float_value(obj.get("temperature"), 0.0, 2.0);
            let top_p = parse_bounded_float_value(obj.get("top_p"), 0.0, 1.0);

            personas.insert(
                key.clone(),
                Persona {
                    key,
                    name,
                    description,
                    system_instruction,
                    temperature,
                    top_p,
                },
            );
        }

        if personas.is_empty() {
            return Err(ConfigError::InvalidFormat(format!(
                "Aucun persona valide trouvé dans {source_name}."
            )));
        }

        Ok(personas)
    }

    fn parse_personas_file(path: &Path) -> Result<IndexMap<String, Persona>, ConfigError> {
        let content =
            fs::read_to_string(path).map_err(|e| ConfigError::Io(path.to_path_buf(), e))?;
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("personas.json");
        Self::parse_personas_json(&content, name)
    }

    fn load_fallback_personas(&self) -> Result<IndexMap<String, Persona>, ConfigError> {
        let example_path = self.config_dir.join("personas.example.json");
        if example_path.exists() {
            return Self::parse_personas_file(&example_path);
        }
        if self.allow_bundled_fallback {
            return Self::parse_personas_json(
                BUNDLED_PERSONAS_EXAMPLE_JSON,
                "personas.example.json",
            );
        }
        Err(ConfigError::NotFound(self.personas_path.clone()))
    }

    pub fn load_personas(&mut self) -> Result<IndexMap<String, Persona>, ConfigError> {
        self.last_load_warning = None;
        if self.personas_path.exists() {
            match Self::parse_personas_file(&self.personas_path) {
                Ok(personas) => return Ok(personas),
                Err(exc) => {
                    let fallback = self.load_fallback_personas()?;
                    let filename = self
                        .personas_path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("personas.json");
                    self.last_load_warning = Some(format!(
                        "Fichier {filename} corrompu ({exc}) ; chargement de personas.example.json par défaut."
                    ));
                    return Ok(fallback);
                }
            }
        }

        self.load_fallback_personas()
    }

    pub fn save_personas(&self, personas: &IndexMap<String, Persona>) -> Result<(), ConfigError> {
        let parent = self
            .personas_path
            .parent()
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent).map_err(|e| ConfigError::Io(parent.to_path_buf(), e))?;

        let mut payload: IndexMap<&str, StoredPersona<'_>> = IndexMap::new();
        for (key, p) in personas {
            payload.insert(
                key.as_str(),
                StoredPersona {
                    name: &p.name,
                    description: &p.description,
                    system_instruction: &p.system_instruction,
                    temperature: p.temperature,
                    top_p: p.top_p,
                },
            );
        }

        let mut tmp_file = tempfile::Builder::new()
            .prefix(".personas_")
            .suffix(".tmp")
            .tempfile_in(parent)
            .map_err(|e| ConfigError::Io(self.personas_path.clone(), e))?;

        serde_json::to_writer_pretty(tmp_file.as_file_mut(), &payload)
            .map_err(|e| ConfigError::Json("personas.json".to_string(), e))?;
        tmp_file
            .as_file_mut()
            .flush()
            .map_err(|e| ConfigError::Io(self.personas_path.clone(), e))?;
        tmp_file
            .as_file()
            .sync_all()
            .map_err(|e| ConfigError::Io(self.personas_path.clone(), e))?;

        tmp_file
            .persist(&self.personas_path)
            .map_err(|e| ConfigError::Io(self.personas_path.clone(), e.error))?;

        Ok(())
    }
}
