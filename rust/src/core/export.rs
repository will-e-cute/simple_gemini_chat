use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Local};

use crate::core::llm::HistoryEntry;

pub struct MarkdownExporter;

impl MarkdownExporter {
    pub fn export(
        history: &[HistoryEntry],
        persona_name: &str,
        provider_name: &str,
        output_dir: Option<&Path>,
        project_root: Option<&Path>,
    ) -> io::Result<PathBuf> {
        Self::export_with_timestamp(history, persona_name, provider_name, output_dir, project_root, Local::now())
    }

    pub fn export_with_timestamp(
        history: &[HistoryEntry],
        persona_name: &str,
        provider_name: &str,
        output_dir: Option<&Path>,
        project_root: Option<&Path>,
        now: DateTime<Local>,
    ) -> io::Result<PathBuf> {
        let out_path = match output_dir {
            Some(dir) => dir.to_path_buf(),
            None => project_root
                .unwrap_or_else(|| Path::new("."))
                .join("exports"),
        };
        fs::create_dir_all(&out_path)?;

        let timestamp = now.format("%Y%m%d_%H%M%S").to_string();
        let mut filename = out_path.join(format!("chat_{timestamp}.md"));
        let mut counter = 1usize;
        while filename.exists() {
            filename = out_path.join(format!("chat_{timestamp}_{counter}.md"));
            counter += 1;
        }

        let mut lines = vec![
            format!("# Discussion IA [{provider_name}] - Persona : {persona_name}"),
            format!("*Date : {}*\n", now.format("%Y-%m-%d %H:%M:%S")),
            "---".to_string(),
            String::new(),
        ];

        for msg in history {
            if msg.role == "Utilisateur" {
                lines.push(format!("### 👤 {}", msg.role));
            } else {
                lines.push(format!("### 🤖 {}", msg.role));
            }
            lines.push(msg.content.clone());
            lines.push("\n---\n".to_string());
        }

        fs::write(&filename, lines.join("\n"))?;
        Ok(filename)
    }
}
