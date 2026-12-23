use std::path::PathBuf;

use chrono::{Local, TimeZone};
use tempfile::TempDir;

use ai_agent_studio::core::export::MarkdownExporter;
use ai_agent_studio::core::llm::HistoryEntry;
use ai_agent_studio::core::markdown::{
    build_agent_bubble, build_system_message, build_user_bubble, render_markdown_html,
};

#[test]
fn test_markdown_exporter_creates_file() {
    let tmp = TempDir::new().unwrap();
    let history = vec![
        HistoryEntry {
            role: "Utilisateur".to_string(),
            content: "Bonjour".to_string(),
        },
        HistoryEntry {
            role: "Gemini".to_string(),
            content: "Salut !".to_string(),
        },
    ];
    let out_file =
        MarkdownExporter::export(&history, "Assistant", "Gemini", Some(tmp.path()), None).unwrap();
    assert!(out_file.exists());
    let content = std::fs::read_to_string(&out_file).unwrap();
    assert!(content.contains("Assistant"));
    assert!(content.contains("Bonjour"));
    assert!(content.contains("Salut !"));
}

#[test]
fn test_markdown_exporter_avoids_same_second_overwrite() {
    let tmp = TempDir::new().unwrap();
    let fixed_dt = Local.with_ymd_and_hms(2026, 11, 30, 12, 0, 0).unwrap();
    let history = vec![HistoryEntry {
        role: "Utilisateur".to_string(),
        content: "Test".to_string(),
    }];

    let first = MarkdownExporter::export_with_timestamp(
        &history,
        "Assistant",
        "Gemini",
        Some(tmp.path()),
        None,
        fixed_dt,
    )
    .unwrap();
    let second = MarkdownExporter::export_with_timestamp(
        &history,
        "Assistant",
        "Gemini",
        Some(tmp.path()),
        None,
        fixed_dt,
    )
    .unwrap();

    assert_ne!(first, second);
    assert_eq!(first.file_name().unwrap(), "chat_20261130_120000.md");
    assert_eq!(second.file_name().unwrap(), "chat_20261130_120000_1.md");
    assert!(first.exists() && second.exists());
}

#[test]
fn test_chat_renderer_escapes_html_injection() {
    let user_html = build_user_bubble("<script>alert(1)</script>", &[PathBuf::from("a<b>c.txt")]);
    assert!(!user_html.contains("<script>"));
    assert!(user_html.contains("&lt;script&gt;"));
    assert!(user_html.contains("&lt;b&gt;"));

    let sys_html = build_system_message("Agent <b>bad</b>");
    assert!(!sys_html.contains("<b>bad</b>"));
    assert!(sys_html.contains("&lt;b&gt;bad&lt;/b&gt;"));

    let agent_html = build_agent_bubble("Gemini", "<img src=x>", "**gras** et <script>x</script>", false);
    assert!(!agent_html.contains("<img src=x>"));
    assert!(!agent_html.contains("<script>"));
    assert!(agent_html.contains("<strong>gras</strong>"));
}

#[test]
fn test_render_markdown_blocks_images_and_unsafe_links() {
    let md = "![secret](file:///C:/Windows/win.ini)\n\
              ![noalt](https://evil.test/x.png)\n\
              [bad](javascript:alert(1))\n\
              [local](file:///C:/secret.txt)\n\
              [ok](https://example.com/docs)";

    let rendered = render_markdown_html(md);
    assert!(!rendered.to_ascii_lowercase().contains("<img"));
    assert!(rendered.contains("[Image bloquée : secret]"));
    assert!(rendered.contains("[Image bloquée : noalt]"));
    assert!(!rendered.to_ascii_lowercase().contains("javascript:"));
    assert!(!rendered.to_ascii_lowercase().contains("file:///"));
    assert!(rendered.contains("bad"));
    assert!(rendered.contains("local"));
    assert!(rendered.contains("<a href=\"https://example.com/docs\">ok</a>"));
}

#[test]
fn test_render_markdown_supports_code_generics_and_tables() {
    let md = "```rust\nlet x: Vec<String> = vec![];\n```\n\n| A | B |\n|---|---|\n| 1 | 2 |";
    let rendered = render_markdown_html(md);
    assert!(rendered.contains("<pre>"));
    assert!(rendered.contains("Vec&lt;String&gt;"));
    assert!(rendered.contains("<table>"));
}

#[cfg(feature = "desktop")]
#[test]
fn test_splash_jpg_is_embedded_as_data_uri() {
    let uri = ai_agent_studio::ui::splash::splash_data_uri();
    assert!(uri.starts_with("data:image/jpeg;base64,"));
    assert!(uri.len() > 30_000);
}
