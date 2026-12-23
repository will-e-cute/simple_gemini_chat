use std::path::PathBuf;

use pulldown_cmark::{html as cmark_html, CodeBlockKind, Event, Options, Parser, Tag, TagEnd};
use url::Url;

pub fn escape_html_raw(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            _ => out.push(ch),
        }
    }
    out
}

pub fn escape_html(text: &str) -> String {
    escape_html_raw(text).replace('\n', "<br>")
}

fn is_safe_http_url(raw_url: &str) -> bool {
    let trimmed = raw_url.trim();
    match Url::parse(trimmed) {
        Ok(parsed) => {
            let scheme = parsed.scheme();
            (scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https"))
                && parsed.host_str().is_some_and(|h| !h.is_empty())
        }
        Err(_) => false,
    }
}

pub fn render_markdown_html(text: &str) -> String {
    let options = Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH;
    let parser = Parser::new_ext(text, options);

    let mut sanitized_events: Vec<Event<'_>> = Vec::new();
    let mut in_image = false;
    let mut image_alt = String::new();
    let mut link_allowed_stack: Vec<bool> = Vec::new();

    for event in parser {
        if in_image {
            match event {
                Event::End(TagEnd::Image) => {
                    in_image = false;
                    let alt = image_alt.trim();
                    let placeholder = if alt.is_empty() {
                        "[Image bloquée]".to_string()
                    } else {
                        format!("[Image bloquée : {alt}]")
                    };
                    image_alt.clear();
                    sanitized_events.push(Event::Text(placeholder.into()));
                }
                Event::Text(t) | Event::Code(t) => image_alt.push_str(&t),
                Event::SoftBreak | Event::HardBreak => image_alt.push(' '),
                _ => {}
            }
            continue;
        }

        match event {
            Event::Start(Tag::Image { .. }) => {
                in_image = true;
                image_alt.clear();
            }
            Event::Start(Tag::Link {
                link_type,
                dest_url,
                title,
                id,
            }) => {
                let allowed = is_safe_http_url(&dest_url);
                link_allowed_stack.push(allowed);
                if allowed {
                    sanitized_events.push(Event::Start(Tag::Link {
                        link_type,
                        dest_url,
                        title,
                        id,
                    }));
                }
            }
            Event::End(TagEnd::Link) => {
                if link_allowed_stack.pop().unwrap_or(false) {
                    sanitized_events.push(Event::End(TagEnd::Link));
                }
            }
            Event::Html(raw) | Event::InlineHtml(raw) => {
                sanitized_events.push(Event::Text(raw));
            }
            Event::SoftBreak => {
                sanitized_events.push(Event::HardBreak);
            }
            Event::Start(Tag::CodeBlock(CodeBlockKind::Fenced(lang))) => {
                sanitized_events.push(Event::Start(Tag::CodeBlock(CodeBlockKind::Fenced(lang))));
            }
            other => sanitized_events.push(other),
        }
    }

    let mut html_out = String::new();
    cmark_html::push_html(&mut html_out, sanitized_events.into_iter());
    html_out
}

pub fn build_user_bubble(text: &str, files: &[PathBuf]) -> String {
    let file_summary = if files.is_empty() {
        String::new()
    } else {
        let escaped_names: Vec<String> = files
            .iter()
            .map(|p| {
                let name = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or_default();
                escape_html_raw(name)
            })
            .collect();
        format!(
            "<div class=\"user-files\">📎 <i>Fichiers : {}</i></div>",
            escaped_names.join(", ")
        )
    };

    let body = if text.is_empty() {
        file_summary
    } else {
        format!("{file_summary}{}", escape_html(text))
    };

    format!(
        "<div class=\"bubble-row user-row\"><div class=\"user-bubble\">{body}</div></div>"
    )
}

pub fn build_agent_bubble(
    provider: &str,
    persona: &str,
    text: &str,
    is_streaming: bool,
) -> String {
    let rendered = if text.is_empty() {
        "<i>Génération en cours...</i>".to_string()
    } else {
        render_markdown_html(text)
    };
    let cursor_html = if is_streaming && !text.is_empty() {
        " <span class=\"stream-cursor\">▍</span>"
    } else {
        ""
    };
    format!(
        "<div class=\"bubble-row agent-row\">\
            <div class=\"agent-header\">🤖 {} <span class=\"agent-persona\">[{}]</span></div>\
            <div class=\"agent-bubble\">{rendered}{cursor_html}</div>\
         </div>",
        escape_html_raw(provider),
        escape_html_raw(persona)
    )
}

pub fn build_system_message(text: &str) -> String {
    format!(
        "<div class=\"system-row\"><span class=\"system-pill\">{}</span></div>",
        escape_html_raw(text)
    )
}
