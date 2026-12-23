import html
from pathlib import Path
import re
from typing import List
from urllib.parse import urlsplit
import markdown

_IMG_TAG_RE = re.compile(r"<img\b([^>]*)>", re.IGNORECASE)
_ALT_ATTR_RE = re.compile(r"""\balt\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.IGNORECASE)
_LINK_TAG_RE = re.compile(r"<a\b([^>]*)>(.*?)</a>", re.IGNORECASE | re.DOTALL)
_HREF_ATTR_RE = re.compile(r"""\bhref\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.IGNORECASE)
_ALLOWED_URL_SCHEMES = {"http", "https"}

CHAT_DOCUMENT_CSS = """
<style>
body {
    color: #E3E5E8;
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 13.5px;
}
pre {
    background-color: #16171B;
    border: 1px solid #303238;
    padding: 8px 10px;
    font-family: 'Cascadia Code', 'Consolas', monospace;
    font-size: 12.5px;
    color: #DCE3EA;
    white-space: pre-wrap;
}
code {
    background-color: #1A1C22;
    font-family: 'Cascadia Code', 'Consolas', monospace;
    font-size: 12.5px;
    color: #8CC8FF;
    padding: 1px 4px;
}
pre code {
    background-color: transparent;
    padding: 0;
    color: #DCE3EA;
}
table {
    border-collapse: collapse;
    margin: 6px 0;
}
th, td {
    border: 1px solid #3A3D44;
    padding: 4px 8px;
}
th {
    background-color: #1E2026;
    color: #FFFFFF;
}
blockquote {
    border-left: 3px solid #0078D4;
    margin: 6px 0;
    padding-left: 10px;
    color: #B9BDC4;
}
a {
    color: #4DA6FF;
}
h1, h2, h3, h4 {
    color: #FFFFFF;
    margin: 8px 0 4px 0;
}
ul, ol {
    margin: 4px 0;
}
</style>
"""


def escape_html(text: str) -> str:
    """Échappe le HTML et convertit les retours à la ligne."""
    return html.escape(text).replace("\n", "<br>")


def _sanitize_rendered_html(rendered: str) -> str:
    """Neutralise les balises <img> et liens non-HTTP(S) générés par le parser Markdown."""

    def replace_img(match: re.Match[str]) -> str:
        attrs = match.group(1)
        alt_match = _ALT_ATTR_RE.search(attrs)
        alt_text = (
            (alt_match.group(1) if alt_match.group(1) is not None else alt_match.group(2) or "").strip()
            if alt_match
            else ""
        )
        if alt_text:
            return f"[Image bloquée : {alt_text}]"
        return "[Image bloquée]"

    def replace_link(match: re.Match[str]) -> str:
        attrs, inner = match.group(1), match.group(2)
        href_match = _HREF_ATTR_RE.search(attrs)
        if not href_match:
            return inner
        raw_href = href_match.group(1) if href_match.group(1) is not None else href_match.group(2)
        decoded_href = html.unescape(raw_href or "").strip()
        try:
            parsed = urlsplit(decoded_href)
        except ValueError:
            return inner
        if parsed.scheme.lower() in _ALLOWED_URL_SCHEMES and parsed.netloc:
            return match.group(0)
        return inner

    sanitized = _IMG_TAG_RE.sub(replace_img, rendered)
    return _LINK_TAG_RE.sub(replace_link, sanitized)


def render_markdown_html(text: str) -> str:
    """Convertit du Markdown (réponse IA) en HTML sécurisé pour QTextEdit."""
    # Échapper le HTML brut éventuellement présent avant parsing Markdown
    safe_source = html.escape(text, quote=False)
    rendered = markdown.markdown(
        safe_source,
        extensions=["fenced_code", "tables", "nl2br"],
    )
    return _sanitize_rendered_html(rendered)


def build_user_bubble(text: str, files: List[Path]) -> str:
    file_summary = ""
    if files:
        escaped_names = ", ".join(html.escape(f.name) for f in files)
        file_summary = (
            f"<div style='font-size:12px; color:#CFE4FF; margin-bottom:4px;'>"
            f"📎 <i>Fichiers : {escaped_names}</i></div>"
        )

    body = f"{file_summary}{escape_html(text)}" if text else file_summary
    return f"""
    <div style="margin: 10px 0; text-align: right;">
        <table align="right" cellpadding="10" cellspacing="0"
               style="background-color: #0078D4; color: #FFFFFF; border-radius: 12px; max-width: 80%;">
            <tr><td style="border: none; text-align: left; color: #FFFFFF;">{body}</td></tr>
        </table>
    </div>
    <div style="clear: both;"></div>
    """


def build_agent_bubble(provider: str, persona: str, text: str, is_streaming: bool = False) -> str:
    rendered = render_markdown_html(text) if text else "<i>Génération en cours...</i>"
    cursor_html = " <span style='color:#0078D4;'>▍</span>" if is_streaming and text else ""
    return f"""
    <div style="margin: 10px 0; text-align: left;">
        <div style="font-size: 11px; font-weight: 600; color: #9BA1A6; margin-bottom: 4px;">
            🤖 {html.escape(provider)} <span style="color:#4DA6FF;">[{html.escape(persona)}]</span>
        </div>
        <table cellpadding="12" cellspacing="0"
               style="background-color: #27282D; color: #E3E5E8; border: 1px solid #33353A; max-width: 88%;">
            <tr><td style="border: none; color: #E3E5E8;">{rendered}{cursor_html}</td></tr>
        </table>
    </div>
    """


def build_system_message(text: str) -> str:
    return f"""
    <div style="text-align: center; margin: 10px 0;">
        <span style="background-color: #1E2024; border: 1px solid #2B2D31; color: #9BA1A6;
                     font-size: 11.5px; padding: 4px 12px;">
            {html.escape(text)}
        </span>
    </div>
    """


def wrap_chat_document(blocks: List[str], trailing_block: str = "") -> str:
    content = "".join(blocks) + trailing_block
    return f"<html><head>{CHAT_DOCUMENT_CSS}</head><body>{content}</body></html>"
