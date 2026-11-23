from pathlib import Path
from src.export import MarkdownExporter
from src.ui.chat_renderer import (
    build_agent_bubble,
    build_system_message,
    build_user_bubble,
    render_markdown_html,
)


def test_markdown_exporter_creates_file(tmp_path: Path):
    history = [
        {"role": "Utilisateur", "content": "Bonjour"},
        {"role": "Gemini", "content": "Salut !"},
    ]
    out_file = MarkdownExporter.export(
        history=history,
        persona_name="Assistant",
        provider_name="Gemini",
        output_dir=tmp_path,
    )
    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "Assistant" in content
    assert "Bonjour" in content
    assert "Salut !" in content


def test_chat_renderer_escapes_html_injection():
    user_html = build_user_bubble("<script>alert(1)</script>", [Path("a<b>c.txt")])
    assert "<script>" not in user_html
    assert "&lt;script&gt;" in user_html
    assert "&lt;b&gt;" in user_html

    sys_html = build_system_message("Agent <b>bad</b>")
    assert "<b>bad</b>" not in sys_html
    assert "&lt;b&gt;bad&lt;/b&gt;" in sys_html

    agent_html = build_agent_bubble("Gemini", "<img src=x>", "**gras** et <script>x</script>")
    assert "<img src=x>" not in agent_html
    assert "<script>" not in agent_html
    assert "<strong>gras</strong>" in agent_html


def test_render_markdown_supports_code_and_tables():
    md = "```python\nx = 1\n```\n\n| A | B |\n|---|---|\n| 1 | 2 |"
    rendered = render_markdown_html(md)
    assert "<pre>" in rendered
    assert "<table>" in rendered
