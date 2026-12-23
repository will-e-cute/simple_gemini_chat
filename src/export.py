from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union
from src.config import PROJECT_ROOT


class MarkdownExporter:
    @staticmethod
    def export(
        history: List[Dict[str, str]],
        persona_name: str,
        provider_name: str = "Gemini",
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Path:
        out_path = Path(output_dir) if output_dir is not None else (PROJECT_ROOT / "exports")
        out_path.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = out_path / f"chat_{timestamp}.md"
        counter = 1
        while filename.exists():
            filename = out_path / f"chat_{timestamp}_{counter}.md"
            counter += 1

        lines = [
            f"# Discussion IA [{provider_name}] - Persona : {persona_name}",
            f"*Date : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n",
            "---",
            "",
        ]

        for msg in history:
            role = msg["role"]
            content = msg["content"]
            lines.append(
                f"### 👤 {role}" if role == "Utilisateur" else f"### 🤖 {role}"
            )
            lines.append(content)
            lines.append("\n---\n")

        with open(filename, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        return filename
