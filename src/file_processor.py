import base64
import mimetypes
from pathlib import Path
from typing import Optional, Union
import pandas as pd


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
CSV_EXTENSIONS = {".csv"}
EXCEL_EXTENSIONS = {".xlsx", ".xls"}
PDF_EXTENSIONS = {".pdf"}

MAX_PDF_TEXT_CHARS = 50000


class ProcessedFile:
    def __init__(
        self,
        path: Path,
        file_type: str,
        mime_type: str,
        raw_bytes: bytes,
        text_representation: Optional[str] = None,
    ) -> None:
        self.path = path
        self.filename = path.name
        self.file_type = file_type  # "image", "pdf", "csv", "excel", "text", "binary"
        self.mime_type = mime_type
        self.raw_bytes = raw_bytes
        self.text_representation = text_representation

    @property
    def is_image(self) -> bool:
        return self.file_type == "image"

    @property
    def is_pdf(self) -> bool:
        return self.file_type == "pdf"

    @property
    def is_tabular(self) -> bool:
        return self.file_type in ("csv", "excel")

    @property
    def base64_str(self) -> str:
        return base64.b64encode(self.raw_bytes).decode("utf-8")

    @property
    def size_display(self) -> str:
        size_bytes = len(self.raw_bytes)
        if size_bytes < 1024:
            return f"{size_bytes} B"
        elif size_bytes < 1024 * 1024:
            return f"{size_bytes / 1024:.1f} KB"
        else:
            return f"{size_bytes / (1024 * 1024):.1f} MB"

    @property
    def badge_label(self) -> str:
        if self.is_image:
            icon = "🖼️"
        elif self.is_pdf:
            icon = "📕"
        elif self.file_type == "csv":
            icon = "📄"
        elif self.file_type == "excel":
            icon = "📊"
        else:
            icon = "📎"
        return f"{icon} {self.filename} ({self.size_display})"


class FileProcessor:
    @staticmethod
    def process_file(file_path: Union[str, Path]) -> ProcessedFile:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Fichier non trouvé : {path}")

        raw_bytes = path.read_bytes()
        ext = path.suffix.lower()

        if ext in IMAGE_EXTENSIONS:
            mime_type, _ = mimetypes.guess_type(str(path))
            if not mime_type or not mime_type.startswith("image/"):
                mime_type = f"image/{ext.lstrip('.')}"
                if mime_type == "image/jpg":
                    mime_type = "image/jpeg"
            return ProcessedFile(
                path=path,
                file_type="image",
                mime_type=mime_type,
                raw_bytes=raw_bytes,
                text_representation=f"[Image attachée : {path.name}]",
            )

        elif ext in PDF_EXTENSIONS:
            extracted_text = FileProcessor._parse_pdf(path)
            return ProcessedFile(
                path=path,
                file_type="pdf",
                mime_type="application/pdf",
                raw_bytes=raw_bytes,
                text_representation=extracted_text,
            )

        elif ext in CSV_EXTENSIONS:
            text_repr = FileProcessor._parse_csv(path)
            return ProcessedFile(
                path=path,
                file_type="csv",
                mime_type="text/csv",
                raw_bytes=raw_bytes,
                text_representation=text_repr,
            )

        elif ext in EXCEL_EXTENSIONS:
            mime_type = (
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                if ext == ".xlsx"
                else "application/vnd.ms-excel"
            )
            text_repr = FileProcessor._parse_excel(path)
            return ProcessedFile(
                path=path,
                file_type="excel",
                mime_type=mime_type,
                raw_bytes=raw_bytes,
                text_representation=text_repr,
            )

        else:
            mime_type, _ = mimetypes.guess_type(str(path))
            text_content = None
            for enc in ("utf-8", "cp1252", "latin-1"):
                try:
                    text_content = raw_bytes.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue

            if text_content is not None:
                return ProcessedFile(
                    path=path,
                    file_type="text",
                    mime_type=mime_type or "text/plain",
                    raw_bytes=raw_bytes,
                    text_representation=f"--- Fichier: {path.name} ---\n```\n{text_content}\n```",
                )
            else:
                return ProcessedFile(
                    path=path,
                    file_type="binary",
                    mime_type=mime_type or "application/octet-stream",
                    raw_bytes=raw_bytes,
                    text_representation=f"[Fichier binaire : {path.name}]",
                )

    @staticmethod
    def _parse_pdf(path: Path) -> str:
        """Extrait le texte d'un PDF via pypdf (utile pour Ollama et les moteurs texte)."""
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            pages_text = []
            for idx, page in enumerate(reader.pages, start=1):
                page_text = (page.extract_text() or "").strip()
                if page_text:
                    pages_text.append(f"[Page {idx}]\n{page_text}")

            if not pages_text:
                return (
                    f"[Document PDF joint : {path.name} — aucun texte extractible "
                    f"(PDF scanné ou image uniquement). Utilisez Gemini pour l'analyse visuelle.]"
                )

            combined = "\n\n".join(pages_text)
            truncated_note = ""
            if len(combined) > MAX_PDF_TEXT_CHARS:
                combined = combined[:MAX_PDF_TEXT_CHARS]
                truncated_note = f"\n... [Texte tronqué à {MAX_PDF_TEXT_CHARS} caractères]"

            return (
                f"--- Document PDF : {path.name} ({len(reader.pages)} page(s)) ---\n"
                f"{combined}{truncated_note}\n"
                f"--- Fin du PDF : {path.name} ---"
            )
        except Exception as e:
            return f"[Erreur lecture PDF {path.name} : {str(e)}]"

    @staticmethod
    def _df_to_markdown(df: pd.DataFrame) -> str:
        try:
            return df.to_markdown(index=False)
        except Exception:
            headers = [str(c) for c in df.columns]
            rows = [[str(val) for val in row] for row in df.values]
            col_widths = [len(h) for h in headers]
            for row in rows:
                for idx, cell in enumerate(row):
                    if idx < len(col_widths):
                        col_widths[idx] = max(col_widths[idx], len(cell))

            sep_line = "| " + " | ".join("-" * max(w, 3) for w in col_widths) + " |"
            header_line = "| " + " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers)) + " |"
            data_lines = [
                "| " + " | ".join(cell.ljust(col_widths[i]) for i, cell in enumerate(row)) + " |"
                for row in rows
            ]
            return "\n".join([header_line, sep_line] + data_lines)

    @staticmethod
    def _parse_csv(path: Path) -> str:
        try:
            df = None
            for encoding in ("utf-8", "latin-1", "cp1252"):
                try:
                    df = pd.read_csv(path, encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue

            if df is None:
                df = pd.read_csv(path)

            rows, cols = df.shape
            preview_limit = 50
            if rows <= preview_limit:
                table_str = FileProcessor._df_to_markdown(df)
                row_note = f"{rows} ligne(s), {cols} colonne(s)"
            else:
                table_str = FileProcessor._df_to_markdown(df.head(preview_limit))
                row_note = f"Affichage des {preview_limit} premières lignes sur {rows} total ({cols} colonnes)"

            return (
                f"--- Données CSV : {path.name} ({row_note}) ---\n"
                f"{table_str}\n"
                f"--- Fin du CSV : {path.name} ---"
            )
        except Exception as e:
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
                return f"--- Fichier CSV (brut) : {path.name} ---\n```csv\n{content}\n```"
            except Exception:
                return f"[Erreur lecture CSV {path.name} : {str(e)}]"

    @staticmethod
    def _parse_excel(path: Path) -> str:
        try:
            with pd.ExcelFile(path) as excel_file:
                sheet_names = excel_file.sheet_names
                parts = [
                    f"--- Classeur Excel : {path.name} ({len(sheet_names)} feuille(s) : {', '.join(sheet_names)}) ---"
                ]

                preview_limit = 40
                for sheet in sheet_names:
                    df = pd.read_excel(excel_file, sheet_name=sheet)
                    rows, cols = df.shape
                    if rows <= preview_limit:
                        table_str = FileProcessor._df_to_markdown(df)
                        note = f"Feuille '{sheet}' ({rows} ligne(s), {cols} colonne(s))"
                    else:
                        table_str = FileProcessor._df_to_markdown(df.head(preview_limit))
                        note = f"Feuille '{sheet}' ({preview_limit} premières lignes sur {rows} total, {cols} colonne(s))"

                    parts.append(f"\n### {note}\n{table_str}")

                parts.append(f"\n--- Fin du classeur Excel : {path.name} ---")
                return "\n".join(parts)
        except Exception as e:
            return f"[Erreur lecture Excel {path.name} : {str(e)}]"
