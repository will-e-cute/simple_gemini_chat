import base64
import html
import mimetypes
from pathlib import Path
import re
from typing import Optional, Union
import pandas as pd


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
CSV_EXTENSIONS = {".csv"}
EXCEL_EXTENSIONS = {".xlsx", ".xls"}
PDF_EXTENSIONS = {".pdf"}

MAX_FILE_BYTES = 20 * 1024 * 1024  # 20 Mo
MAX_TEXT_CHARS = 50000
MAX_PDF_TEXT_CHARS = MAX_TEXT_CHARS
MAX_EXCEL_SHEETS = 10
CSV_PREVIEW_ROWS = 50
EXCEL_PREVIEW_ROWS = 40

_CLOSING_ATTACHED_TAG_RE = re.compile(r"</\s*attached_file\s*>", re.IGNORECASE)
_BACKTICK_RUN_RE = re.compile(r"`+")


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
        return FileProcessor.format_size(len(self.raw_bytes))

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
    def format_size(size_bytes: int) -> str:
        if size_bytes < 1024:
            return f"{size_bytes} B"
        if size_bytes < 1024 * 1024:
            return f"{size_bytes / 1024:.1f} KB"
        return f"{size_bytes / (1024 * 1024):.1f} MB"

    @staticmethod
    def _is_probably_binary(data: bytes) -> bool:
        sample = data[:8192]
        if not sample:
            return False
        if b"\x00" in sample:
            return True
        control_count = sum(
            1 for b in sample if (b < 32 and b not in (9, 10, 12, 13)) or b == 127
        )
        return (control_count / len(sample)) > 0.15

    @staticmethod
    def _safe_code_fence(content: str) -> str:
        max_run = max((len(m.group(0)) for m in _BACKTICK_RUN_RE.finditer(content)), default=2)
        return "`" * max(3, max_run + 1)

    @staticmethod
    def _wrap_attached_text(filename: str, file_type: str, body: str) -> str:
        safe_name = html.escape(filename, quote=True)
        safe_type = html.escape(file_type, quote=True)
        safe_body = _CLOSING_ATTACHED_TAG_RE.sub("[/attached_file]", body)
        return f'<attached_file name="{safe_name}" type="{safe_type}">\n{safe_body}\n</attached_file>'

    @staticmethod
    def _truncate_text(text: str, limit: Optional[int] = None) -> tuple[str, bool]:
        max_chars = MAX_TEXT_CHARS if limit is None else limit
        if len(text) <= max_chars:
            return text, False
        return (
            f"{text[:max_chars]}\n... [Texte tronqué à {max_chars} caractères]",
            True,
        )

    @staticmethod
    def process_file(file_path: Union[str, Path], extract_pdf_text: bool = True) -> ProcessedFile:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Fichier non trouvé : {path}")
        if not path.is_file():
            raise ValueError(f"Le chemin n'est pas un fichier : {path}")

        size_bytes = path.stat().st_size
        if size_bytes > MAX_FILE_BYTES:
            raise ValueError(
                f"Fichier trop volumineux : {path.name} "
                f"({FileProcessor.format_size(size_bytes)} > {FileProcessor.format_size(MAX_FILE_BYTES)})"
            )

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
            extracted_text = (
                FileProcessor._parse_pdf(path)
                if extract_pdf_text
                else f"[Document PDF joint : {path.name}]"
            )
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
            if FileProcessor._is_probably_binary(raw_bytes):
                return ProcessedFile(
                    path=path,
                    file_type="binary",
                    mime_type=mime_type or "application/octet-stream",
                    raw_bytes=raw_bytes,
                    text_representation=(
                        f"[Fichier binaire non supporté : {path.name} "
                        f"({FileProcessor.format_size(len(raw_bytes))})]"
                    ),
                )

            text_content = None
            for enc in ("utf-8", "cp1252", "latin-1"):
                try:
                    text_content = raw_bytes.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue

            if text_content is not None:
                truncated_text, _ = FileProcessor._truncate_text(text_content)
                fence = FileProcessor._safe_code_fence(truncated_text)
                body = f"--- Fichier: {path.name} ---\n{fence}\n{truncated_text}\n{fence}"
                return ProcessedFile(
                    path=path,
                    file_type="text",
                    mime_type=mime_type or "text/plain",
                    raw_bytes=raw_bytes,
                    text_representation=FileProcessor._wrap_attached_text(path.name, "text", body),
                )
            else:
                return ProcessedFile(
                    path=path,
                    file_type="binary",
                    mime_type=mime_type or "application/octet-stream",
                    raw_bytes=raw_bytes,
                    text_representation=(
                        f"[Fichier binaire non supporté : {path.name} "
                        f"({FileProcessor.format_size(len(raw_bytes))})]"
                    ),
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
                return FileProcessor._wrap_attached_text(
                    path.name,
                    "pdf",
                    (
                        f"[Document PDF joint : {path.name} — aucun texte extractible "
                        f"(PDF scanné ou image uniquement). Utilisez Gemini pour l'analyse visuelle.]"
                    ),
                )

            combined, _ = FileProcessor._truncate_text("\n\n".join(pages_text), MAX_PDF_TEXT_CHARS)
            body = (
                f"--- Document PDF : {path.name} ({len(reader.pages)} page(s)) ---\n"
                f"{combined}\n"
                f"--- Fin du PDF : {path.name} ---"
            )
            return FileProcessor._wrap_attached_text(path.name, "pdf", body)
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
                    df = pd.read_csv(path, encoding=encoding, nrows=CSV_PREVIEW_ROWS + 1)
                    break
                except UnicodeDecodeError:
                    continue

            if df is None:
                df = pd.read_csv(path, nrows=CSV_PREVIEW_ROWS + 1)

            truncated_rows = len(df) > CSV_PREVIEW_ROWS
            preview_df = df.head(CSV_PREVIEW_ROWS) if truncated_rows else df
            rows, cols = preview_df.shape
            table_str, _ = FileProcessor._truncate_text(FileProcessor._df_to_markdown(preview_df))

            if truncated_rows:
                row_note = f"Affichage des {CSV_PREVIEW_ROWS} premières lignes (fichier tronqué à l'aperçu, {cols} colonne(s))"
            else:
                row_note = f"{rows} ligne(s), {cols} colonne(s)"

            body = (
                f"--- Données CSV : {path.name} ({row_note}) ---\n"
                f"{table_str}\n"
                f"--- Fin du CSV : {path.name} ---"
            )
            return FileProcessor._wrap_attached_text(path.name, "csv", body)
        except Exception as e:
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
                truncated_content, _ = FileProcessor._truncate_text(content)
                fence = FileProcessor._safe_code_fence(truncated_content)
                body = f"--- Fichier CSV (brut) : {path.name} ---\n{fence}csv\n{truncated_content}\n{fence}"
                return FileProcessor._wrap_attached_text(path.name, "csv", body)
            except Exception:
                return f"[Erreur lecture CSV {path.name} : {str(e)}]"

    @staticmethod
    def _parse_excel(path: Path) -> str:
        try:
            with pd.ExcelFile(path) as excel_file:
                all_sheet_names = excel_file.sheet_names
                selected_sheets = all_sheet_names[:MAX_EXCEL_SHEETS]
                omitted_count = len(all_sheet_names) - len(selected_sheets)
                parts = [
                    f"--- Classeur Excel : {path.name} ({len(all_sheet_names)} feuille(s) : {', '.join(all_sheet_names)}) ---"
                ]

                for sheet in selected_sheets:
                    df = pd.read_excel(excel_file, sheet_name=sheet, nrows=EXCEL_PREVIEW_ROWS + 1)
                    truncated_rows = len(df) > EXCEL_PREVIEW_ROWS
                    preview_df = df.head(EXCEL_PREVIEW_ROWS) if truncated_rows else df
                    rows, cols = preview_df.shape
                    table_str = FileProcessor._df_to_markdown(preview_df)
                    if truncated_rows:
                        note = f"Feuille '{sheet}' ({EXCEL_PREVIEW_ROWS} premières lignes affichées, {cols} colonne(s))"
                    else:
                        note = f"Feuille '{sheet}' ({rows} ligne(s), {cols} colonne(s))"

                    parts.append(f"\n### {note}\n{table_str}")

                if omitted_count > 0:
                    parts.append(
                        f"\n... [{omitted_count} feuille(s) supplémentaire(s) non affichée(s) au-delà de {MAX_EXCEL_SHEETS}]"
                    )

                parts.append(f"\n--- Fin du classeur Excel : {path.name} ---")
                combined, _ = FileProcessor._truncate_text("\n".join(parts))
                return FileProcessor._wrap_attached_text(path.name, "excel", combined)
        except Exception as e:
            return f"[Erreur lecture Excel {path.name} : {str(e)}]"
