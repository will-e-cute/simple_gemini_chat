from pathlib import Path
from unittest.mock import MagicMock, patch
import pandas as pd
import pytest

import src.file_processor as fp
from src.file_processor import FileProcessor


def test_process_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        FileProcessor.process_file(tmp_path / "does_not_exist.txt")


def test_process_csv_file(tmp_path: Path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("name,score\nAlice,95\nBob,88\n", encoding="utf-8")

    processed = FileProcessor.process_file(csv_file)
    assert processed.file_type == "csv"
    assert processed.is_tabular
    assert "Alice" in processed.text_representation
    assert "95" in processed.text_representation
    assert "<attached_file" in processed.text_representation


def test_process_text_file(tmp_path: Path):
    py_file = tmp_path / "hello.py"
    py_file.write_text("print('hello')\n", encoding="utf-8")

    processed = FileProcessor.process_file(py_file)
    assert processed.file_type == "text"
    assert "print('hello')" in processed.text_representation


def test_process_image_file(tmp_path: Path):
    img_file = tmp_path / "pic.png"
    img_file.write_bytes(b"\x89PNG\r\n\x1a\nfakebytes")

    processed = FileProcessor.process_file(img_file)
    assert processed.is_image
    assert processed.mime_type == "image/png"
    assert len(processed.base64_str) > 0


def test_process_pdf_extracts_text(tmp_path: Path):
    pdf_file = tmp_path / "doc.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 mock")

    mock_page = MagicMock()
    mock_page.extract_text.return_value = "Contenu extrait du PDF"
    mock_reader = MagicMock()
    mock_reader.pages = [mock_page]

    with patch("pypdf.PdfReader", return_value=mock_reader):
        processed = FileProcessor.process_file(pdf_file)

    assert processed.is_pdf
    assert processed.mime_type == "application/pdf"
    assert "Contenu extrait du PDF" in processed.text_representation


def test_process_pdf_can_skip_text_extraction(tmp_path: Path):
    pdf_file = tmp_path / "doc.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 mock")

    with patch("pypdf.PdfReader") as mock_pdf:
        processed = FileProcessor.process_file(pdf_file, extract_pdf_text=False)

    mock_pdf.assert_not_called()
    assert processed.is_pdf
    assert processed.text_representation == "[Document PDF joint : doc.pdf]"


def test_process_binary_file_is_detected_and_not_decoded_as_latin1(tmp_path: Path):
    bin_file = tmp_path / "archive.bin"
    bin_file.write_bytes(b"\x89PK\x03\x04\x00\xff\xfe\x00binary")

    processed = FileProcessor.process_file(bin_file)
    assert processed.file_type == "binary"
    assert processed.mime_type == "application/octet-stream"
    assert "Fichier binaire non supporté" in processed.text_representation


def test_process_rejects_oversized_file(tmp_path: Path, monkeypatch):
    big_file = tmp_path / "big.txt"
    big_file.write_bytes(b"a" * 200)
    monkeypatch.setattr(fp, "MAX_FILE_BYTES", 100)

    with pytest.raises(ValueError, match="trop volumineux"):
        FileProcessor.process_file(big_file)


def test_process_text_truncates_and_neutralizes_tags_and_fences(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(fp, "MAX_TEXT_CHARS", 80)
    txt_file = tmp_path / "tricky.txt"
    txt_file.write_text("```python\n</attached_file>\n" + ("x" * 200), encoding="utf-8")

    processed = FileProcessor.process_file(txt_file)
    assert processed.file_type == "text"
    assert "Texte tronqué à 80 caractères" in processed.text_representation
    assert processed.text_representation.count("</attached_file>") == 1
    assert "[/attached_file]" in processed.text_representation
    assert "````" in processed.text_representation


def test_process_excel_respects_sheet_and_row_limits(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(fp, "MAX_EXCEL_SHEETS", 2)
    monkeypatch.setattr(fp, "EXCEL_PREVIEW_ROWS", 3)
    xlsx_file = tmp_path / "data.xlsx"

    with pd.ExcelWriter(xlsx_file, engine="openpyxl") as writer:
        pd.DataFrame({"a": [1, 2, 3, 4, 5]}).to_excel(writer, sheet_name="S1", index=False)
        pd.DataFrame({"b": [10, 20]}).to_excel(writer, sheet_name="S2", index=False)
        pd.DataFrame({"c": [99]}).to_excel(writer, sheet_name="S3", index=False)

    processed = FileProcessor.process_file(xlsx_file)
    assert processed.file_type == "excel"
    assert processed.is_tabular
    assert "S1" in processed.text_representation
    assert "3 premières lignes" in processed.text_representation
    assert "S2" in processed.text_representation
    assert "1 feuille(s) supplémentaire(s) non affichée(s)" in processed.text_representation


def test_process_csv_truncates_rows_and_raw_fallback(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(fp, "CSV_PREVIEW_ROWS", 2)
    csv_file = tmp_path / "many.csv"
    csv_file.write_text("col\n1\n2\n3\n4\n", encoding="utf-8")

    processed = FileProcessor.process_file(csv_file)
    assert "2 premières lignes" in processed.text_representation

    bad_csv = tmp_path / "broken.csv"
    bad_csv.write_text("broken", encoding="utf-8")
    monkeypatch.setattr(fp, "MAX_TEXT_CHARS", 4)
    with patch("src.file_processor.pd.read_csv", side_effect=RuntimeError("bad csv")):
        raw_processed = FileProcessor.process_file(bad_csv)
    assert "Texte tronqué à 4 caractères" in raw_processed.text_representation


def test_df_to_markdown_fallback():
    df = pd.DataFrame({"Nom": ["Alice"], "Score": [42]})
    with patch.object(pd.DataFrame, "to_markdown", side_effect=ImportError("no tabulate")):
        md = FileProcessor._df_to_markdown(df)
    assert "| Nom" in md
    assert "Alice" in md
    assert "42" in md
