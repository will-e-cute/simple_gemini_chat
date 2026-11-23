from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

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
