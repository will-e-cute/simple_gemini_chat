use rust_xlsxwriter::Workbook;
use tempfile::TempDir;

use ai_agent_studio::core::files::{FileProcessError, FileProcessor, FileType, ProcessLimits};

fn build_minimal_pdf(text: &str) -> Vec<u8> {
    let content_stream = format!("BT /F1 12 Tf 72 720 Td ({text}) Tj ET\n");
    let objs = [
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n".to_string(),
        "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n".to_string(),
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n".to_string(),
        format!(
            "4 0 obj\n<< /Length {} >>\nstream\n{}endstream\nendobj\n",
            content_stream.len(),
            content_stream
        ),
        "5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".to_string(),
    ];

    let mut out = Vec::new();
    out.extend_from_slice(b"%PDF-1.4\n");
    let mut offsets = Vec::new();
    for obj in &objs {
        offsets.push(out.len());
        out.extend_from_slice(obj.as_bytes());
    }
    let xref_pos = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for off in offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_process_missing_file() {
    let tmp = TempDir::new().unwrap();
    let res = FileProcessor::process_file(&tmp.path().join("does_not_exist.txt"), true);
    assert!(matches!(res, Err(FileProcessError::NotFound(_))));
}

#[test]
fn test_process_csv_file() {
    let tmp = TempDir::new().unwrap();
    let csv_file = tmp.path().join("sample.csv");
    std::fs::write(&csv_file, "name,score\nAlice,95\nBob,88\n").unwrap();

    let processed = FileProcessor::process_file(&csv_file, true).unwrap();
    assert_eq!(processed.file_type, FileType::Csv);
    assert!(processed.is_tabular());
    let text = processed.text_representation.unwrap();
    assert!(text.contains("Alice"));
    assert!(text.contains("95"));
    assert!(text.contains("<attached_file"));
}

#[test]
fn test_process_text_file() {
    let tmp = TempDir::new().unwrap();
    let py_file = tmp.path().join("hello.py");
    std::fs::write(&py_file, "print('hello')\n").unwrap();

    let processed = FileProcessor::process_file(&py_file, true).unwrap();
    assert_eq!(processed.file_type, FileType::Text);
    assert!(processed
        .text_representation
        .unwrap()
        .contains("print('hello')"));
}

#[test]
fn test_process_image_file() {
    let tmp = TempDir::new().unwrap();
    let img_file = tmp.path().join("pic.png");
    std::fs::write(&img_file, b"\x89PNG\r\n\x1a\nfakebytes").unwrap();

    let processed = FileProcessor::process_file(&img_file, true).unwrap();
    assert!(processed.is_image());
    assert_eq!(processed.mime_type, "image/png");
    assert!(!processed.base64_str().is_empty());
}

#[test]
fn test_process_pdf_extracts_text_and_can_skip() {
    let tmp = TempDir::new().unwrap();
    let pdf_file = tmp.path().join("doc.pdf");
    std::fs::write(&pdf_file, build_minimal_pdf("Contenu extrait du PDF")).unwrap();

    let skipped = FileProcessor::process_file(&pdf_file, false).unwrap();
    assert!(skipped.is_pdf());
    assert_eq!(skipped.mime_type, "application/pdf");
    assert_eq!(
        skipped.text_representation.as_deref(),
        Some("[Document PDF joint : doc.pdf]")
    );

    let extracted = FileProcessor::process_file(&pdf_file, true).unwrap();
    assert!(extracted.is_pdf());
    let text = extracted.text_representation.unwrap();
    assert!(text.contains("Contenu extrait du PDF"));
}

#[test]
fn test_process_binary_file_is_detected_and_not_decoded_as_latin1() {
    let tmp = TempDir::new().unwrap();
    let bin_file = tmp.path().join("archive.bin");
    std::fs::write(&bin_file, b"\x89PK\x03\x04\x00\xff\xfe\x00binary").unwrap();

    let processed = FileProcessor::process_file(&bin_file, true).unwrap();
    assert_eq!(processed.file_type, FileType::Binary);
    assert_eq!(processed.mime_type, "application/octet-stream");
    assert!(processed
        .text_representation
        .unwrap()
        .contains("Fichier binaire non supporté"));
}

#[test]
fn test_process_rejects_oversized_file() {
    let tmp = TempDir::new().unwrap();
    let big_file = tmp.path().join("big.txt");
    std::fs::write(&big_file, vec![b'a'; 200]).unwrap();

    let limits = ProcessLimits {
        max_file_bytes: 100,
        ..Default::default()
    };
    let res = FileProcessor::process_file_with_limits(&big_file, true, &limits);
    assert!(matches!(res, Err(FileProcessError::TooLarge { .. })));
}

#[test]
fn test_process_text_truncates_and_neutralizes_tags_and_fences() {
    let tmp = TempDir::new().unwrap();
    let txt_file = tmp.path().join("tricky.txt");
    let content = format!("```python\n</attached_file>\n{}", "x".repeat(200));
    std::fs::write(&txt_file, content).unwrap();

    let limits = ProcessLimits {
        max_text_chars: 80,
        ..Default::default()
    };
    let processed = FileProcessor::process_file_with_limits(&txt_file, true, &limits).unwrap();
    assert_eq!(processed.file_type, FileType::Text);
    let text = processed.text_representation.unwrap();
    assert!(text.contains("Texte tronqué à 80 caractères"));
    assert_eq!(text.matches("</attached_file>").count(), 1);
    assert!(text.contains("[/attached_file]"));
    assert!(text.contains("````"));
}

#[test]
fn test_process_excel_respects_sheet_and_row_limits() {
    let tmp = TempDir::new().unwrap();
    let xlsx_file = tmp.path().join("data.xlsx");

    let mut wb = Workbook::new();
    let ws1 = wb.add_worksheet();
    ws1.set_name("S1").unwrap();
    ws1.write_string(0, 0, "a").unwrap();
    for r in 1..=5u32 {
        ws1.write_number(r, 0, r as f64).unwrap();
    }

    let ws2 = wb.add_worksheet();
    ws2.set_name("S2").unwrap();
    ws2.write_string(0, 0, "b").unwrap();
    ws2.write_number(1, 0, 10.0).unwrap();
    ws2.write_number(2, 0, 20.0).unwrap();

    let ws3 = wb.add_worksheet();
    ws3.set_name("S3").unwrap();
    ws3.write_string(0, 0, "c").unwrap();
    ws3.write_number(1, 0, 99.0).unwrap();

    wb.save(&xlsx_file).unwrap();

    let limits = ProcessLimits {
        max_excel_sheets: 2,
        excel_preview_rows: 3,
        ..Default::default()
    };
    let processed = FileProcessor::process_file_with_limits(&xlsx_file, true, &limits).unwrap();
    assert_eq!(processed.file_type, FileType::Excel);
    assert!(processed.is_tabular());
    let text = processed.text_representation.unwrap();
    assert!(text.contains("S1"));
    assert!(text.contains("3 premières lignes"));
    assert!(text.contains("S2"));
    assert!(text.contains("1 feuille(s) supplémentaire(s) non affichée(s)"));
}

#[test]
fn test_process_csv_truncates_rows_and_raw_fallback() {
    let tmp = TempDir::new().unwrap();
    let csv_file = tmp.path().join("many.csv");
    std::fs::write(&csv_file, "col\n1\n2\n3\n4\n").unwrap();

    let limits = ProcessLimits {
        csv_preview_rows: 2,
        ..Default::default()
    };
    let processed = FileProcessor::process_file_with_limits(&csv_file, true, &limits).unwrap();
    assert!(processed
        .text_representation
        .unwrap()
        .contains("2 premières lignes"));

    let bad_csv = tmp.path().join("broken.csv");
    std::fs::write(&bad_csv, "a,b\n1\n2,3,4\n").unwrap();
    let raw_limits = ProcessLimits {
        max_text_chars: 4,
        ..Default::default()
    };
    let raw_processed =
        FileProcessor::process_file_with_limits(&bad_csv, true, &raw_limits).unwrap();
    assert!(raw_processed
        .text_representation
        .unwrap()
        .contains("Texte tronqué à 4 caractères"));
}

#[test]
fn test_rows_to_markdown_table_format() {
    let headers = vec!["Nom".to_string(), "Score".to_string()];
    let rows = vec![vec!["Alice".to_string(), "42".to_string()]];
    let md = FileProcessor::rows_to_markdown_table(&headers, &rows);
    assert!(md.contains("| Nom"));
    assert!(md.contains("Alice"));
    assert!(md.contains("42"));
}
