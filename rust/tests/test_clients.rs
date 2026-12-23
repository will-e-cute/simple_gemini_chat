use std::sync::Arc;
use std::time::{Duration, Instant};

use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

use ai_agent_studio::core::config::Persona;
use ai_agent_studio::core::files::ATTACHED_FILE_SAFETY_NOTE;
use ai_agent_studio::core::llm::gemini::{
    CandidateContentJson, CandidateJson, CandidatePartJson, GeminiInlineData, GeminiPart,
    GeminiResponseJson, GeminiService, GeminiTurn, PromptFeedbackJson,
};
use ai_agent_studio::core::llm::ollama::{OllamaMessage, OllamaService};
use ai_agent_studio::core::llm::HistoryEntry;

async fn spawn_mock_http_server<F, Fut>(handler: F) -> (String, tokio::task::JoinHandle<()>)
where
    F: Fn(String, tokio::net::TcpStream) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handler = Arc::new(handler);

    let join = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let h = Arc::clone(&handler);
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16384];
                let mut req_str = String::new();
                while let Ok(n) = stream.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    req_str.push_str(&String::from_utf8_lossy(&buf[..n]));
                    if req_str.contains("\r\n\r\n") {
                        break;
                    }
                }
                h(req_str, stream).await;
            });
        }
    });

    (format!("http://127.0.0.1:{}", addr.port()), join)
}

fn http_json_response(status: u16, reason: &str, body: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {body}",
        body.len()
    )
    .into_bytes()
}

#[test]
fn test_ollama_prune_never_deletes_current_user_message() {
    let mut svc = OllamaService::new("http://localhost:11434", "llama3");
    let persona = Persona::new("p", "P", "", "System prompt");
    svc.start_chat(persona, None);

    svc.messages.push(OllamaMessage {
        role: "user".to_string(),
        content: "a".repeat(20_000),
        images: Vec::new(),
    });
    svc.messages.push(OllamaMessage {
        role: "assistant".to_string(),
        content: "b".repeat(20_000),
        images: Vec::new(),
    });
    svc.messages.push(OllamaMessage {
        role: "user".to_string(),
        content: "Décris cette image".to_string(),
        images: vec!["x".repeat(100_000)],
    });

    svc.prune_history();

    assert_eq!(svc.messages[0].role, "system");
    assert_eq!(svc.messages.last().unwrap().role, "user");
    assert_eq!(svc.messages.last().unwrap().content, "Décris cette image");
}

#[test]
fn test_ollama_options_use_persona_params() {
    let mut svc = OllamaService::new("http://localhost:11434", "llama3");
    let persona = Persona::new("p", "P", "", "Sys").with_params(Some(0.2), Some(0.1));
    svc.start_chat(persona, None);
    let opts = svc.build_options();
    assert_eq!(opts.temperature, 0.2);
    assert_eq!(opts.top_p, Some(0.1));
}

#[tokio::test]
async fn test_ollama_stream_yields_and_saves_history() {
    let (base_url, srv) = spawn_mock_http_server(|_, mut sock| async move {
        let body = "{\"message\":{\"content\":\"Bonjour \"}}\n{\"message\":{\"content\":\"monde !\"}}\n";
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = sock.write_all(resp.as_bytes()).await;
    })
    .await;

    let mut svc = OllamaService::new(&base_url, "llama3");
    svc.start_chat(Persona::new("p", "P", "", "Sys"), None);

    let mut chunks = Vec::new();
    let outcome = svc
        .send_message_stream("Salut", &[], CancellationToken::new(), |c| {
            chunks.push(c.to_string());
        })
        .await;

    assert!(!outcome.cancelled);
    assert!(outcome.error.is_none());
    assert_eq!(chunks, vec!["Bonjour ", "monde !"]);
    assert_eq!(
        svc.get_history(),
        vec![
            HistoryEntry {
                role: "Utilisateur".to_string(),
                content: "Salut".to_string(),
            },
            HistoryEntry {
                role: "Ollama".to_string(),
                content: "Bonjour monde !".to_string(),
            },
        ]
    );
    srv.abort();
}

#[tokio::test]
async fn test_ollama_url_validation_remote_warning_and_model_filtering() {
    let bad_svc = OllamaService::new("ftp://localhost:11434", "llama3");
    let (ok, msg) = bad_svc.check_availability().await;
    assert!(!ok);
    assert!(msg.contains("URL Ollama invalide"));

    let remote_check = OllamaService::new("http://192.168.1.50:11434", "llama3");
    assert!(remote_check.is_remote_unencrypted());

    let (base_url, srv) = spawn_mock_http_server(|_, mut sock| async move {
        let body = serde_json::json!({
            "models": [
                {"name": "nomic-embed-text", "capabilities": ["embedding"], "details": {}},
                {"name": "bge-reranker", "capabilities": [], "details": {}},
                {"name": "llama3:latest", "capabilities": [], "details": {"family": "llama"}}
            ]
        })
        .to_string();
        let _ = sock.write_all(&http_json_response(200, "OK", &body)).await;
    })
    .await;

    let svc = OllamaService::new(&base_url, "llama3");
    let (ok_r, _) = svc.check_availability().await;
    let models = svc.get_available_models().await;
    assert!(ok_r);
    assert_eq!(models, vec!["llama3:latest"]);
    srv.abort();
}

#[tokio::test]
async fn test_ollama_cancel_active_stream_unblocks_hanging_request_fast() {
    // 1. Pre-headers hang -> rolls back user message in < 500ms
    let connected = Arc::new(Notify::new());
    let conn_clone = Arc::clone(&connected);
    let (base_url, srv) = spawn_mock_http_server(move |_, sock| {
        let notify = Arc::clone(&conn_clone);
        async move {
            let _keep_open = sock;
            notify.notify_one();
            tokio::time::sleep(Duration::from_secs(30)).await;
        }
    })
    .await;

    let mut svc = OllamaService::new(&base_url, "llama3");
    svc.start_chat(Persona::new("p", "P", "", "Sys"), None);
    let cancel = CancellationToken::new();
    let cancel_trigger = cancel.clone();

    let t0 = Instant::now();
    tokio::spawn(async move {
        connected.notified().await;
        tokio::time::sleep(Duration::from_millis(30)).await;
        cancel_trigger.cancel();
    });

    let outcome = svc
        .send_message_stream("Attends", &[], cancel, |_| {})
        .await;
    let elapsed = t0.elapsed();

    assert!(outcome.cancelled);
    assert!(outcome.error.is_none());
    assert!(elapsed < Duration::from_millis(500));
    assert!(svc.get_history().is_empty());
    srv.abort();

    // 2. Mid-stream hang after 1 chunk -> preserves partial response
    let (base_url2, srv2) = spawn_mock_http_server(|_, mut sock| async move {
        let headers = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: application/x-ndjson\r\n\r\n";
        let _ = sock.write_all(headers.as_bytes()).await;
        let chunk = b"{\"message\":{\"content\":\"Partiel \"}}\n";
        let frame = format!("{:x}\r\n", chunk.len());
        let _ = sock.write_all(frame.as_bytes()).await;
        let _ = sock.write_all(chunk).await;
        let _ = sock.write_all(b"\r\n").await;
        tokio::time::sleep(Duration::from_secs(30)).await;
    })
    .await;

    let mut svc2 = OllamaService::new(&base_url2, "llama3");
    svc2.start_chat(Persona::new("p", "P", "", "Sys"), None);
    let cancel2 = CancellationToken::new();
    let cancel2_trigger = cancel2.clone();
    let mut seen_chunks = Vec::new();

    let t1 = Instant::now();
    let outcome2 = svc2
        .send_message_stream("Suite", &[], cancel2, |c| {
            seen_chunks.push(c.to_string());
            cancel2_trigger.cancel();
        })
        .await;

    assert!(t1.elapsed() < Duration::from_millis(500));
    assert!(outcome2.cancelled);
    assert_eq!(seen_chunks, vec!["Partiel "]);
    assert_eq!(
        svc2.get_history(),
        vec![
            HistoryEntry {
                role: "Utilisateur".to_string(),
                content: "Suite".to_string(),
            },
            HistoryEntry {
                role: "Ollama".to_string(),
                content: "Partiel ".to_string(),
            },
        ]
    );
    srv2.abort();
}

#[test]
fn test_gemini_build_config_and_fallback_models() {
    let svc = GeminiService::new("", "gemini-2.5-flash");
    let persona = Persona::new("p", "P", "", "Sys").with_params(Some(0.25), Some(0.15));
    let cfg = svc.build_generation_config(Some(&persona));
    assert_eq!(cfg.temperature, 0.25);
    assert_eq!(cfg.top_p, Some(0.15));
    assert!(svc
        .fallback_models()
        .contains(&"gemini-2.5-flash".to_string()));
}

#[test]
fn test_gemini_sort_models_and_filtering() {
    assert!(!GeminiService::is_chat_model("embedding-001"));
    assert!(!GeminiService::is_chat_model("gemini-2.5-flash-preview-tts"));
    assert!(!GeminiService::is_chat_model("gemini-2.5-flash-image"));
    assert!(!GeminiService::is_chat_model("lyria-3.5"));
    assert!(!GeminiService::is_chat_model("gemini-3.5-transcribe"));
    assert!(!GeminiService::is_chat_model("deep-research-preview-04-2026"));
    assert!(GeminiService::is_chat_model("gemini-3.8-flash"));
    assert!(GeminiService::is_chat_model("gemma-4-31b-it"));

    let unsorted = vec![
        "gemma-4-31b-it".to_string(),
        "gemini-flash-latest".to_string(),
        "gemini-3.5-flash-lite".to_string(),
        "gemini-3-flash-preview".to_string(),
        "gemini-3.8-flash".to_string(),
        "gemini-3.5-flash".to_string(),
        "gemini-4-hydrogen".to_string(),
    ];
    assert_eq!(
        GeminiService::sort_models(unsorted),
        vec![
            "gemini-4-hydrogen",
            "gemini-3.8-flash",
            "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
            "gemini-3-flash-preview",
            "gemini-flash-latest",
            "gemma-4-31b-it",
        ]
    );
}

#[tokio::test]
async fn test_gemini_validate_models_excludes_rejected_and_keeps_transient_or_slow() {
    let (base_url, srv) = spawn_mock_http_server(|req, mut sock| async move {
        if req.starts_with("GET /v1beta/models") {
            let body = serde_json::json!({
                "models": [
                    {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-4-carbon", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-3.5-flash", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-3.6-flash", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-3.7-flash", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-3.8-flash", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-4-hydrogen", "supportedGenerationMethods": ["generateContent"]}
                ]
            })
            .to_string();
            let _ = sock.write_all(&http_json_response(200, "OK", &body)).await;
            return;
        }

        if req.contains("gemini-2.5-flash:generateContent") {
            let body = r#"{"error":{"code":404,"message":"not found","status":"NOT_FOUND"}}"#;
            let _ = sock
                .write_all(&http_json_response(404, "Not Found", body))
                .await;
        } else if req.contains("gemini-4-carbon:generateContent") {
            let body = r#"{"error":{"code":429,"message":"Quota exceeded, limit: 0","status":"RESOURCE_EXHAUSTED"}}"#;
            let _ = sock
                .write_all(&http_json_response(429, "Too Many Requests", body))
                .await;
        } else if req.contains("gemini-3.5-flash:generateContent") {
            let body = r#"{"error":{"code":403,"message":"forbidden","status":"PERMISSION_DENIED"}}"#;
            let _ = sock
                .write_all(&http_json_response(403, "Forbidden", body))
                .await;
        } else if req.contains("gemini-3.6-flash:generateContent") {
            let body = r#"{"error":{"code":400,"message":"bad argument","status":"INVALID_ARGUMENT"}}"#;
            let _ = sock
                .write_all(&http_json_response(400, "Bad Request", body))
                .await;
        } else if req.contains("gemini-3.7-flash:generateContent") {
            let body = r#"{"error":{"code":503,"message":"overloaded","status":"UNAVAILABLE"}}"#;
            let _ = sock
                .write_all(&http_json_response(503, "Unavailable", body))
                .await;
        } else if req.contains("gemini-3.8-flash:generateContent") {
            tokio::time::sleep(Duration::from_millis(120)).await;
            let _ = sock.write_all(&http_json_response(200, "OK", "{}")).await;
        } else {
            let _ = sock.write_all(&http_json_response(200, "OK", "{}")).await;
        }
    })
    .await;

    let mut svc = GeminiService::new("fake-key", "gemini-3.8-flash").with_base_url(&base_url);
    let (ok, msg) = svc.check_availability(true).await;
    assert!(ok);
    assert!(msg.contains("3"));

    let models = svc.get_available_models(false).await;
    assert_eq!(
        models,
        vec![
            "gemini-4-hydrogen",
            "gemini-3.8-flash",
            "gemini-3.7-flash"
        ]
    );

    // Slow probe kept when wait_timeout expires early
    let slow_kept = svc
        .validate_models(
            vec!["gemini-3.8-flash".to_string(), "gemini-2.5-flash".to_string()],
            Duration::from_millis(40),
        )
        .await;
    assert_eq!(slow_kept, vec!["gemini-3.8-flash"]);
    srv.abort();
}

#[test]
fn test_gemini_prune_history_strips_leading_model_turn_and_preserves_image() {
    let mut svc = GeminiService::new("", "gemini-2.5-flash");
    svc.current_persona = Some(Persona::new("p", "P", "", "Sys"));
    svc.turns = vec![
        GeminiTurn {
            role: "model".to_string(),
            parts: vec![GeminiPart::Text {
                text: "Orphan model turn".to_string(),
            }],
        },
        GeminiTurn {
            role: "user".to_string(),
            parts: vec![GeminiPart::Text {
                text: "User turn".to_string(),
            }],
        },
    ];

    let img_turn = GeminiTurn {
        role: "user".to_string(),
        parts: vec![
            GeminiPart::InlineData {
                inline_data: GeminiInlineData {
                    mime_type: "image/png".to_string(),
                    data: "A".repeat(300_000),
                },
            },
            GeminiPart::Text {
                text: "Analyse".to_string(),
            },
        ],
    };

    svc.prune_history_for_turn(&img_turn);
    assert_eq!(svc.turns.len(), 1);
    assert_eq!(svc.turns[0].role, "user");
}

#[test]
fn test_gemini_prepare_payload_skips_pdf_text_and_adds_safety_note() {
    let tmp = TempDir::new().unwrap();
    let pdf_file = tmp.path().join("doc.pdf");
    std::fs::write(&pdf_file, b"%PDF-1.4 mock").unwrap();
    let txt_file = tmp.path().join("notes.txt");
    std::fs::write(&txt_file, "contenu").unwrap();

    let svc = GeminiService::new("", "gemini-3.8-flash");
    let parts = svc
        .prepare_payload_parts("Analyse", &[pdf_file, txt_file], &CancellationToken::new())
        .unwrap()
        .unwrap();

    assert!(parts.iter().any(|p| matches!(
        p,
        GeminiPart::InlineData { inline_data } if inline_data.mime_type == "application/pdf"
    )));
    assert!(parts.iter().any(|p| matches!(
        p,
        GeminiPart::Text { text } if text.contains(ATTACHED_FILE_SAFETY_NOTE)
    )));
}

#[test]
fn test_gemini_finish_reason_diagnostics() {
    let safety_resp = GeminiResponseJson {
        prompt_feedback: None,
        candidates: Some(vec![CandidateJson {
            content: None,
            finish_reason: Some("SAFETY".to_string()),
        }]),
    };
    assert!(GeminiService::describe_empty_or_blocked_response(Some(&safety_resp)).contains("SAFETY"));

    let blocked_prompt = GeminiResponseJson {
        prompt_feedback: Some(PromptFeedbackJson {
            block_reason: Some("PROHIBITED_CONTENT".to_string()),
        }),
        candidates: Some(vec![]),
    };
    assert!(
        GeminiService::describe_empty_or_blocked_response(Some(&blocked_prompt))
            .contains("PROHIBITED_CONTENT")
    );

    let text_resp = GeminiResponseJson {
        prompt_feedback: None,
        candidates: Some(vec![CandidateJson {
            content: Some(CandidateContentJson {
                parts: vec![CandidatePartJson {
                    text: Some("Bonjour".to_string()),
                }],
            }),
            finish_reason: Some("STOP".to_string()),
        }]),
    };
    assert_eq!(GeminiService::extract_response_text(&text_resp), "Bonjour");
}

#[tokio::test]
async fn test_gemini_sse_streaming_and_instant_cancel() {
    // 1. Normal SSE stream
    let (base_url, srv) = spawn_mock_http_server(|_, mut sock| async move {
        let sse = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Bonjour \"}]}}]}\n\n\
                   data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Gemini\"}]},\"finishReason\":\"STOP\"}]}\n\n";
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
            sse.len()
        );
        let _ = sock.write_all(resp.as_bytes()).await;
    })
    .await;

    let mut svc = GeminiService::new("fake-key", "gemini-3.8-flash").with_base_url(&base_url);
    svc.start_chat(Persona::new("p", "P", "", "Sys"), None);

    let mut chunks = Vec::new();
    let outcome = svc
        .send_message_stream("Salut", &[], CancellationToken::new(), |c| {
            chunks.push(c.to_string());
        })
        .await;
    assert_eq!(chunks, vec!["Bonjour ", "Gemini"]);
    assert_eq!(outcome.text, "Bonjour Gemini");
    assert_eq!(svc.get_history().len(), 2);
    srv.abort();

    // 2. Hanging SSE server aborted immediately (< 500ms)
    let connected = Arc::new(Notify::new());
    let conn_clone = Arc::clone(&connected);
    let (hang_url, hang_srv) = spawn_mock_http_server(move |_, sock| {
        let notify = Arc::clone(&conn_clone);
        async move {
            let _keep_open = sock;
            notify.notify_one();
            tokio::time::sleep(Duration::from_secs(30)).await;
        }
    })
    .await;

    let mut svc_hang = GeminiService::new("fake-key", "gemini-3.8-flash").with_base_url(&hang_url);
    svc_hang.start_chat(Persona::new("p", "P", "", "Sys"), None);

    let cancel = CancellationToken::new();
    let cancel_trigger = cancel.clone();
    tokio::spawn(async move {
        connected.notified().await;
        tokio::time::sleep(Duration::from_millis(30)).await;
        cancel_trigger.cancel();
    });

    let t0 = Instant::now();
    let outcome_hang = svc_hang
        .send_message_stream("Stop test", &[], cancel, |_| {})
        .await;
    assert!(outcome_hang.cancelled);
    assert!(outcome_hang.error.is_none());
    assert!(t0.elapsed() < Duration::from_millis(500));
    assert!(svc_hang.get_history().is_empty());
    hang_srv.abort();
}
