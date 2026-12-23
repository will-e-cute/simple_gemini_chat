use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use dioxus::document;
use dioxus::prelude::*;
use indexmap::IndexMap;
use tokio::sync::{mpsc, Mutex};
use tokio_util::sync::CancellationToken;

use crate::core::config::{AppConfig, Persona, ProviderKind};
use crate::core::export::MarkdownExporter;
use crate::core::files::{FileProcessor, MAX_FILE_BYTES};
use crate::core::llm::gemini::GeminiService;
use crate::core::llm::ollama::OllamaService;
use crate::core::llm::{HistoryEntry, PrivacyMode};
use crate::core::markdown::{build_agent_bubble, build_system_message, build_user_bubble};
use crate::ui::persona_editor::PersonaEditorModal;
use crate::ui::splash::{morph_splash_to_main_window, splash_data_uri, SPLASH_DURATION};

fn persona_icon(key: &str, name: &str) -> &'static str {
    let key_l = key.to_ascii_lowercase();
    let name_l = name.to_ascii_lowercase();
    if key_l.contains("code") || name_l.contains("expert") {
        "💻"
    } else if name_l.contains("rédacteur") || key_l.contains("writer") {
        "📝"
    } else if name_l.contains("traducteur") || key_l.contains("translat") {
        "🌐"
    } else {
        "🤖"
    }
}

fn scroll_chat_to_bottom() {
    let _ = document::eval(
        "const el = document.getElementById('chat-scroll'); if (el) el.scrollTop = el.scrollHeight;",
    );
}

fn format_privacy_badge(mode: &PrivacyMode) -> (&'static str, &'static str, String) {
    match mode {
        PrivacyMode::CloudGemini => (
            "☁️ Cloud (Gemini)",
            "privacy-badge privacy-cloud",
            "Les messages et fichiers joints sont envoyés aux serveurs Google Gemini (évitez les données confidentielles sur le palier gratuit).".to_string(),
        ),
        PrivacyMode::LocalOllama => (
            "🔒 Local (Ollama)",
            "privacy-badge privacy-local",
            "Exécution locale via Ollama : vos messages et fichiers restent sur votre machine.".to_string(),
        ),
        PrivacyMode::RemoteOllamaUnencrypted { base_url } => (
            "⚠️ HTTP Distant (Ollama)",
            "privacy-badge privacy-remote",
            format!("Serveur Ollama distant en HTTP non chiffré ({base_url})."),
        ),
    }
}

#[component]
pub fn App() -> Element {
    let initial_state = use_hook(|| {
        let mut cfg = AppConfig::new();
        let mut warnings = Vec::new();
        let personas = match cfg.load_personas() {
            Ok(map) => {
                if let Some(w) = cfg.last_load_warning.clone() {
                    warnings.push(w);
                }
                map
            }
            Err(err) => {
                warnings.push(format!(
                    "Erreur de chargement des personas ({err}) — profil de secours activé."
                ));
                let mut fallback = IndexMap::new();
                fallback.insert(
                    "general".to_string(),
                    Persona::new(
                        "general",
                        "Assistant Général",
                        "Persona de secours.",
                        "Assistant IA polyvalent et concis.",
                    ),
                );
                fallback
            }
        };

        let first_key = personas
            .keys()
            .next()
            .cloned()
            .unwrap_or_else(|| "general".to_string());
        let provider = cfg.default_provider_kind();
        let gemini = Arc::new(Mutex::new(GeminiService::new(
            cfg.api_key.clone(),
            cfg.gemini_model.clone(),
        )));
        let ollama = Arc::new(Mutex::new(OllamaService::new(
            cfg.ollama_base_url.clone(),
            cfg.ollama_model.clone(),
        )));

        let init_blocks: Vec<String> = warnings
            .into_iter()
            .map(|w| build_system_message(&format!("⚠️ {w}")))
            .collect();

        (cfg, personas, first_key, provider, gemini, ollama, init_blocks)
    });

    let (
        cfg_init,
        personas_init,
        first_key_init,
        provider_init,
        gemini_arc,
        ollama_arc,
        init_blocks,
    ) = initial_state;

    let config_sig = use_signal(|| cfg_init);
    let mut personas_sig = use_signal(|| personas_init);
    let mut current_persona_key = use_signal(|| first_key_init);
    let mut current_provider = use_signal(|| provider_init);

    let gemini_svc = use_signal(|| gemini_arc);
    let ollama_svc = use_signal(|| ollama_arc);

    let mut sidebar_visible = use_signal(|| true);
    let mut search_query = use_signal(String::new);

    let mut available_models = use_signal(|| {
        let cfg = config_sig.read();
        match *current_provider.read() {
            ProviderKind::Gemini => vec![cfg.gemini_model.clone()],
            ProviderKind::Ollama => vec![cfg.ollama_model.clone()],
        }
    });
    let mut active_model = use_signal(|| {
        let cfg = config_sig.read();
        match *current_provider.read() {
            ProviderKind::Gemini => cfg.gemini_model.clone(),
            ProviderKind::Ollama => cfg.ollama_model.clone(),
        }
    });
    let mut privacy_mode = use_signal(|| match *current_provider.read() {
        ProviderKind::Gemini => PrivacyMode::CloudGemini,
        ProviderKind::Ollama => PrivacyMode::LocalOllama,
    });

    let mut chat_blocks = use_signal(|| init_blocks);
    let mut attached_files = use_signal(Vec::<PathBuf>::new);
    let mut input_text = use_signal(String::new);

    let mut streaming_active = use_signal(|| false);
    let mut cancel_requested = use_signal(|| false);
    let mut streaming_provider = use_signal(String::new);
    let mut streaming_persona = use_signal(String::new);
    let mut streaming_buffer = use_signal(String::new);
    let mut active_cancel_token = use_signal(|| None::<CancellationToken>);

    let mut initializing_service = use_signal(|| true);
    let mut init_request_id = use_signal(|| 0u64);
    let mut preserved_history = use_signal(|| None::<Vec<HistoryEntry>>);
    let mut status_text = use_signal(|| "Initialisation...".to_string());
    let mut status_error = use_signal(|| false);
    let mut show_persona_editor = use_signal(|| false);
    let mut show_splash = use_signal(|| true);

    let mut start_async_init = move |history: Option<Vec<HistoryEntry>>,
                                     announce_switch: bool,
                                     announce_refresh: bool,
                                     force_refresh: bool| {
        let next_id = *init_request_id.peek() + 1;
        init_request_id.set(next_id);
        initializing_service.set(true);
        status_error.set(false);

        let provider = *current_provider.peek();
        if provider == ProviderKind::Gemini {
            status_text.set("Mise à jour des modèles Gemini valides...".to_string());
        } else {
            status_text.set(format!("Connexion à {}...", provider.as_str()));
        }

        let persona = personas_sig
            .peek()
            .get(current_persona_key.peek().as_str())
            .cloned()
            .unwrap_or_else(|| Persona::new("general", "Général", "", ""));

        let gem = gemini_svc.peek().clone();
        let oll = ollama_svc.peek().clone();

        spawn(async move {
            let (is_ready, msg, models, p_mode, model_name, prov_label) = match provider {
                ProviderKind::Gemini => {
                    let mut svc = gem.lock().await;
                    let (ok, m) = svc.check_availability(force_refresh).await;
                    let mods = if ok {
                        svc.get_available_models(false).await
                    } else {
                        vec![svc.model_name.clone()]
                    };
                    (
                        ok,
                        m,
                        mods,
                        PrivacyMode::CloudGemini,
                        svc.model_name.clone(),
                        svc.provider_name(),
                    )
                }
                ProviderKind::Ollama => {
                    let svc = oll.lock().await;
                    let (ok, m) = svc.check_availability().await;
                    let mods = if ok {
                        svc.get_available_models().await
                    } else {
                        vec![svc.model_name.clone()]
                    };
                    (
                        ok,
                        m,
                        mods,
                        svc.privacy_mode(),
                        svc.model_name.clone(),
                        svc.provider_name(),
                    )
                }
            };

            if *init_request_id.read() != next_id || *current_provider.read() != provider {
                return;
            }

            initializing_service.set(false);
            privacy_mode.set(p_mode);
            available_models.set(models.clone());

            let mut final_model = model_name;
            let mut switched_msg: Option<String> = None;
            if !models.is_empty() && !models.contains(&final_model) {
                let prev = final_model;
                final_model = models[0].clone();
                if !prev.is_empty() && prev != final_model {
                    switched_msg = Some(format!(
                        "⚠️ Modèle '{prev}' indisponible — basculé automatiquement sur '{final_model}'."
                    ));
                }
            }
            active_model.set(final_model.clone());

            if !is_ready {
                if let Some(h) = history {
                    preserved_history.set(Some(h));
                }
                chat_blocks
                    .write()
                    .push(build_system_message(&format!("⚠️ Attention : {msg}")));
                status_error.set(true);
                status_text.set(format!("Erreur de connexion : {msg}"));
                scroll_chat_to_bottom();
                return;
            }

            let effective_history = history.or_else(|| preserved_history.read().clone());
            let updated_prov_label = match provider {
                ProviderKind::Gemini => {
                    let mut svc = gem.lock().await;
                    svc.model_name = final_model.clone();
                    let hist_to_use = effective_history.unwrap_or_else(|| svc.get_history());
                    svc.start_chat(persona.clone(), Some(&hist_to_use));
                    svc.provider_name()
                }
                ProviderKind::Ollama => {
                    let mut svc = oll.lock().await;
                    svc.model_name = final_model.clone();
                    let hist_to_use = effective_history.unwrap_or_else(|| svc.get_history());
                    svc.start_chat(persona.clone(), Some(&hist_to_use));
                    svc.provider_name()
                }
            };
            let _ = prov_label;
            preserved_history.set(None);
            status_error.set(false);
            status_text.set(format!("Connecté à {}", provider.as_str()));

            if let Some(sw) = switched_msg {
                chat_blocks.write().push(build_system_message(&sw));
            }
            if announce_refresh {
                chat_blocks.write().push(build_system_message(&format!(
                    "Liste des modèles mise à jour ({} modèles valides) — actif : {final_model}",
                    models.len()
                )));
            } else if announce_switch {
                chat_blocks.write().push(build_system_message(&format!(
                    "Fournisseur basculé vers {updated_prov_label} (Historique préservé)"
                )));
            } else {
                chat_blocks.write().push(build_system_message(&format!(
                    "Prêt ! Agent : {} | Moteur : {updated_prov_label} ({} modèles valides)",
                    persona.name,
                    models.len()
                )));
            }
            scroll_chat_to_bottom();
        });
    };

    let mut startup_ran = use_signal(|| false);
    use_effect(move || {
        if *startup_ran.peek() {
            return;
        }
        startup_ran.set(true);

        let desktop = dioxus::desktop::window();
        spawn(async move {
            tokio::time::sleep(SPLASH_DURATION).await;
            morph_splash_to_main_window(&desktop);
            show_splash.set(false);
            tokio::time::sleep(Duration::from_millis(50)).await;
            scroll_chat_to_bottom();
        });

        start_async_init(None, false, false, true);

        let prov = *current_provider.peek();
        let has_key = !config_sig.peek().api_key.is_empty();
        if prov != ProviderKind::Gemini && has_key {
            let gem = gemini_svc.peek().clone();
            spawn(async move {
                let mut svc = gem.lock().await;
                let _ = svc.check_availability(true).await;
            });
        }
    });

    let mut send_message = move || {
        if *streaming_active.read() || *initializing_service.read() {
            return;
        }
        let text = input_text.read().trim().to_string();
        let files = attached_files.read().clone();
        if text.is_empty() && files.is_empty() {
            return;
        }

        input_text.set(String::new());
        chat_blocks.write().push(build_user_bubble(&text, &files));
        attached_files.write().clear();

        let provider = *current_provider.read();
        let persona = personas_sig
            .read()
            .get(current_persona_key.read().as_str())
            .cloned()
            .unwrap_or_else(|| Persona::new("general", "Général", "", ""));

        let prov_display = format!("{} ({})", provider.as_str(), *active_model.read());
        streaming_provider.set(prov_display.clone());
        streaming_persona.set(persona.name.clone());
        streaming_buffer.set(String::new());
        cancel_requested.set(false);
        streaming_active.set(true);
        status_error.set(false);
        status_text.set(format!("L'IA ({}) réfléchit...", provider.as_str()));

        let cancel_token = CancellationToken::new();
        active_cancel_token.set(Some(cancel_token.clone()));
        scroll_chat_to_bottom();

        let gem = gemini_svc.read().clone();
        let oll = ollama_svc.read().clone();

        spawn(async move {
            let (tx, mut rx) = mpsc::unbounded_channel::<String>();

            let mut ui_buf = String::new();
            let mut last_flush = Instant::now();

            match provider {
                ProviderKind::Gemini => {
                    let prepared = {
                        let mut svc = gem.lock().await;
                        svc.prepare_stream(&text, &files, &cancel_token)
                    };
                    match prepared {
                        Ok(Some(stream_req)) => {
                            let user_turn = stream_req.user_turn.clone();
                            let token_run = cancel_token.clone();
                            let task = tokio::spawn(async move {
                                stream_req
                                    .run(token_run, move |chunk| {
                                        let _ = tx.send(chunk.to_string());
                                    })
                                    .await
                            });

                            let mut interval = tokio::time::interval(Duration::from_millis(80));
                            loop {
                                tokio::select! {
                                    biased;
                                    maybe_chunk = rx.recv() => {
                                        match maybe_chunk {
                                            Some(c) => {
                                                ui_buf.push_str(&c);
                                                if last_flush.elapsed() >= Duration::from_millis(80)
                                                    && !*cancel_requested.read()
                                                {
                                                    streaming_buffer.set(ui_buf.clone());
                                                    last_flush = Instant::now();
                                                    scroll_chat_to_bottom();
                                                }
                                            }
                                            None => break,
                                        }
                                    }
                                    _ = interval.tick() => {
                                        if !*cancel_requested.read() && *streaming_buffer.read() != ui_buf {
                                            streaming_buffer.set(ui_buf.clone());
                                            last_flush = Instant::now();
                                            scroll_chat_to_bottom();
                                        }
                                    }
                                }
                            }

                            let outcome = task.await.unwrap_or_default();
                            {
                                let mut svc = gem.lock().await;
                                svc.commit_stream(user_turn, &outcome);
                            }

                            let mut final_text = outcome.text;
                            if let Some(err) = outcome.error {
                                if !final_text.is_empty() {
                                    final_text.push_str("\n\n");
                                }
                                final_text.push_str(&err);
                            }
                            if outcome.cancelled {
                                if final_text.is_empty() {
                                    final_text = "[Génération annulée]".to_string();
                                } else {
                                    final_text.push_str("\n\n*[Génération interrompue par l'utilisateur]*");
                                }
                            }

                            chat_blocks.write().push(build_agent_bubble(
                                &prov_display,
                                &persona.name,
                                &final_text,
                                false,
                            ));
                        }
                        Ok(None) => {
                            chat_blocks.write().push(build_agent_bubble(
                                &prov_display,
                                &persona.name,
                                "[Génération annulée]",
                                false,
                            ));
                        }
                        Err(err_msg) => {
                            chat_blocks.write().push(build_agent_bubble(
                                &prov_display,
                                &persona.name,
                                &err_msg,
                                false,
                            ));
                        }
                    }
                }
                ProviderKind::Ollama => {
                    let prepared = {
                        let mut svc = oll.lock().await;
                        svc.prepare_stream(&text, &files, &cancel_token)
                    };
                    match prepared {
                        Ok(Some(stream_req)) => {
                            let token_run = cancel_token.clone();
                            let task = tokio::spawn(async move {
                                stream_req
                                    .run(token_run, move |chunk| {
                                        let _ = tx.send(chunk.to_string());
                                    })
                                    .await
                            });

                            let mut interval = tokio::time::interval(Duration::from_millis(80));
                            loop {
                                tokio::select! {
                                    biased;
                                    maybe_chunk = rx.recv() => {
                                        match maybe_chunk {
                                            Some(c) => {
                                                ui_buf.push_str(&c);
                                                if last_flush.elapsed() >= Duration::from_millis(80)
                                                    && !*cancel_requested.read()
                                                {
                                                    streaming_buffer.set(ui_buf.clone());
                                                    last_flush = Instant::now();
                                                    scroll_chat_to_bottom();
                                                }
                                            }
                                            None => break,
                                        }
                                    }
                                    _ = interval.tick() => {
                                        if !*cancel_requested.read() && *streaming_buffer.read() != ui_buf {
                                            streaming_buffer.set(ui_buf.clone());
                                            last_flush = Instant::now();
                                            scroll_chat_to_bottom();
                                        }
                                    }
                                }
                            }

                            let outcome = task.await.unwrap_or_default();
                            {
                                let mut svc = oll.lock().await;
                                svc.commit_stream(&outcome);
                            }

                            let mut final_text = outcome.text;
                            if let Some(err) = outcome.error {
                                if !final_text.is_empty() {
                                    final_text.push_str("\n\n");
                                }
                                final_text.push_str(&err);
                            }
                            if outcome.cancelled {
                                if final_text.is_empty() {
                                    final_text = "[Génération annulée]".to_string();
                                } else {
                                    final_text.push_str("\n\n*[Génération interrompue par l'utilisateur]*");
                                }
                            }

                            chat_blocks.write().push(build_agent_bubble(
                                &prov_display,
                                &persona.name,
                                &final_text,
                                false,
                            ));
                        }
                        Ok(None) => {
                            chat_blocks.write().push(build_agent_bubble(
                                &prov_display,
                                &persona.name,
                                "[Génération annulée]",
                                false,
                            ));
                        }
                        Err(err_msg) => {
                            chat_blocks.write().push(build_agent_bubble(
                                &prov_display,
                                &persona.name,
                                &err_msg,
                                false,
                            ));
                        }
                    }
                }
            }

            active_cancel_token.set(None);
            cancel_requested.set(false);
            streaming_buffer.set(String::new());
            streaming_active.set(false);
            status_error.set(false);
            status_text.set(format!("Connecté à {}", provider.as_str()));
            scroll_chat_to_bottom();
        });
    };

    let current_persona = personas_sig
        .read()
        .get(current_persona_key.read().as_str())
        .cloned()
        .unwrap_or_else(|| Persona::new("general", "Général", "", ""));

    let (badge_text, badge_class, badge_tooltip) = format_privacy_badge(&privacy_mode.read());
    let filter_lower = search_query.read().trim().to_ascii_lowercase();
    let personas_snapshot = personas_sig.read().clone();
    let models_snapshot = available_models.read().clone();
    let blocks_snapshot = chat_blocks.read().clone();
    let files_snapshot = attached_files.read().clone();
    let is_busy = *streaming_active.read();
    let is_init = *initializing_service.read();
    let cur_provider = *current_provider.read();

    let streaming_bubble_html = if is_busy {
        Some(build_agent_bubble(
            &streaming_provider.read(),
            &streaming_persona.read(),
            &streaming_buffer.read(),
            true,
        ))
    } else {
        None
    };

    if *show_splash.read() {
        return rsx! {
            div { class: "splash-screen",
                img {
                    class: "splash-img",
                    src: "{splash_data_uri()}",
                    alt: "AI Agent Studio",
                }
            }
        };
    }

    rsx! {
        div { class: "app-root",
            div { class: "content-splitter",
                if *sidebar_visible.read() {
                    aside { class: "sidebar",
                        div { class: "sidebar-header",
                            div { class: "avatar-icon", "👤" }
                            span { class: "sidebar-title", "AI Studio" }
                            button {
                                class: "icon-btn",
                                title: "Masquer le panneau",
                                onclick: move |_| sidebar_visible.set(false),
                                "◀"
                            }
                        }

                        div { class: "section-label", "Personas & Agents" }
                        input {
                            class: "search-box",
                            placeholder: "🔍 Rechercher un agent...",
                            value: "{search_query}",
                            oninput: move |e| search_query.set(e.value()),
                        }

                        div { class: "persona-list",
                            for (key , p) in personas_snapshot.iter() {
                                if filter_lower.is_empty()
                                    || p.name.to_ascii_lowercase().contains(&filter_lower)
                                    || p.description.to_ascii_lowercase().contains(&filter_lower)
                                {
                                    {
                                        let k = key.clone();
                                        let p_cloned = p.clone();
                                        let is_sel = *current_persona_key.read() == *key;
                                        let icon = persona_icon(key, &p.name);
                                        let label = format!("{icon}  {}", p.name);
                                        if *show_splash.read() {
        return rsx! {
            div { class: "splash-screen",
                img {
                    class: "splash-img",
                    src: "{splash_data_uri()}",
                    alt: "AI Agent Studio",
                }
            }
        };
    }

    rsx! {
                                            button {
                                                key: "{key}",
                                                class: if is_sel { "persona-item selected" } else { "persona-item" },
                                                disabled: is_busy,
                                                onclick: move |_| {
                                                    if *streaming_active.read() || *current_persona_key.read() == k {
                                                        return;
                                                    }
                                                    current_persona_key.set(k.clone());
                                                    let prov = *current_provider.read();
                                                    let p_next = p_cloned.clone();
                                                    let gem = gemini_svc.read().clone();
                                                    let oll = ollama_svc.read().clone();
                                                    let pres = preserved_history.read().clone();
                                                    spawn(async move {
                                                        match prov {
                                                            ProviderKind::Gemini => {
                                                                let mut svc = gem.lock().await;
                                                                let hist = {
                                                                    let h = svc.get_history();
                                                                    if h.is_empty() { pres.unwrap_or_default() } else { h }
                                                                };
                                                                svc.start_chat(p_next.clone(), Some(&hist));
                                                            }
                                                            ProviderKind::Ollama => {
                                                                let mut svc = oll.lock().await;
                                                                let hist = {
                                                                    let h = svc.get_history();
                                                                    if h.is_empty() { pres.unwrap_or_default() } else { h }
                                                                };
                                                                svc.start_chat(p_next.clone(), Some(&hist));
                                                            }
                                                        }
                                                        chat_blocks.write().push(build_system_message(&format!(
                                                            "Agent actif changé en : {} (Historique préservé)",
                                                            p_next.name
                                                        )));
                                                        scroll_chat_to_bottom();
                                                    });
                                                },
                                                "{label}"
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        button {
                            class: "new-chat-btn",
                            disabled: is_busy,
                            onclick: move |_| {
                                if *streaming_active.read() {
                                    return;
                                }
                                chat_blocks.write().clear();
                                preserved_history.set(None);
                                let prov = *current_provider.read();
                                let persona = personas_sig
                                    .read()
                                    .get(current_persona_key.read().as_str())
                                    .cloned()
                                    .unwrap_or_else(|| Persona::new("general", "Général", "", ""));
                                let gem = gemini_svc.read().clone();
                                let oll = ollama_svc.read().clone();
                                spawn(async move {
                                    match prov {
                                        ProviderKind::Gemini => gem.lock().await.start_chat(persona, None),
                                        ProviderKind::Ollama => oll.lock().await.start_chat(persona, None),
                                    }
                                    chat_blocks.write().push(build_system_message(
                                        "Conversation réinitialisée. Nouveau chat prêt.",
                                    ));
                                    scroll_chat_to_bottom();
                                });
                            },
                            "＋  Nouveau Chat"
                        }

                        hr { class: "sidebar-sep" }

                        label { class: "field-label", "Fournisseur :" }
                        select {
                            class: "combo-select",
                            disabled: is_busy,
                            value: "{cur_provider.as_str()}",
                            onchange: move |e| {
                                let new_prov = ProviderKind::from_name(&e.value());
                                if new_prov == *current_provider.read() || *streaming_active.read() {
                                    return;
                                }
                                let old_prov = *current_provider.read();
                                current_provider.set(new_prov);
                                let gem = gemini_svc.read().clone();
                                let oll = ollama_svc.read().clone();
                                let pres = preserved_history.read().clone();
                                spawn(async move {
                                    let hist = match old_prov {
                                        ProviderKind::Gemini => {
                                            let h = gem.lock().await.get_history();
                                            if h.is_empty() { pres } else { Some(h) }
                                        }
                                        ProviderKind::Ollama => {
                                            let h = oll.lock().await.get_history();
                                            if h.is_empty() { pres } else { Some(h) }
                                        }
                                    };
                                    preserved_history.set(hist.clone());
                                    start_async_init(hist, true, false, false);
                                });
                            },
                            option { value: "Gemini", selected: cur_provider == ProviderKind::Gemini, "Gemini" }
                            option { value: "Ollama", selected: cur_provider == ProviderKind::Ollama, "Ollama" }
                        }

                        div { class: "model-header",
                            label { class: "field-label", "Modèle :" }
                            button {
                                class: "refresh-btn",
                                title: "Actualiser la liste des modèles valides",
                                disabled: is_busy || is_init,
                                onclick: move |_| {
                                    if *streaming_active.read() || *initializing_service.read() {
                                        return;
                                    }
                                    let prov = *current_provider.read();
                                    let gem = gemini_svc.read().clone();
                                    let oll = ollama_svc.read().clone();
                                    let pres = preserved_history.read().clone();
                                    spawn(async move {
                                        let hist = match prov {
                                            ProviderKind::Gemini => {
                                                let h = gem.lock().await.get_history();
                                                if h.is_empty() { pres } else { Some(h) }
                                            }
                                            ProviderKind::Ollama => {
                                                let h = oll.lock().await.get_history();
                                                if h.is_empty() { pres } else { Some(h) }
                                            }
                                        };
                                        start_async_init(hist, false, true, true);
                                    });
                                },
                                "↻"
                            }
                        }

                        select {
                            class: "combo-select",
                            disabled: is_busy || is_init,
                            value: "{active_model}",
                            onchange: move |e| {
                                let new_model = e.value();
                                if new_model.is_empty()
                                    || new_model == *active_model.read()
                                    || *streaming_active.read()
                                {
                                    return;
                                }
                                active_model.set(new_model.clone());
                                let prov = *current_provider.read();
                                let gem = gemini_svc.read().clone();
                                let oll = ollama_svc.read().clone();
                                spawn(async move {
                                    match prov {
                                        ProviderKind::Gemini => {
                                            gem.lock().await.set_model(new_model.clone(), true);
                                        }
                                        ProviderKind::Ollama => {
                                            oll.lock().await.set_model(new_model.clone(), true);
                                        }
                                    }
                                    chat_blocks
                                        .write()
                                        .push(build_system_message(&format!("Modèle actif : {new_model}")));
                                    scroll_chat_to_bottom();
                                });
                            },
                            for m in models_snapshot.iter() {
                                option {
                                    key: "{m}",
                                    value: "{m}",
                                    selected: *active_model.read() == *m,
                                    "{m}"
                                }
                            }
                        }

                        button {
                            class: "sidebar-action-btn",
                            disabled: is_busy,
                            onclick: move |_| show_persona_editor.set(true),
                            "⚙️ Gérer les personas"
                        }

                        button {
                            class: "sidebar-action-btn",
                            onclick: move |_| {
                                let prov = *current_provider.read();
                                let prov_label = format!("{} ({})", prov.as_str(), *active_model.read());
                                let persona_name = personas_sig
                                    .read()
                                    .get(current_persona_key.read().as_str())
                                    .map(|p| p.name.clone())
                                    .unwrap_or_else(|| "Général".to_string());
                                let root = config_sig.read().project_root.clone();
                                let pres = preserved_history.read().clone();
                                let gem = gemini_svc.read().clone();
                                let oll = ollama_svc.read().clone();

                                spawn(async move {
                                    let hist = match prov {
                                        ProviderKind::Gemini => {
                                            let h = gem.lock().await.get_history();
                                            if h.is_empty() { pres.unwrap_or_default() } else { h }
                                        }
                                        ProviderKind::Ollama => {
                                            let h = oll.lock().await.get_history();
                                            if h.is_empty() { pres.unwrap_or_default() } else { h }
                                        }
                                    };
                                    if hist.is_empty() {
                                        chat_blocks
                                            .write()
                                            .push(build_system_message("⚠️ Aucun message à sauvegarder."));
                                        scroll_chat_to_bottom();
                                        return;
                                    }
                                    match MarkdownExporter::export(
                                        &hist,
                                        &persona_name,
                                        &prov_label,
                                        None,
                                        Some(&root),
                                    ) {
                                        Ok(path) => {
                                            let name = path
                                                .file_name()
                                                .and_then(|n| n.to_str())
                                                .unwrap_or("export.md");
                                            chat_blocks.write().push(build_system_message(&format!(
                                                "✅ Conversation exportée avec succès : {name}"
                                            )));
                                        }
                                        Err(err) => {
                                            chat_blocks.write().push(build_system_message(&format!(
                                                "⚠️ Erreur lors de l'export : {err}"
                                            )));
                                        }
                                    }
                                    scroll_chat_to_bottom();
                                });
                            },
                            "💾 Sauvegarder l'échange (MD)"
                        }
                    }
                }

                main { class: "chat-container",
                    header { class: "top-bar",
                        if !*sidebar_visible.read() {
                            button {
                                class: "expand-btn",
                                title: "Afficher le panneau",
                                onclick: move |_| sidebar_visible.set(true),
                                "☰"
                            }
                        }
                        span { class: "chat-title", "{current_persona.name}" }
                        span {
                            class: "{badge_class}",
                            title: "{badge_tooltip}",
                            "{badge_text}"
                        }
                        span { class: "chat-desc", "{current_persona.description}" }
                    }

                    section {
                        id: "chat-scroll",
                        class: "chat-display",
                        for (idx , block_html) in blocks_snapshot.iter().enumerate() {
                            div {
                                key: "{idx}",
                                dangerous_inner_html: "{block_html}",
                            }
                        }
                        if let Some(stream_html) = streaming_bubble_html {
                            div {
                                dangerous_inner_html: "{stream_html}",
                            }
                        }
                    }

                    if !files_snapshot.is_empty() {
                        div { class: "attachments-bar",
                            for fpath in files_snapshot.iter() {
                                {
                                    let p_rem = fpath.clone();
                                    let fname = fpath
                                        .file_name()
                                        .and_then(|n| n.to_str())
                                        .unwrap_or("fichier")
                                        .to_string();
                                    let size_txt = std::fs::metadata(fpath)
                                        .map(|m| format!(" ({})", FileProcessor::format_size(m.len())))
                                        .unwrap_or_default();
                                    let chip_text = format!("📎 {fname}{size_txt}");
                                    if *show_splash.read() {
        return rsx! {
            div { class: "splash-screen",
                img {
                    class: "splash-img",
                    src: "{splash_data_uri()}",
                    alt: "AI Agent Studio",
                }
            }
        };
    }

    rsx! {
                                        div {
                                            key: "{fpath.display()}",
                                            class: "attachment-chip",
                                            span { "{chip_text}" }
                                            button {
                                                class: "chip-remove",
                                                onclick: move |_| {
                                                    attached_files.write().retain(|p| p != &p_rem);
                                                },
                                                "✕"
                                            }
                                        }
                                    }
                                }
                            }
                            if cur_provider == ProviderKind::Gemini {
                                span { class: "cloud-attach-note", "☁️ Envoyé à Google" }
                            }
                        }
                    }

                    div { class: "input-container",
                        div { class: "input-pill",
                            button {
                                class: "attach-btn",
                                title: "Joindre un fichier (Images, PDF, Excel, CSV, etc.)",
                                disabled: is_busy,
                                onclick: move |_| {
                                    spawn(async move {
                                        let picked = rfd::AsyncFileDialog::new()
                                            .set_title("Sélectionner des fichiers")
                                            .add_filter(
                                                "Tous types supportés",
                                                &["png", "jpg", "jpeg", "webp", "pdf", "csv", "xlsx", "xls", "txt", "py", "rs", "json"],
                                            )
                                            .add_filter("Images", &["png", "jpg", "jpeg", "webp"])
                                            .add_filter("Documents PDF", &["pdf"])
                                            .add_filter("Tableurs", &["csv", "xlsx", "xls"])
                                            .add_filter("Tous les fichiers", &["*"])
                                            .pick_files()
                                            .await;

                                        let Some(handles) = picked else {
                                            return;
                                        };
                                        let mut rejected = Vec::new();
                                        for handle in handles {
                                            let path = handle.path().to_path_buf();
                                            let Ok(meta) = std::fs::metadata(&path) else {
                                                continue;
                                            };
                                            if meta.len() > MAX_FILE_BYTES {
                                                let name = path
                                                    .file_name()
                                                    .and_then(|n| n.to_str())
                                                    .unwrap_or("fichier");
                                                rejected.push(format!(
                                                    "{name} ({} > {})",
                                                    FileProcessor::format_size(meta.len()),
                                                    FileProcessor::format_size(MAX_FILE_BYTES)
                                                ));
                                                continue;
                                            }
                                            let mut list = attached_files.write();
                                            if !list.contains(&path) {
                                                list.push(path);
                                            }
                                        }
                                        if !rejected.is_empty() {
                                            chat_blocks.write().push(build_system_message(&format!(
                                                "⚠️ Fichier(s) ignoré(s) car trop volumineux : {}",
                                                rejected.join(", ")
                                            )));
                                            scroll_chat_to_bottom();
                                        }
                                    });
                                },
                                "📎"
                            }

                            textarea {
                                class: "message-input",
                                rows: 1,
                                placeholder: "Écrivez votre message... (Maj+Entrée pour nouvelle ligne)",
                                disabled: is_busy,
                                value: "{input_text}",
                                oninput: move |e| input_text.set(e.value()),
                                onkeydown: move |e| {
                                    if e.key() == Key::Enter && !e.modifiers().contains(Modifiers::SHIFT) {
                                        e.prevent_default();
                                        send_message();
                                    }
                                },
                            }

                            if is_busy {
                                button {
                                    class: "stop-btn",
                                    title: "Interrompre la génération",
                                    disabled: *cancel_requested.read(),
                                    onclick: move |_| {
                                        if !*streaming_active.read() || *cancel_requested.read() {
                                            return;
                                        }
                                        cancel_requested.set(true);
                                        status_text.set(format!(
                                            "Interruption de {}...",
                                            current_provider.read().as_str()
                                        ));
                                        if let Some(token) = active_cancel_token.read().as_ref() {
                                            token.cancel();
                                        }
                                    },
                                    "⏹"
                                }
                            } else {
                                button {
                                    class: "send-btn",
                                    title: "Envoyer le message",
                                    disabled: is_init,
                                    onclick: move |_| send_message(),
                                    "➤"
                                }
                            }
                        }
                    }
                }
            }

            footer { class: if *status_error.read() { "bottom-bar error" } else { "bottom-bar" },
                span { "Rust + Dioxus | {status_text}" }
                span { "Modèle: {active_model}" }
            }

            if *show_persona_editor.read() {
                PersonaEditorModal {
                    initial_personas: personas_sig.read().clone(),
                    config: config_sig.read().clone(),
                    on_save: move |updated: IndexMap<String, Persona>| {
                        personas_sig.set(updated.clone());
                        let cur_key = current_persona_key.read().clone();
                        let next_persona = if let Some(p) = updated.get(&cur_key) {
                            p.clone()
                        } else if let Some((first_k, first_p)) = updated.iter().next() {
                            current_persona_key.set(first_k.clone());
                            first_p.clone()
                        } else {
                            Persona::new("general", "Général", "", "")
                        };

                        show_persona_editor.set(false);
                        let prov = *current_provider.read();
                        let gem = gemini_svc.read().clone();
                        let oll = ollama_svc.read().clone();
                        let pres = preserved_history.read().clone();
                        spawn(async move {
                            match prov {
                                ProviderKind::Gemini => {
                                    let mut svc = gem.lock().await;
                                    let hist = {
                                        let h = svc.get_history();
                                        if h.is_empty() { pres.unwrap_or_default() } else { h }
                                    };
                                    svc.start_chat(next_persona, Some(&hist));
                                }
                                ProviderKind::Ollama => {
                                    let mut svc = oll.lock().await;
                                    let hist = {
                                        let h = svc.get_history();
                                        if h.is_empty() { pres.unwrap_or_default() } else { h }
                                    };
                                    svc.start_chat(next_persona, Some(&hist));
                                }
                            }
                            chat_blocks.write().push(build_system_message(
                                "Personas rechargés et appliqués à la session active.",
                            ));
                            scroll_chat_to_bottom();
                        });
                    },
                    on_close: move |_| show_persona_editor.set(false),
                }
            }
        }
    }
}
