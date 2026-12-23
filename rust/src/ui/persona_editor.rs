use dioxus::prelude::*;
use indexmap::IndexMap;

use crate::core::config::{
    generate_unique_persona_key, is_valid_persona_key, parse_optional_float_input, AppConfig,
    Persona,
};

#[derive(Debug, Clone)]
enum PendingAction {
    SelectPersona(String),
    AddNewPersona,
    OverwriteExisting(Persona),
    DeletePersona(String),
}

#[derive(Debug, Clone)]
struct BannerState {
    message: String,
    is_error: bool,
    pending: Option<PendingAction>,
}

#[component]
pub fn PersonaEditorModal(
    initial_personas: IndexMap<String, Persona>,
    config: AppConfig,
    on_save: EventHandler<IndexMap<String, Persona>>,
    on_close: EventHandler<()>,
) -> Element {
    let mut personas = use_signal(move || initial_personas);
    let mut selected_key = use_signal(|| None::<String>);
    let mut is_new_mode = use_signal(|| false);

    let mut key_val = use_signal(String::new);
    let mut name_val = use_signal(String::new);
    let mut desc_val = use_signal(String::new);
    let mut temp_val = use_signal(String::new);
    let mut top_p_val = use_signal(String::new);
    let mut inst_val = use_signal(String::new);
    let mut dirty = use_signal(|| false);
    let mut banner = use_signal(|| None::<BannerState>);

    let mut clear_editor = move || {
        selected_key.set(None);
        is_new_mode.set(false);
        key_val.set(String::new());
        name_val.set(String::new());
        desc_val.set(String::new());
        temp_val.set(String::new());
        top_p_val.set(String::new());
        inst_val.set(String::new());
        dirty.set(false);
    };

    let mut load_persona_fields = move |key: String| {
        let guard = personas.read();
        if let Some(p) = guard.get(&key) {
            selected_key.set(Some(key));
            is_new_mode.set(false);
            key_val.set(p.key.clone());
            name_val.set(p.name.clone());
            desc_val.set(p.description.clone());
            temp_val.set(p.temperature.map(|v| v.to_string()).unwrap_or_default());
            top_p_val.set(p.top_p.map(|v| v.to_string()).unwrap_or_default());
            inst_val.set(p.system_instruction.clone());
            dirty.set(false);
            banner.set(None);
        }
    };

    let mut start_new_persona = move || {
        let new_key = generate_unique_persona_key(&personas.read(), "nouveau_persona");
        selected_key.set(None);
        is_new_mode.set(true);
        key_val.set(new_key);
        name_val.set("Nouveau Persona".to_string());
        desc_val.set(String::new());
        temp_val.set(String::new());
        top_p_val.set(String::new());
        inst_val.set(String::new());
        dirty.set(false);
        banner.set(None);
    };

    let mut apply_changes = move |silent_if_empty: bool, bypass_overwrite_confirm: bool| -> bool {
        let key = key_val.read().trim().to_string();
        let name = name_val.read().trim().to_string();
        let desc = desc_val.read().trim().to_string();
        let inst = inst_val.read().trim().to_string();

        if key.is_empty() && name.is_empty() && silent_if_empty {
            return true;
        }
        if key.is_empty() || name.is_empty() {
            banner.set(Some(BannerState {
                message: "La clé (ID unique) et le nom du persona sont obligatoires.".to_string(),
                is_error: true,
                pending: None,
            }));
            return false;
        }
        if !is_valid_persona_key(&key) {
            banner.set(Some(BannerState {
                message: "La clé ne doit contenir que des lettres, chiffres, tirets (-) ou underscores (_)."
                    .to_string(),
                is_error: true,
                pending: None,
            }));
            return false;
        }

        let temperature = match parse_optional_float_input(&temp_val.read(), 0.0, 2.0, "La température") {
            Ok(v) => v,
            Err(err) => {
                banner.set(Some(BannerState {
                    message: err,
                    is_error: true,
                    pending: None,
                }));
                return false;
            }
        };
        let top_p = match parse_optional_float_input(&top_p_val.read(), 0.0, 1.0, "Top P") {
            Ok(v) => v,
            Err(err) => {
                banner.set(Some(BannerState {
                    message: err,
                    is_error: true,
                    pending: None,
                }));
                return false;
            }
        };

        let new_persona = Persona::new(key.clone(), name, desc, inst).with_params(temperature, top_p);

        if *is_new_mode.read() && personas.read().contains_key(&key) && !bypass_overwrite_confirm {
            banner.set(Some(BannerState {
                message: format!("La clé '{key}' existe déjà. Voulez-vous écraser ce persona ?"),
                is_error: false,
                pending: Some(PendingAction::OverwriteExisting(new_persona)),
            }));
            return false;
        }

        personas.write().insert(key, new_persona);
        is_new_mode.set(false);
        dirty.set(false);
        banner.set(None);
        if !silent_if_empty {
            clear_editor();
        }
        true
    };

    let current_personas = personas.read().clone();
    let can_delete = selected_key
        .read()
        .as_ref()
        .is_some_and(|k| current_personas.contains_key(k));

    rsx! {
        div { class: "modal-backdrop",
            div { class: "modal-dialog",
                div { class: "modal-header",
                    span { class: "modal-title", "⚙️ Édition des Personas" }
                    button {
                        class: "btn-secondary",
                        onclick: move |_| on_close.call(()),
                        "✕ Fermer"
                    }
                }

                if let Some(b) = banner.read().clone() {
                    div { class: if b.is_error { "modal-banner error" } else { "modal-banner" },
                        span { "{b.message}" }
                        if let Some(action) = b.pending {
                            div { class: "banner-actions",
                                button {
                                    class: "btn-primary",
                                    onclick: move |_| match action.clone() {
                                        PendingAction::SelectPersona(k) => load_persona_fields(k),
                                        PendingAction::AddNewPersona => start_new_persona(),
                                        PendingAction::OverwriteExisting(p) => {
                                            let k = p.key.clone();
                                            personas.write().insert(k, p);
                                            is_new_mode.set(false);
                                            dirty.set(false);
                                            banner.set(None);
                                            clear_editor();
                                        }
                                        PendingAction::DeletePersona(k) => {
                                            personas.write().shift_remove(&k);
                                            banner.set(None);
                                            clear_editor();
                                        }
                                    },
                                    "Confirmer"
                                }
                                button {
                                    class: "btn-secondary",
                                    onclick: move |_| banner.set(None),
                                    "Annuler"
                                }
                            }
                        }
                    }
                }

                div { class: "modal-body",
                    div { class: "modal-left",
                        div { class: "section-label", "Personas" }
                        div { class: "modal-persona-list",
                            for (key , p) in current_personas.iter() {
                                {
                                    let k = key.clone();
                                    let is_sel = selected_key.read().as_deref() == Some(key.as_str());
                                    let label = format!("{} ({})", p.name, key);
                                    rsx! {
                                        button {
                                            key: "{key}",
                                            class: if is_sel { "modal-persona-item selected" } else { "modal-persona-item" },
                                            onclick: move |_| {
                                                if *dirty.read() {
                                                    banner.set(Some(BannerState {
                                                        message: "Des modifications n'ont pas été appliquées. Continuer et les perdre ?".to_string(),
                                                        is_error: false,
                                                        pending: Some(PendingAction::SelectPersona(k.clone())),
                                                    }));
                                                } else {
                                                    load_persona_fields(k.clone());
                                                }
                                            },
                                            "{label}"
                                        }
                                    }
                                }
                            }
                        }
                        button {
                            class: "btn-primary",
                            onclick: move |_| {
                                if *dirty.read() {
                                    banner.set(Some(BannerState {
                                        message: "Des modifications n'ont pas été appliquées. Continuer et les perdre ?".to_string(),
                                        is_error: false,
                                        pending: Some(PendingAction::AddNewPersona),
                                    }));
                                } else {
                                    start_new_persona();
                                }
                            },
                            "+ Ajouter"
                        }
                    }

                    div { class: "modal-right",
                        label { class: "field-label", "Clé (ID unique) :" }
                        input {
                            class: "form-input",
                            readonly: !*is_new_mode.read(),
                            value: "{key_val}",
                            oninput: move |e| {
                                key_val.set(e.value());
                                dirty.set(true);
                            },
                        }

                        label { class: "field-label", "Nom :" }
                        input {
                            class: "form-input",
                            value: "{name_val}",
                            oninput: move |e| {
                                name_val.set(e.value());
                                dirty.set(true);
                            },
                        }

                        label { class: "field-label", "Description :" }
                        input {
                            class: "form-input",
                            value: "{desc_val}",
                            oninput: move |e| {
                                desc_val.set(e.value());
                                dirty.set(true);
                            },
                        }

                        div { class: "form-row",
                            div { class: "form-col",
                                label { class: "field-label", "Température (0.0 – 2.0, optionnel) :" }
                                input {
                                    class: "form-input",
                                    placeholder: "Défaut (0.7)",
                                    value: "{temp_val}",
                                    oninput: move |e| {
                                        temp_val.set(e.value());
                                        dirty.set(true);
                                    },
                                }
                            }
                            div { class: "form-col",
                                label { class: "field-label", "Top P (0.0 – 1.0, optionnel) :" }
                                input {
                                    class: "form-input",
                                    placeholder: "Défaut (auto)",
                                    value: "{top_p_val}",
                                    oninput: move |e| {
                                        top_p_val.set(e.value());
                                        dirty.set(true);
                                    },
                                }
                            }
                        }

                        label { class: "field-label", "Instructions Système :" }
                        textarea {
                            class: "form-textarea",
                            value: "{inst_val}",
                            oninput: move |e| {
                                inst_val.set(e.value());
                                dirty.set(true);
                            },
                        }

                        div { class: "modal-actions-row",
                            button {
                                class: "btn-danger",
                                disabled: !can_delete,
                                onclick: move |_| {
                                    let k = key_val.read().trim().to_string();
                                    let map = personas.read();
                                    if !map.contains_key(&k) {
                                        return;
                                    }
                                    if map.len() <= 1 {
                                        banner.set(Some(BannerState {
                                            message: "Suppression impossible : vous devez conserver au moins un persona."
                                                .to_string(),
                                            is_error: true,
                                            pending: None,
                                        }));
                                        return;
                                    }
                                    let pname = map.get(&k).map(|p| p.name.clone()).unwrap_or_default();
                                    banner.set(Some(BannerState {
                                        message: format!("Supprimer définitivement le persona '{pname}' ({k}) ?"),
                                        is_error: false,
                                        pending: Some(PendingAction::DeletePersona(k)),
                                    }));
                                },
                                "Supprimer"
                            }
                            button {
                                class: "btn-primary",
                                onclick: move |_| {
                                    apply_changes(false, false);
                                },
                                "Appliquer"
                            }
                        }
                    }
                }

                button {
                    class: "btn-save-disk",
                    onclick: move |_| {
                        if !apply_changes(true, false) {
                            return;
                        }
                        let map = personas.read().clone();
                        match config.save_personas(&map) {
                            Ok(()) => on_save.call(map),
                            Err(err) => {
                                banner.set(Some(BannerState {
                                    message: format!("Impossible d'enregistrer les personas : {err}"),
                                    is_error: true,
                                    pending: None,
                                }));
                            }
                        }
                    },
                    "💾 Sauvegarder tout sur disque"
                }
            }
        }
    }
}
