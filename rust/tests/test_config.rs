use indexmap::IndexMap;
use tempfile::TempDir;

use ai_agent_studio::core::config::{
    generate_unique_persona_key, is_valid_persona_key, parse_optional_float_input,
    resolve_project_root_from, AppConfig, ConfigError, Persona,
};

#[test]
fn test_persona_effective_params_from_explicit_fields() {
    let p = Persona::new(
        "test",
        "Test",
        "Desc",
        "TEMPERATURE: 0.9\nTOP_P: 0.8",
    )
    .with_params(Some(0.2), Some(0.1));

    assert_eq!(p.effective_temperature(0.7), 0.2);
    assert_eq!(p.effective_top_p(), Some(0.1));
}

#[test]
fn test_persona_effective_params_from_prompt_directives() {
    let p = Persona::new(
        "pragmatique",
        "Pragmatique",
        "",
        "PERSONAS\n# CONFIGURATION\nTEMPERATURE: 0.2\nTOP_P: 0.1\n# ROLE",
    );

    assert_eq!(p.effective_temperature(0.7), 0.2);
    assert_eq!(p.effective_top_p(), Some(0.1));
}

#[test]
fn test_persona_effective_params_defaults() {
    let p = Persona::new("gen", "Gen", "", "Hello");
    assert_eq!(p.effective_temperature(0.7), 0.7);
    assert_eq!(p.effective_top_p(), None);
}

#[test]
fn test_config_save_and_load_roundtrip_preserves_order() {
    let tmp = TempDir::new().unwrap();
    let mut cfg = AppConfig::with_config_dir(tmp.path().to_path_buf());

    let mut personas = IndexMap::new();
    personas.insert(
        "p2".to_string(),
        Persona::new("p2", "Persona 2", "Desc 2", "Instr 2"),
    );
    personas.insert(
        "p1".to_string(),
        Persona::new("p1", "Persona 1", "Desc 1", "Instr 1").with_params(Some(0.3), Some(0.5)),
    );

    cfg.save_personas(&personas).unwrap();
    let loaded = cfg.load_personas().unwrap();

    let keys: Vec<&str> = loaded.keys().map(String::as_str).collect();
    assert_eq!(keys, vec!["p2", "p1"]);
    assert_eq!(loaded["p1"].temperature, Some(0.3));
    assert_eq!(loaded["p1"].top_p, Some(0.5));
    assert_eq!(loaded["p2"].temperature, None);
    assert_eq!(loaded["p2"].top_p, None);
}

#[test]
fn test_config_falls_back_to_example_json() {
    let tmp = TempDir::new().unwrap();
    let example = r#"{
        "general": {
            "name": "General",
            "description": "Default",
            "system_instruction": "Be helpful",
            "temperature": 0.6
        }
    }"#;
    std::fs::write(tmp.path().join("personas.example.json"), example).unwrap();

    let mut cfg = AppConfig::with_config_dir(tmp.path().to_path_buf());
    let loaded = cfg.load_personas().unwrap();
    assert!(loaded.contains_key("general"));
    assert_eq!(loaded["general"].temperature, Some(0.6));
}

#[test]
fn test_config_errors_if_no_personas_files() {
    let tmp = TempDir::new().unwrap();
    let mut cfg = AppConfig::with_config_dir(tmp.path().to_path_buf());
    let res = cfg.load_personas();
    assert!(matches!(res, Err(ConfigError::NotFound(_))));
}

#[test]
fn test_config_falls_back_when_personas_json_is_corrupted() {
    let tmp = TempDir::new().unwrap();
    std::fs::write(tmp.path().join("personas.json"), "{corrupt json").unwrap();
    let example = r#"{
        "general": {
            "name": "Fallback",
            "description": "Default",
            "system_instruction": "Help"
        }
    }"#;
    std::fs::write(tmp.path().join("personas.example.json"), example).unwrap();

    let mut cfg = AppConfig::with_config_dir(tmp.path().to_path_buf());
    let loaded = cfg.load_personas().unwrap();
    assert!(loaded.contains_key("general"));
    assert_eq!(loaded["general"].name, "Fallback");
    assert!(cfg.last_load_warning.is_some());
}

#[test]
fn test_config_clamps_and_sanitizes_persona_float_params() {
    let tmp = TempDir::new().unwrap();
    let data = r#"{
        "weird": {
            "name": "Weird",
            "description": "",
            "system_instruction": "Test",
            "temperature": 99.0,
            "top_p": "not-a-number"
        },
        "bool_case": {
            "name": "Bool",
            "description": "",
            "system_instruction": "",
            "temperature": true,
            "top_p": -1.5
        }
    }"#;
    std::fs::write(tmp.path().join("personas.json"), data).unwrap();

    let mut cfg = AppConfig::with_config_dir(tmp.path().to_path_buf());
    let loaded = cfg.load_personas().unwrap();
    assert_eq!(loaded["weird"].temperature, Some(2.0));
    assert_eq!(loaded["weird"].top_p, None);
    assert_eq!(loaded["bool_case"].temperature, None);
    assert_eq!(loaded["bool_case"].top_p, Some(0.0));
}

#[test]
fn test_config_atomic_save_leaves_no_temp_files() {
    let tmp = TempDir::new().unwrap();
    let cfg = AppConfig::with_config_dir(tmp.path().to_path_buf());
    let mut personas = IndexMap::new();
    personas.insert("p1".to_string(), Persona::new("p1", "P1", "", "Instr"));
    cfg.save_personas(&personas).unwrap();

    let names: Vec<String> = std::fs::read_dir(tmp.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, vec!["personas.json"]);
}

#[test]
fn test_persona_editor_helpers_validation_and_unique_key() {
    let mut existing = IndexMap::new();
    existing.insert("general".to_string(), Persona::new("general", "General", "", ""));
    existing.insert(
        "nouveau_persona".to_string(),
        Persona::new("nouveau_persona", "Existing", "", ""),
    );

    assert_eq!(
        generate_unique_persona_key(&existing, "nouveau_persona"),
        "nouveau_persona_2"
    );
    assert!(is_valid_persona_key("valid_key-1"));
    assert!(!is_valid_persona_key("bad key!"));
    assert!(!is_valid_persona_key(""));

    assert_eq!(
        parse_optional_float_input("0,5", 0.0, 1.0, "Top P").unwrap(),
        Some(0.5)
    );
    assert_eq!(
        parse_optional_float_input("", 0.0, 2.0, "Temp").unwrap(),
        None
    );
    assert!(parse_optional_float_input("3.0", 0.0, 2.0, "Temp").is_err());
}

#[test]
fn test_resolve_project_root_from_nested_dist_and_standalone() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    std::fs::write(root.join(".env"), "GEMINI_API_KEY=test\n").unwrap();
    std::fs::create_dir_all(root.join("config")).unwrap();

    let dist_dir = root.join("rust").join("dist");
    let target_release_dir = root.join("rust").join("target").join("release");
    std::fs::create_dir_all(&dist_dir).unwrap();
    std::fs::create_dir_all(&target_release_dir).unwrap();

    assert_eq!(
        resolve_project_root_from(Some(&dist_dir), Some(root)),
        root.to_path_buf()
    );
    assert_eq!(
        resolve_project_root_from(Some(&target_release_dir), Some(&dist_dir)),
        root.to_path_buf()
    );

    // Standalone deployment: .env placed right next to exe takes precedence over parent workspace
    let standalone_dir = root.join("standalone");
    std::fs::create_dir_all(&standalone_dir).unwrap();
    std::fs::write(standalone_dir.join(".env"), "GEMINI_API_KEY=local\n").unwrap();
    assert_eq!(
        resolve_project_root_from(Some(&standalone_dir), Some(root)),
        standalone_dir
    );
}
