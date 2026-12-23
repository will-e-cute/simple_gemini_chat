# AI Agent Studio (100% Rust + Dioxus Desktop)

Portage natif complet en **Rust** et **Dioxus 0.7 Desktop** pour **Windows** et **Linux**.

## Prérequis

- **Rust** (stable, `rustc >= 1.85`) via [rustup](https://rustup.rs/)
- **Windows** :
  - Visual Studio Build Tools (MSVC C++ + Windows 10/11 SDK)
  - WebView2 Runtime (préinstallé sur Windows 10/11)
- **Linux** (Debian / Ubuntu) :
  ```bash
  sudo apt-get update
  sudo apt-get install -y libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev libssl-dev pkg-config
  ```

## Développement & Tests

Lancer l'application depuis `rust/` (lit automatiquement `../.env` et `../config/personas.json`) :

```bash
cd rust
cargo run
```

Exécuter la suite de tests et le linter :

```bash
cargo test
cargo test --no-default-features   # Mode headless sans dépendances GTK/WebView
cargo clippy --all-targets -- -D warnings
```

## Compilation Release

- **Windows** : exécutez `rust\build_release.bat` → produit `rust\dist\AI_Agent_Studio.exe`.
- **Linux** : exécutez `bash rust/build_release.sh` → produit `rust/dist/ai_agent_studio`.
