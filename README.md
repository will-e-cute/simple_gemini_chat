# 🤖 AI Agent Studio (PySide6)

Application desktop développée avec **PySide6 (Qt)**, intégrant l'API **Google Gemini** (via le SDK officiel `google-genai`) et des modèles locaux via **Ollama**.

Elle offre une gestion multi-agents (personas avec instructions système, `temperature` et `top_p`), une prise en charge multimodale (images, PDF, Excel, CSV, code/texte), du streaming temps réel avec interruption, et un export Markdown des conversations.

---

## ✨ Fonctionnalités Clés

- **Double Moteur IA** :
  - **Google Gemini** : validation dynamique au démarrage des modèles accessibles et utilisables (`gemini-3.8-flash`, `gemini-3.5-flash-lite`, `gemini-4-hydrogen`, etc.) avec bouton d'actualisation `↻`.
  - **Ollama** : exécution locale (`llama3`, `mistral`, `qwen2.5`, etc.) avec détection dynamique des modèles installés.
- **Indicateur de Confidentialité & Sécurité** :
  - Badge visible **Cloud (`☁️ Cloud (Gemini)`)** vs **Local (`🔒 Local (Ollama)`)** dans la barre supérieure et avertissement lors de l'envoi de pièces jointes vers le cloud.
  - Validation des fichiers joints (plafond de 20 Mo, détection binaire, aperçus CSV/Excel bornés, isolation des données jointes).
  - Rendu Markdown/HTML assaini (blocage des balises `<img>` externes/locales et des schémas de liens non-HTTP(S)).
- **Gestion des Personas / Agents** :
  - Éditeur graphique intégré avec validation des clés, confirmation de suppression/écrasement, et sauvegarde atomique sur disque (`config/personas.json`).
  - Recherche instantanée et préservation de l'historique lors des changements d'agent ou de fournisseur.
- **Streaming & Export** :
  - Streaming progressif avec bouton d'interruption `⏹`.
  - Export horodaté en Markdown dans `exports/` sans écrasement.

---

## 🛠️ Architecture du Projet

```text
04_gemini_chat_cli/
├── config/
│   ├── personas.example.json # Modèle par défaut (suivi dans Git)
│   └── personas.json         # Configuration locale personnalisée (ignorée par Git)
├── exports/                  # Dossier généré pour les exports .md
├── src/
│   ├── __init__.py
│   ├── base_client.py        # Classe abstraite unifiée pour les fournisseurs LLM
│   ├── config.py             # Configuration .env et personas (lecture sûre + écriture atomique)
│   ├── export.py             # Générateur Markdown des conversations
│   ├── file_processor.py     # Traitement multimodal sécurisé (Images, PDF, Excel, CSV, Texte)
│   ├── gemini_client.py      # Client API Gemini (SDK google-genai)
│   ├── ollama_client.py      # Client API Ollama (REST local/HTTP)
│   ├── persona_editor.py     # Fenêtre PySide6 d'édition des personas
│   └── ui/
│       ├── chat_renderer.py  # Rendu Markdown/HTML sécurisé
│       ├── styles.py         # Feuille de style sombre PySide6
│       ├── widgets.py        # ChatInputEdit et SafeChatDisplay
│       └── workers.py        # QThreads (StreamWorker, ServiceInitWorker)
├── tests/                    # Suite de tests pytest
├── .env.example              # Modèle de variables d'environnement
├── build_exe.bat             # Script de compilation PyInstaller (Windows)
├── main.py                   # Interface graphique PySide6 & point d'entrée
├── pyproject.toml            # Configuration pytest & ruff
├── requirements.txt          # Dépendances runtime
└── requirements-dev.txt      # Dépendances tests, lint & build exe
```

---

## 🚀 Installation et Lancement

### 1. Prérequis
- Python 3.10 ou supérieur.
- (Optionnel) [Ollama](https://ollama.com/) installé et démarré pour les modèles locaux.

### 2. Installation des dépendances
```bash
pip install -r requirements.txt
```
Pour le développement (tests, lint, packaging) :
```bash
pip install -r requirements-dev.txt
```

### 3. Configuration de l'environnement
Copiez le fichier `.env.example` en `.env` :
```bash
copy .env.example .env
```
Renseignez votre clé d'API Gemini dans `.env` (ne jamais commiter `.env` ni `config/personas.json`) :
```env
GEMINI_API_KEY=votre_cle_api_ici
GEMINI_MODEL=gemini-3.8-flash
DEFAULT_PROVIDER=gemini
```

### 4. Lancement, Tests et Compilation
Lancement de l'application :
```bash
python main.py
```

Exécution des tests :
```bash
pytest -v
```

Compilation en exécutable Windows autonome (`dist\AI_Agent_Studio.exe`) :
```bash
build_exe.bat
```
