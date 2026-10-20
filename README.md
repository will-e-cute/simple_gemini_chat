# 🤖 AI Agent Studio (PySide6)

Application desktop moderne et ergonomique développée avec **PySide6 (Qt)**, intégrant à la fois l'API **Google Gemini** (via le SDK officiel `google-genai`) et des modèles locaux via **Ollama**.

Elle offre une gestion multi-agents (personas avec instructions système personnalisées), une prise en charge multimodale avancée (images, documents PDF, tableurs Excel et CSV) et un export complet des échanges au format Markdown.

---

## ✨ Fonctionnalités Clés

- **Double Moteur IA** :
  - **Google Gemini** : support des modèles `gemini-2.5-flash`, `gemini-2.0-flash`, `gemini-1.5-pro`, etc.
  - **Ollama** : exécution locale de modèles (`llama3`, `mistral`, `qwen2.5`, etc.) avec détection dynamique.
- **Gestion Avancée des Personas / Agents** :
  - Personas configurables avec prompts système spécialisés (Général, Expert Python & Architecture, Rédacteur Technique, Traducteur, etc.).
  - Éditeur graphique intégré pour créer, modifier ou supprimer des personas en temps réel.
  - Recherche instantanée d'agents dans la barre latérale.
- **Support Multimodal et Documents** :
  - **Images** : PNG, JPG, JPEG, WebP, etc.
  - **Documents PDF** : intégration documentaire directe avec Gemini.
  - **Données Tabulaires** : analyse automatique des fichiers Excel (`.xlsx`, `.xls`) et CSV avec mise en forme Markdown.
  - **Fichiers Textes** : code source, logs, scripts.
- **Interface Graphique Moderne (Dark / Electric Blue)** :
  - Thème sombre épuré inspiré des clients de messagerie modernes.
  - Bulles de messages distinctes (Utilisateur en bleu, IA en anthracite avec tag d'agent).
  - Zone de saisie flottante en pilule avec boutons intégrés.
  - Barre latérale rétractable avec raccourcis et historique préservé lors des changements d'agents ou de moteurs.
  - Barre de statut inférieure dynamique.
- **Export & Sauvegarde** :
  - Sauvegarde instantanée des conversations en Markdown dans le dossier `exports/`.

---

## 🛠️ Architecture du Projet

```text
04_gemini_chat_cli/
├── config/
│   └── personas.json       # Configuration persistante des agents
├── exports/                # Dossier généré pour les exports .md
├── src/
│   ├── __init__.py
│   ├── base_client.py      # Classe abstraite unifiée pour les fournisseurs LLM
│   ├── config.py           # Chargement des variables d'environnement & personas
│   ├── export.py           # Générateur Markdown des conversations
│   ├── file_processor.py   # Traitement multimodal (Images, PDF, Excel, CSV, Texte)
│   ├── gemini_client.py    # Client API Gemini (SDK google-genai)
│   ├── ollama_client.py    # Client API Ollama (REST local)
│   └── persona_editor.py   # Fenêtre PySide6 d'édition des personas
├── .env.example            # Modèle de variables d'environnement
├── main.py                 # Interface graphique PySide6 & point d'entrée
├── main.pyw                # Lanceur silencieux sans invite de commande (Windows)
└── requirements.txt        # Dépendances Python
```

---

## 🚀 Installation et Lancement

### 1. Prérequis
- Python 3.10 ou supérieur recommandé.
- (Optionnel) [Ollama](https://ollama.com/) installé et en cours d'exécution si vous souhaitez utiliser des modèles locaux.

### 2. Installation des dépendances
```bash
pip install -r requirements.txt
```

### 3. Configuration de l'environnement
Copiez le fichier `.env.example` en `.env` :
```bash
copy .env.example .env
```
Renseignez votre clé d'API Gemini dans `.env` :
```env
GEMINI_API_KEY=votre_cle_api_ici
GEMINI_MODEL=gemini-2.5-flash
DEFAULT_PROVIDER=gemini
```

### 4. Lancement de l'application
Avec console de débogage :
```bash
python main.py
```

Ou en mode bureau Windows sans console :
```bash
pythonw main.pyw
```
