# Knowledge & Action Agent

Assistant intelligent combinant :

- RAG : recherche augmentée par les documents internes.
- MCP : utilisation d'outils externes via un serveur MCP.
- Agent : orchestration des recherches et des outils.
- LLM : génération des réponses avec Ollama et Gemma.

## Technologies

- Python
- Ollama / Gemma
- ChromaDB
- Sentence Transformers
- MCP Python SDK
- FastAPI
- Streamlit
- Pytest

## Installation

```powershell
uv sync
```

## Utilisation

Place les fichiers PDF à indexer dans `corpus/raw`.

Vérifier qu'Ollama est accessible et que le modèle configuré est disponible :

```powershell
uv run knowledge-agent check
```

Sans sous-commande, `uv run knowledge-agent` effectue également cette vérification.

Indexer les PDF du corpus :

```powershell
uv run knowledge-agent index
```

Poser une question sur les documents indexés :

```powershell
uv run knowledge-agent ask "Quelle est la politique de congés ?"
```

La première indexation ou recherche peut télécharger le modèle d'embeddings. La
commande `ask` nécessite également qu'Ollama fonctionne et que le modèle défini
dans `.env` soit disponible.