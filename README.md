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

Poser une question à l'agent. Il choisit le RAG, un outil MCP ou les deux,
puis affiche la stratégie retenue :

```powershell
uv run knowledge-agent ask "Quelle est la politique de congés ?"
uv run knowledge-agent ask "Quels clients travaillent dans le secteur Agriculture ?"
uv run knowledge-agent ask "Quel est le taux de remboursement et combien font 15 % de 200 000 ?"
```

La première indexation ou recherche peut télécharger le modèle d'embeddings. La
commande `ask` nécessite qu'Ollama fonctionne, que le modèle défini dans `.env`
soit disponible et que le serveur MCP local puisse démarrer.

## Serveur MCP

Le serveur MCP peut être démarré indépendamment avec le transport standard
entrée-sortie :

```powershell
uv run python -m mcp_server.server
```

Le serveur attend alors les messages d'un client MCP sur son entrée standard.
Cette commande seule n'ouvre pas une interface de conversation ; elle sera
utilisée par le client MCP de l'agent.

Au démarrage, le serveur crée une base SQLite contenant des données clients
fictives. Elle expose les outils `list_clients` et `search_clients` pour
consulter ces données, en plus de la calculatrice. Le fichier SQLite est généré
localement et ignoré par Git ; aucune donnée d'entreprise réelle n'est incluse.

Le client MCP de l'application peut découvrir et appeler les outils du serveur.
Il lance le serveur automatiquement pendant la session :

```python
import asyncio

from knowledge_agent.mcp_client.client import MCPClient


async def main():
    async with MCPClient() as client:
        tools = await client.list_tools()
        print([tool.name for tool in tools])

        result = await client.call_tool(
            "calculate",
            {"a": 12, "b": 5, "operation": "multiply"},
        )
        print(result.content[0].text)


asyncio.run(main())
```