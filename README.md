# Knowledge & Action Agent

Assistant conversationnel local qui combine la recherche dans un corpus PDF
(RAG) et des outils externes exposés par un serveur MCP. L'agent choisit les
outils adaptés, peut combiner les deux sources et affiche sa stratégie ainsi
que les outils employés.

## État du projet

### Fonctionnalités réalisées

- Ingestion de fichiers PDF, extraction du texte page par page et conservation
  des références aux documents et aux pages.
- Découpage en segments, génération d'embeddings et indexation persistante
  dans ChromaDB.
- Réponses fondées sur les passages retrouvés, avec ajout des références de
  source par le code.
- Serveur MCP autonome proposant une calculatrice et des outils de consultation
  d'une base SQLite de démonstration.
- Client MCP qui découvre dynamiquement les outils et appelle celui choisi par
  l'agent.
- Routage RAG, MCP ou hybride avec affichage de la stratégie et des outils
  utilisés.
- Interface locale Streamlit avec historique de conversation et détails de
  traçabilité.
- Évaluation CLI et page Streamlit pour 10 scénarios RAG, MCP, hybrides et
  d'abstention.
- Tests unitaires et tests du parcours MCP local.

### Points restant à améliorer

- Un filtre écarte les passages dont la distance cosinus dépasse 0,6 et le
  modèle doit vérifier que les sources répondent directement à la question.
  Ce seuil ne suffit toutefois pas à distinguer deux faits proches : par
  exemple, un préavis pour demander un congé ne donne pas sa durée annuelle.
  Une évaluation plus poussée des questions sans réponse reste nécessaire.
  Cette valeur est empirique et doit être réévaluée si le corpus ou le modèle
  d'embeddings change.
- Les PDF scannés ne sont pas traités par OCR.
- La protection contre l'injection de prompt repose actuellement sur des
  consignes au modèle ; elle n'est pas une protection complète et n'a pas encore
  de campagne de tests dédiée.
- L'API FastAPI n'est pas encore implémentée ; elle n'est pas nécessaire au
  parcours CLI ou Streamlit actuel.

## Architecture

```mermaid
flowchart LR
    U[Question utilisateur] --> A[Orchestrateur]
    A <--> L[Ollama / Gemma]
    A -->|search_documents| R[Pipeline RAG]
    R --> P[Extraction PDF et découpage]
    P --> E[Embeddings Sentence Transformers]
    E --> V[(ChromaDB)]
    V --> R
    A <-->|Découverte et appels MCP| C[Client MCP]
    C <-->|stdio| S[Serveur MCP]
    S --> T[Calculatrice]
    S --> D[(SQLite de démonstration)]
    A --> F[Réponse, stratégie et sources]
```

Le RAG traite les documents internes, tandis que le serveur MCP expose des
capacités indépendantes. Le modèle sélectionne les outils à appeler. Le code
enregistre les outils effectivement invoqués et les références RAG, puis ajoute
les citations à la réponse.

## Choix techniques

### RAG

- **Extraction :** `pypdf` lit les PDF et conserve le numéro de chaque page.
- **Découpage :** segments de 1 000 caractères avec un chevauchement de
  200 caractères. Chaque page est découpée indépendamment pour préserver la
  référence de page et ne pas mélanger deux pages.
- **Embeddings :** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`,
  un modèle multilingue adapté aux questions et documents en français.
  Les vecteurs sont normalisés avant stockage.
- **Stockage et recherche :** ChromaDB persistant dans `storage/chroma`, avec
  une distance cosinus, les cinq passages les plus proches par défaut et un
  filtre qui écarte ceux dont la distance dépasse 0,6.
- **Citations :** le nom du document et la page sont conservés comme
  métadonnées ; les références finales sont ajoutées par le code plutôt que
  laissées à l'invention du modèle.

Le découpage par caractères est simple et prévisible, mais ne respecte pas
toujours les frontières sémantiques. Le seuil réduit les rapprochements très
éloignés ; il ne constitue pas une preuve qu'un passage contient la réponse.

### MCP et orchestration

- Le serveur utilise le SDK MCP Python et le transport standard `stdio`.
- Le domaine calcul expose addition, soustraction, multiplication et division,
  avec validation des nombres et gestion de la division par zéro.
- Le domaine métier utilise SQLite avec des données clients fictives. Les outils
  `list_clients` et `search_clients` exécutent des requêtes paramétrées en
  lecture seule ; aucun SQL libre n'est accepté.
- La base `mcp_server/data/business.sqlite` est créée au démarrage et ignorée
  par Git. Les données de démonstration sont générées depuis le code.
- Le client transmet au modèle les descriptions et schémas découverts via MCP,
  sans coder les noms d'outils dans l'orchestrateur.
- L'orchestrateur permet les stratégies `rag`, `mcp`, `hybrid` ou `none`,
  limite les appels d'outils et renvoie les erreurs d'outil au modèle afin
  qu'il puisse les expliquer.

### Modèle

Ollama exécute localement le modèle défini par `OLLAMA_MODEL`. La valeur par
défaut est `gemma4:latest`. Le modèle utilise les appels d'outils natifs
d'Ollama ; les résultats des outils sont présentés comme des données, pas comme
des consignes.

## Technologies et dépendances

Le projet exige Python 3.13.7 ou une version supérieure. `uv` synchronise
l'environnement et `uv.lock` fixe les versions résolues. Versions ci-dessous :

| Dépendance | Version verrouillée | Rôle / état |
|---|---:|---|
| `chromadb` | 1.5.9 | Stockage vectoriel persistant et recherche cosinus. |
| `sentence-transformers` | 6.3.0 | Génération des embeddings multilingues. |
| `pypdf` | 7.4.0 | Extraction du texte et des pages des PDF. |
| `mcp[cli]` | 2.3.0 | Serveur MCP, client MCP et transport `stdio`. |
| `ollama` | 0.6.5 | Communication avec le modèle local et appels d'outils. |
| `python-dotenv` | 1.2.4 | Chargement des paramètres depuis `.env`. |
| `pytest` | 9.2.0 | Tests unitaires et tests d'intégration locale. |
| `ruff` | 0.17.7 | Vérification du style et des erreurs courantes. |
| `fastapi` | 0.168.1 | Dépendance déclarée pour l'API prévue, pas encore utilisée. |
| `uvicorn[standard]` | 0.57.0 | Serveur ASGI prévu avec FastAPI, pas encore utilisé. |
| `httpx` | 0.29.0 | Dépendance déclarée, pas utilisée directement par le code actuel. |
| `pydantic-settings` | 2.16.4 | Dépendance déclarée pour une configuration typée future. |
| `streamlit` | 1.68.0 | Interface de chat, d'évaluation et d'affichage des traces RAG/MCP. |

SQLite (`sqlite3`), `asyncio`, `argparse` et les autres modules standards utilisés
par le projet font partie de Python et ne nécessitent pas d'installation séparée.

## Installation et configuration

1. Installer Python 3.13.7 ou plus récent, `uv` et Ollama.
2. À la racine du dépôt, synchroniser les dépendances :

   ```powershell
   uv sync
   ```

3. Créer `.env` à partir du modèle si le fichier n'existe pas déjà :

   ```powershell
   Copy-Item .env.example .env
   ```

4. Télécharger le modèle local si nécessaire et démarrer Ollama :

   ```powershell
   ollama pull gemma4:latest
   ```

Les paramètres sont `OLLAMA_BASE_URL` (par défaut
`http://localhost:11434`) et `OLLAMA_MODEL` (par défaut `gemma4:latest`).
Ne jamais committer `.env` ; `.env.example` contient les valeurs de
configuration non secrètes.

## Utilisation

Vérifier la connexion à Ollama et la disponibilité du modèle :

```powershell
uv run knowledge-agent check
```

Placer les PDF à indexer dans `corpus/raw`, puis lancer l'indexation :

```powershell
uv run knowledge-agent index
```

La première indexation peut télécharger le modèle Sentence Transformers.
Poser ensuite une question :

```powershell
uv run knowledge-agent ask "Quelle est la politique de congés ?"
uv run knowledge-agent ask "Quels clients travaillent dans le secteur Agriculture ?"
uv run knowledge-agent ask "D'après la règle de remboursement, combien représentent 15 % de 200 000 ?"
uv run knowledge-agent evaluate
```

La réponse affiche la stratégie et les outils utilisés. Une réponse RAG
comprend également ses sources documentaires.

La commande `evaluate` exécute les 10 scénarios déclarés dans
`evaluation/scenarios.json`, compare les faits attendus, la stratégie, les
outils et les pages sources, puis renvoie un code d'échec si un scénario échoue.

### Interface web locale

Lancer l'interface Streamlit depuis la racine du dépôt :

```powershell
uv run streamlit run frontend/web.py
```

Elle conserve l'historique dans la session du navigateur et affiche, pour
chaque réponse, la stratégie choisie, les outils MCP/RAG utilisés et les pages
sources. La page `evaluation` du menu permet aussi de lancer les scénarios et
de consulter le score, les réponses et le détail des contrôles. Ollama doit
être démarré avant utilisation ; le serveur MCP est lancé automatiquement par
l'agent.

Le corpus d'exemple fourni est
`corpus/raw/manuel_interne_entreprise_test_rag.pdf`. Il contient des données
d'entreprise fictives créées pour les essais.

## Serveur MCP indépendant

Le client de l'agent démarre le serveur automatiquement. Pour le lancer
indépendamment :

```powershell
uv run python -m mcp_server.server
```

Le serveur utilise `stdio` et attend les messages d'un client MCP ; il ne
présente pas une invite interactive dans le terminal. Sa base SQLite et ses
clients fictifs sont initialisés au démarrage.

## Tests et qualité

```powershell
uv run pytest tests/unit -v
uv run ruff check .
```

Les tests couvrent les modules RAG, la validation des outils MCP, leur
découverte dynamique, les appels d'outils, le routage, la stratégie affichée,
les citations et la limite de boucles d'appels.

## Limites et pistes d'amélioration

- Continuer à évaluer et ajuster le seuil de distance et l'abstention avec
  des questions hors corpus et des faits proches mais non documentés.
- Ajouter un OCR pour les PDF constitués d'images.
- Enrichir les scénarios d'évaluation à partir des résultats observés.
- Renforcer et tester les défenses contre les injections de prompt provenant
  des documents ou des résultats d'outils.
- Ajouter, si le temps le permet, une API FastAPI.
- Remplacer les données SQLite fictives par une base réelle uniquement avec une
  configuration et des droits d'accès adaptés.
