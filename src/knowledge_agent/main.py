import argparse
import asyncio
import json
from urllib.error import URLError
from urllib.request import urlopen

from knowledge_agent.agent.orchestrator import AgentOrchestrator
from knowledge_agent.config import CORPUS_DIR, OLLAMA_BASE_URL, OLLAMA_MODEL
from knowledge_agent.evaluation import (
    format_evaluation_report,
    run_evaluation,
)
from knowledge_agent.rag.pipeline import RAGPipeline


def create_argument_parser() -> argparse.ArgumentParser:
    """Crée l'analyseur des commandes disponibles."""

    parser = argparse.ArgumentParser(
        description="Assistant combinant recherche documentaire et outils MCP."
    )
    commands = parser.add_subparsers(dest="command")

    commands.add_parser(
        "check",
        help="Vérifie la connexion à Ollama et la disponibilité du modèle.",
    )
    commands.add_parser(
        "index",
        help="Indexe les fichiers PDF placés dans le corpus.",
    )
    commands.add_parser(
        "evaluate",
        help="Évalue les stratégies RAG, MCP et hybrides sur des scénarios.",
    )

    ask_parser = commands.add_parser(
        "ask",
        help="Pose une question à l'agent, qui choisit les capacités adaptées.",
    )
    ask_parser.add_argument(
        "question",
        nargs="+",
        help="Question à poser à l'assistant.",
    )

    return parser


def check_ollama() -> bool:
    """Vérifie que le serveur Ollama est accessible."""

    url = f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags"

    try:
        with urlopen(url, timeout=5) as response:
            data = json.loads(response.read().decode("utf-8"))

        models = [
            model["name"]
            for model in data.get("models", [])
        ]

        print("Connexion à Ollama : OK")
        print(f"Modèle configuré : {OLLAMA_MODEL}")

        if OLLAMA_MODEL not in models:
            print("Attention : le modèle configuré n'apparaît pas dans Ollama.")
            print("Modèles disponibles :", ", ".join(models) or "aucun")
            return False

        print("Modèle disponible : OK")
        return True

    except (URLError, TimeoutError, OSError, ValueError) as error:
        print("Impossible de contacter Ollama.")
        print(f"Détail : {error}")
        return False


def index_corpus() -> int:
    """Indexe les fichiers PDF présents dans le dossier du corpus."""

    if not CORPUS_DIR.is_dir():
        print(f"Le dossier du corpus n'existe pas : {CORPUS_DIR}")
        return 1

    pdf_files = sorted(
        (
            path
            for path in CORPUS_DIR.iterdir()
            if path.is_file() and path.suffix.lower() == ".pdf"
        ),
        key=lambda path: path.name.casefold(),
    )

    if not pdf_files:
        print(
            f"Aucun fichier PDF trouvé dans {CORPUS_DIR}. "
            "Ajoute des PDF dans ce dossier puis relance la commande."
        )
        return 1

    pipeline = RAGPipeline()

    for pdf_file in pdf_files:
        indexed_count = pipeline.index_pdf(pdf_file)
        print(f"{pdf_file.name} : {indexed_count} segment(s) indexé(s).")

    return 0


def answer_question(question: str) -> int:
    """Répond à une question avec le RAG et les outils MCP disponibles."""

    if not check_ollama():
        return 1

    response = asyncio.run(AgentOrchestrator().ask(question))
    print(response.answer)
    print(f"Stratégie utilisée : {response.strategy}")
    tools = ", ".join(response.tools_used) if response.tools_used else "aucun"
    print(f"Outils utilisés : {tools}")
    return 0


def evaluate_agent() -> int:
    """Exécute les scénarios d'évaluation et affiche le rapport."""

    if not check_ollama():
        return 1

    report = asyncio.run(run_evaluation())
    print(format_evaluation_report(report))
    return 0 if report.failed_count == 0 else 1


def main(argv: list[str] | None = None) -> int:
    """Exécute la commande demandée et renvoie son code de sortie."""

    args = create_argument_parser().parse_args(argv)
    print("=== Knowledge & Action Agent ===")

    if args.command is None or args.command == "check":
        return 0 if check_ollama() else 1

    if args.command == "index":
        return index_corpus()

    if args.command == "evaluate":
        return evaluate_agent()

    if args.command == "ask":
        question = " ".join(args.question)
        return answer_question(question)

    return 2


if __name__ == "__main__":
    raise SystemExit(main())