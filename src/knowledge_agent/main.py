import json
from urllib.error import URLError
from urllib.request import urlopen

from knowledge_agent.config import OLLAMA_BASE_URL, OLLAMA_MODEL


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


def main() -> None:
    print("=== Knowledge & Action Agent ===")
    check_ollama()


if __name__ == "__main__":
    main()