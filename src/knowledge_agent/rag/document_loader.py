
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class LoadedPage:
    """Représente une page extraite d'un fichier PDF."""

    content: str
    source: str
    page_number: int


def load_pdf(file_path: str | Path) -> list[LoadedPage]:
    """
    Extrait le texte d'un fichier PDF, page par page.

    Renvoie :
        Une liste d'objets LoadedPage contenant le texte extrait.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("The provided file must be a PDF.")

    reader = PdfReader(path)

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if not text or not text.strip():
            continue

        documents.append(
            LoadedPage(
                content=text.strip(),
                source=path.name,
                page_number=page_number,
            )
        )

    return documents
