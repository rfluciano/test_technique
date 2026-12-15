from dataclasses import dataclass

from knowledge_agent.rag.document_loader import LoadedPage


@dataclass
class TextChunk:
    """Représente un segment de texte extrait d'un document."""

    text: str
    source: str
    page_number: int
    chunk_index: int


def chunk_pages(
    pages: list[LoadedPage],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[TextChunk]:
    """Découpe les pages en segments indépendants."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    chunks = []
    step = chunk_size - chunk_overlap

    for page in pages:
        text = page.content.strip()

        if not text:
            continue

        for index, start in enumerate(range(0, len(text), step)):
            chunk_text = text[start : start + chunk_size].strip()

            if not chunk_text:
                continue

            chunks.append(
                TextChunk(
                    text=chunk_text,
                    source=page.source,
                    page_number=page.page_number,
                    chunk_index=index,
                )
            )

    return chunks