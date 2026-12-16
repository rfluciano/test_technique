
import pytest

from knowledge_agent.rag.document_loader import LoadedPage
from knowledge_agent.rag.pipeline import RAGPipeline
from knowledge_agent.rag.vector_store import VectorStore


class FakeEmbeddingService:
    """Remplace le modèle réel pendant les tests."""

    def embed_chunks(self, chunks):
        return [[0.1, 0.2, 0.3] for _ in chunks]

    def encode(self, texts):
        return [[0.1, 0.2, 0.3] for _ in texts]


@pytest.fixture
def pipeline(tmp_path):
    embedding_service = FakeEmbeddingService()

    vector_store = VectorStore(
        persist_directory=str(tmp_path / "chroma")
    )

    return RAGPipeline(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )


def test_index_pdf(pipeline, monkeypatch):
    def fake_load_pdf(file_path):
        return [
            LoadedPage(
                content="Bonjour le monde. " * 20,
                source="document.pdf",
                page_number=1,
            )
        ]

    monkeypatch.setattr(
        "knowledge_agent.rag.pipeline.load_pdf",
        fake_load_pdf,
    )

    count = pipeline.index_pdf("document.pdf", chunk_size=50, chunk_overlap=10)

    assert count > 0
    assert pipeline.vector_store.count() == count


def test_index_pdf_handles_empty_document(pipeline, monkeypatch):
    monkeypatch.setattr(
        "knowledge_agent.rag.pipeline.load_pdf",
        lambda file_path: [],
    )

    count = pipeline.index_pdf("empty.pdf")

    assert count == 0
    assert pipeline.vector_store.count() == 0


def test_search_returns_results(pipeline, monkeypatch):
    monkeypatch.setattr(
        "knowledge_agent.rag.pipeline.load_pdf",
        lambda file_path: [
            LoadedPage(
                content="Le langage Python est un langage de programmation.",
                source="python.pdf",
                page_number=1,
            )
        ],
    )

    pipeline.index_pdf("python.pdf")

    results = pipeline.search("Qu'est-ce que Python ?")

    assert len(results["documents"][0]) == 1
    assert "Python" in results["documents"][0][0]


def test_search_rejects_empty_query(pipeline):
    with pytest.raises(ValueError):
        pipeline.search("   ")


def test_search_rejects_invalid_top_k(pipeline):
    with pytest.raises(ValueError):
        pipeline.search("Python", top_k=0)
