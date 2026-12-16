
import pytest

from knowledge_agent.rag.answer_generator import NO_ANSWER_MESSAGE
from knowledge_agent.rag.document_loader import LoadedPage
from knowledge_agent.rag.pipeline import RAGPipeline
from knowledge_agent.rag.text_chunker import TextChunk
from knowledge_agent.rag.vector_store import VectorStore


class FakeAnswerGenerator:
    """Remplace le modèle de réponse pendant les tests."""

    def generate(self, question, passages):
        self.question = question
        self.passages = passages
        if not passages:
            return NO_ANSWER_MESSAGE
        return "Réponse de test."


class FakeEmbeddingService:
    """Remplace le modèle réel pendant les tests."""

    def embed_chunks(self, chunks):
        return [[0.1, 0.2, 0.3] for _ in chunks]

    def encode(self, texts):
        return [[0.1, 0.2, 0.3] for _ in texts]


@pytest.fixture
def pipeline(tmp_path):
    embedding_service = FakeEmbeddingService()
    answer_generator = FakeAnswerGenerator()

    vector_store = VectorStore(
        persist_directory=str(tmp_path / "chroma")
    )

    return RAGPipeline(
        embedding_service=embedding_service,
        vector_store=vector_store,
        answer_generator=answer_generator,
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


def test_search_filters_passages_beyond_cosine_distance_threshold(pipeline):
    pipeline.vector_store.add_chunks(
        [
            TextChunk("Passage pertinent", "document.pdf", 1, 0),
            TextChunk("Passage éloigné", "document.pdf", 1, 1),
        ],
        [[1.0, 0.0], [0.0, 1.0]],
    )
    pipeline.embedding_service.encode = lambda texts: [[1.0, 0.0]]

    results = pipeline.search("question", top_k=2)

    assert results["documents"][0] == ["Passage pertinent"]
    assert results["metadatas"][0][0]["chunk_index"] == 0
    assert results["distances"][0] == pytest.approx([0.0])


def test_answer_abstains_when_all_passages_are_too_distant(pipeline):
    pipeline.vector_store.add_chunks(
        [TextChunk("Passage éloigné", "document.pdf", 1, 0)],
        [[0.0, 1.0]],
    )
    pipeline.embedding_service.encode = lambda texts: [[1.0, 0.0]]

    answer = pipeline.answer("question")

    assert answer == NO_ANSWER_MESSAGE
    assert pipeline.answer_generator.passages == []


def test_search_rejects_empty_query(pipeline):
    with pytest.raises(ValueError):
        pipeline.search("   ")


def test_search_rejects_invalid_top_k(pipeline):
    with pytest.raises(ValueError):
        pipeline.search("Python", top_k=0)


def test_answer_passes_retrieved_passages_to_generator(pipeline, monkeypatch):
    monkeypatch.setattr(
        "knowledge_agent.rag.pipeline.load_pdf",
        lambda file_path: [
            LoadedPage(
                content="Python est un langage de programmation.",
                source="python.pdf",
                page_number=2,
            )
        ],
    )
    pipeline.index_pdf("python.pdf")

    answer = pipeline.answer("Qu'est-ce que Python ?")

    assert answer == "Réponse de test."
    assert pipeline.answer_generator.question == "Qu'est-ce que Python ?"
    assert pipeline.answer_generator.passages[0].text.startswith("Python")
    assert pipeline.answer_generator.passages[0].source == "python.pdf"
    assert pipeline.answer_generator.passages[0].page_number == 2


def test_answer_abstains_when_no_passage_is_found(pipeline):
    answer = pipeline.answer("Question sans résultat")

    assert answer == "Je ne trouve pas la réponse dans les documents fournis."
