
import pytest

from knowledge_agent.rag.embeddings import EmbeddingService
from knowledge_agent.rag.text_chunker import TextChunk


class FakeArray:
    def tolist(self):
        return [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]


class FakeModel:
    def __init__(self, model_name):
        self.model_name = model_name
        self.calls = []

    def encode(self, texts, convert_to_numpy, normalize_embeddings):
        self.calls.append(texts)
        assert convert_to_numpy is True
        assert normalize_embeddings is True
        return FakeArray()


def test_embedding_service_loads_model(monkeypatch):
    monkeypatch.setattr(
        "knowledge_agent.rag.embeddings.SentenceTransformer",
        FakeModel,
    )

    service = EmbeddingService()

    assert service.model.model_name == service.model.model_name


def test_encode_returns_embeddings(monkeypatch):
    monkeypatch.setattr(
        "knowledge_agent.rag.embeddings.SentenceTransformer",
        FakeModel,
    )

    service = EmbeddingService()
    result = service.encode(["Bonjour", "Hello"])

    assert result == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]


def test_encode_returns_empty_list(monkeypatch):
    monkeypatch.setattr(
        "knowledge_agent.rag.embeddings.SentenceTransformer",
        FakeModel,
    )

    service = EmbeddingService()

    assert service.encode([]) == []
    assert service.model.calls == []


def test_encode_rejects_empty_text(monkeypatch):
    monkeypatch.setattr(
        "knowledge_agent.rag.embeddings.SentenceTransformer",
        FakeModel,
    )

    service = EmbeddingService()

    with pytest.raises(ValueError):
        service.encode(["Bonjour", " "])


def test_embed_chunks(monkeypatch):
    monkeypatch.setattr(
        "knowledge_agent.rag.embeddings.SentenceTransformer",
        FakeModel,
    )

    service = EmbeddingService()

    chunks = [
        TextChunk("Bonjour", "doc.pdf", 1, 0),
        TextChunk("Hello", "doc.pdf", 1, 1),
    ]

    result = service.embed_chunks(chunks)

    assert len(result) == 2
    assert service.model.calls == [["Bonjour", "Hello"]]


def test_embedding_service_rejects_empty_model_name(monkeypatch):
    monkeypatch.setattr(
        "knowledge_agent.rag.embeddings.SentenceTransformer",
        FakeModel,
    )

    with pytest.raises(ValueError):
        EmbeddingService("   ")
