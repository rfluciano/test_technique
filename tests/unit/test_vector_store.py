
import pytest

from knowledge_agent.rag.text_chunker import TextChunk
from knowledge_agent.rag.vector_store import VectorStore


@pytest.fixture
def vector_store(tmp_path):
    return VectorStore(persist_directory=str(tmp_path / "chroma"))


@pytest.fixture
def sample_chunks():
    return [
        TextChunk("Bonjour le monde", "doc.pdf", 1, 0),
        TextChunk("Hello world", "doc.pdf", 1, 1),
    ]


@pytest.fixture
def sample_embeddings():
    return [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]


def test_vector_store_starts_empty(vector_store):
    assert vector_store.count() == 0


def test_add_chunks(vector_store, sample_chunks, sample_embeddings):
    vector_store.add_chunks(sample_chunks, sample_embeddings)

    assert vector_store.count() == 2


def test_add_chunks_preserves_metadata(
    vector_store, sample_chunks, sample_embeddings
):
    vector_store.add_chunks(sample_chunks, sample_embeddings)

    result = vector_store.search([0.1, 0.2, 0.3], top_k=2)

    assert len(result["documents"][0]) == 2
    assert result["metadatas"][0][0]["source"] == "doc.pdf"
    assert result["metadatas"][0][0]["page_number"] == 1


def test_add_chunks_rejects_mismatched_embeddings(
    vector_store, sample_chunks
):
    with pytest.raises(ValueError):
        vector_store.add_chunks(sample_chunks, [[0.1, 0.2, 0.3]])


def test_add_chunks_handles_empty_list(vector_store):
    vector_store.add_chunks([], [])

    assert vector_store.count() == 0


def test_search_rejects_empty_embedding(vector_store):
    with pytest.raises(ValueError):
        vector_store.search([])


def test_search_rejects_invalid_top_k(vector_store):
    with pytest.raises(ValueError):
        vector_store.search([0.1, 0.2], top_k=0)


def test_vector_store_reuses_persistent_data(tmp_path):
    directory = str(tmp_path / "persistent")

    store = VectorStore(persist_directory=directory)

    chunk = TextChunk("Test persistence", "doc.pdf", 1, 0)
    store.add_chunks([chunk], [[0.1, 0.2, 0.3]])

    reopened_store = VectorStore(persist_directory=directory)

    assert reopened_store.count() == 1
