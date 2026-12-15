import pytest

from knowledge_agent.rag.document_loader import LoadedPage
from knowledge_agent.rag.text_chunker import chunk_pages


def test_chunk_pages_splits_long_text():
    page = LoadedPage(
        content="A" * 2500,
        source="document.pdf",
        page_number=1,
    )

    chunks = chunk_pages([page], chunk_size=1000, chunk_overlap=200)

    assert len(chunks) == 4
    assert all(len(chunk.text) <= 1000 for chunk in chunks)


def test_chunk_pages_preserves_metadata():
    page = LoadedPage(
        content="A" * 1500,
        source="document.pdf",
        page_number=3,
    )

    chunks = chunk_pages([page], chunk_size=1000, chunk_overlap=200)

    assert all(chunk.source == "document.pdf" for chunk in chunks)
    assert all(chunk.page_number == 3 for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]


def test_chunk_pages_does_not_mix_pages():
    pages = [
        LoadedPage("A" * 1200, "doc.pdf", 1),
        LoadedPage("B" * 1200, "doc.pdf", 2),
    ]

    chunks = chunk_pages(pages, chunk_size=1000, chunk_overlap=200)

    assert len(chunks) == 4
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 1
    assert chunks[2].page_number == 2
    assert chunks[3].page_number == 2


def test_chunk_pages_skips_empty_pages():
    pages = [
        LoadedPage("   ", "doc.pdf", 1),
        LoadedPage("A" * 100, "doc.pdf", 2),
    ]

    chunks = chunk_pages(pages)

    assert len(chunks) == 1
    assert chunks[0].page_number == 2


def test_chunk_pages_returns_single_chunk_for_short_text():
    page = LoadedPage("Hello world", "doc.pdf", 1)

    chunks = chunk_pages([page])

    assert len(chunks) == 1
    assert chunks[0].text == "Hello world"


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (-1, 0),
        (100, -1),
        (100, 100),
        (100, 150),
    ],
)
def test_chunk_pages_rejects_invalid_parameters(chunk_size, chunk_overlap):
    with pytest.raises(ValueError):
        chunk_pages([], chunk_size, chunk_overlap)