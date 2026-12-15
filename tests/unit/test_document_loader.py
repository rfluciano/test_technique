
from unittest.mock import MagicMock

import pytest

from knowledge_agent.rag.document_loader import load_pdf


def test_load_pdf_extracts_pages(tmp_path, monkeypatch):
    pdf_file = tmp_path / "example.pdf"
    pdf_file.touch()

    mock_reader = MagicMock()

    page_one = MagicMock()
    page_one.extract_text.return_value = "First page"

    page_two = MagicMock()
    page_two.extract_text.return_value = "Second page"

    mock_reader.pages = [page_one, page_two]

    monkeypatch.setattr(
        "knowledge_agent.rag.document_loader.PdfReader",
        lambda path: mock_reader,
    )

    documents = load_pdf(pdf_file)

    assert len(documents) == 2
    assert documents[0].content == "First page"
    assert documents[0].page_number == 1
    assert documents[1].page_number == 2
    assert documents[0].source == "example.pdf"


def test_load_pdf_skips_empty_pages(tmp_path, monkeypatch):
    pdf_file = tmp_path / "empty.pdf"
    pdf_file.touch()

    mock_reader = MagicMock()

    page = MagicMock()
    page.extract_text.return_value = "   "

    mock_reader.pages = [page]

    monkeypatch.setattr(
        "knowledge_agent.rag.document_loader.PdfReader",
        lambda path: mock_reader,
    )

    documents = load_pdf(pdf_file)

    assert documents == []


def test_load_pdf_raises_when_file_does_not_exist():
    with pytest.raises(FileNotFoundError):
        load_pdf("missing.pdf")


def test_load_pdf_rejects_non_pdf(tmp_path):
    file = tmp_path / "document.txt"
    file.touch()

    with pytest.raises(ValueError):
        load_pdf(file)
