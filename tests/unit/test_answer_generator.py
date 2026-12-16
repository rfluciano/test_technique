from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from ollama import Client

from knowledge_agent.rag.answer_generator import (
    NO_ANSWER_MESSAGE,
    AnswerGenerator,
    RetrievedPassage,
)


@pytest.fixture
def ollama_client():
    client = Mock(spec=Client)
    client.chat.return_value = SimpleNamespace(
        message=SimpleNamespace(content="Python est un langage de programmation.")
    )
    return client


def test_generate_answer_uses_passages_and_adds_source(ollama_client):
    generator = AnswerGenerator(model_name="modele-test", client=ollama_client)
    passage = RetrievedPassage(
        text="Python est un langage de programmation.",
        source="guide.pdf",
        page_number=3,
    )

    answer = generator.generate("Qu'est-ce que Python ?", [passage])

    assert answer == (
        "Python est un langage de programmation.\n\n"
        "Sources : guide.pdf, p. 3"
    )
    call = ollama_client.chat.call_args.kwargs
    assert call["model"] == "modele-test"
    assert "Python est un langage de programmation." in call["messages"][1]["content"]
    assert call["options"] == {"temperature": 0}


def test_generate_answer_abstains_without_calling_model(ollama_client):
    generator = AnswerGenerator(client=ollama_client)

    answer = generator.generate("Question sans résultat", [])

    assert answer == NO_ANSWER_MESSAGE
    ollama_client.chat.assert_not_called()


def test_generate_answer_rejects_empty_question(ollama_client):
    generator = AnswerGenerator(client=ollama_client)

    with pytest.raises(ValueError):
        generator.generate("   ", [])

    ollama_client.chat.assert_not_called()


def test_generate_answer_rejects_empty_model_name():
    with pytest.raises(ValueError):
        AnswerGenerator(model_name="  ")


def test_generate_answer_raises_when_model_returns_empty_content(ollama_client):
    ollama_client.chat.return_value = SimpleNamespace(
        message=SimpleNamespace(content="   ")
    )
    generator = AnswerGenerator(client=ollama_client)
    passage = RetrievedPassage("Contenu.", "guide.pdf", 1)

    with pytest.raises(RuntimeError, match="réponse vide"):
        generator.generate("Question", [passage])
