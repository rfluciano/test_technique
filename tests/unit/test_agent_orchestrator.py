import asyncio
import json
from types import SimpleNamespace

import pytest
from mcp import types

from knowledge_agent.agent import orchestrator as agent_module
from knowledge_agent.agent.orchestrator import (
    AgentOrchestrator,
    AgentToolLimitError,
)
from knowledge_agent.mcp_client.client import MCPToolCallError


def _tool_call(name, arguments):
    return SimpleNamespace(
        function=SimpleNamespace(name=name, arguments=arguments)
    )


def _chat_response(content=None, tool_calls=None):
    return SimpleNamespace(
        message=SimpleNamespace(
            content=content,
            tool_calls=tool_calls or [],
        )
    )


def _mcp_tool(name):
    return types.Tool(
        name=name,
        description=f"Outil {name}",
        input_schema={
            "type": "object",
            "properties": {"value": {"type": "string"}},
        },
    )


class FakeOllamaClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return next(self.responses)


class FakeMCPClient:
    def __init__(self, tools=None, result_text="Résultat outil."):
        self.tools = tools or [
            _mcp_tool("calculate"),
            _mcp_tool("search_clients"),
        ]
        self.result_text = result_text
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        return False

    async def list_tools(self):
        return self.tools

    async def call_tool(self, name, arguments=None):
        self.calls.append((name, arguments))
        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text",
                    text=self.result_text,
                )
            ]
        )


class FakeRAGPipeline:
    def __init__(self):
        self.queries = []

    def search(self, query, top_k=5):
        self.queries.append((query, top_k))
        return {
            "documents": [["Les congés doivent être demandés cinq jours avant."]],
            "metadatas": [[{"source": "rh.pdf", "page_number": 4}]],
        }


def test_orchestrator_routes_mcp_calls_using_discovered_tools():
    mcp_client = FakeMCPClient()
    ollama_client = FakeOllamaClient(
        [
            _chat_response(
                tool_calls=[
                    _tool_call(
                        "calculate",
                        {"a": 12, "b": 5, "operation": "multiply"},
                    )
                ]
            ),
            _chat_response("12 multiplié par 5 égale 60."),
        ]
    )
    agent = AgentOrchestrator(
        mcp_client_factory=lambda: mcp_client,
        ollama_client=ollama_client,
        model_name="modele-test",
    )

    result = asyncio.run(agent.ask("Combien font 12 multiplié par 5 ?"))

    assert result.strategy == "mcp"
    assert result.tools_used == ("calculate",)
    assert result.sources == ()
    assert mcp_client.calls == [
        ("calculate", {"a": 12, "b": 5, "operation": "multiply"})
    ]
    offered_tools = ollama_client.calls[0]["tools"]
    assert {tool["function"]["name"] for tool in offered_tools} == {
        "calculate",
        "search_clients",
        "search_documents",
    }
    rag_tool = next(
        tool
        for tool in offered_tools
        if tool["function"]["name"] == "search_documents"
    )
    assert set(rag_tool["function"]["parameters"]["properties"]) == {"query"}


def test_orchestrator_uses_rag_and_adds_citations():
    rag_pipeline = FakeRAGPipeline()
    ollama_client = FakeOllamaClient(
        [
            _chat_response(
                tool_calls=[
                    _tool_call(
                        "search_documents",
                        {"query": "Délai de demande de congés"},
                    )
                ]
            ),
            _chat_response("La demande doit être faite cinq jours avant."),
        ]
    )
    agent = AgentOrchestrator(
        rag_pipeline=rag_pipeline,
        mcp_client_factory=FakeMCPClient,
        ollama_client=ollama_client,
        model_name="modele-test",
    )

    result = asyncio.run(agent.ask("Quel est le délai pour demander un congé ?"))

    assert result.strategy == "rag"
    assert result.tools_used == ("search_documents",)
    assert result.sources[0].document == "rh.pdf"
    assert result.sources[0].page == 4
    assert result.answer.endswith("Sources : rh.pdf, p. 4")
    assert rag_pipeline.queries == [
        (
            (
                "Quel est le délai pour demander un congé ? "
                "Délai de demande de congés"
            ),
            5,
        )
    ]
    rag_tool_result = ollama_client.calls[1]["messages"][-1]["content"]
    assert json.loads(rag_tool_result)["passages"][0]["source"] == "rh.pdf"


def test_orchestrator_combines_rag_and_mcp():
    rag_pipeline = FakeRAGPipeline()
    mcp_client = FakeMCPClient(result_text='{"total": 30000}')
    ollama_client = FakeOllamaClient(
        [
            _chat_response(
                tool_calls=[
                    _tool_call(
                        "search_documents",
                        {"query": "Taux de remboursement"},
                    ),
                    _tool_call(
                        "calculate",
                        {"a": 200000, "b": 0.15, "operation": "multiply"},
                    ),
                ]
            ),
            _chat_response(
                "La règle documentaire indique le taux applicable ; "
                "15 % de 200 000 vaut 30 000."
            ),
        ]
    )
    agent = AgentOrchestrator(
        rag_pipeline=rag_pipeline,
        mcp_client_factory=lambda: mcp_client,
        ollama_client=ollama_client,
        model_name="modele-test",
    )

    result = asyncio.run(
        agent.ask("Quel est le taux et combien font 15 % de 200 000 ?")
    )

    assert result.strategy == "hybrid"
    assert result.tools_used == ("search_documents", "calculate")
    assert result.sources[0].document == "rh.pdf"
    assert len(mcp_client.calls) == 1
    assert rag_pipeline.queries == [
        (
            (
                "Quel est le taux et combien font 15 % de 200 000 ? "
                "Taux de remboursement"
            ),
            5,
        )
    ]


def test_orchestrator_returns_none_strategy_without_tool_calls():
    ollama_client = FakeOllamaClient(
        [_chat_response("Je ne peux pas répondre à partir des outils disponibles.")]
    )
    agent = AgentOrchestrator(
        mcp_client_factory=FakeMCPClient,
        ollama_client=ollama_client,
        model_name="modele-test",
    )

    result = asyncio.run(agent.ask("Bonjour"))

    assert result.strategy == "none"
    assert result.tools_used == ()


def test_orchestrator_tells_model_when_mcp_tool_fails():
    class FailingMCPClient(FakeMCPClient):
        async def call_tool(self, name, arguments=None):
            raise MCPToolCallError("échec simulé")

    ollama_client = FakeOllamaClient(
        [
            _chat_response(
                tool_calls=[
                    _tool_call(
                        "search_clients",
                        {"query": "Agriculture"},
                    )
                ]
            ),
            _chat_response("La recherche a échoué, je ne peux pas confirmer."),
        ]
    )
    agent = AgentOrchestrator(
        mcp_client_factory=FailingMCPClient,
        ollama_client=ollama_client,
        model_name="modele-test",
    )

    result = asyncio.run(agent.ask("Quels clients sont en Agriculture ?"))

    assert result.strategy == "mcp"
    assert "recherche a échoué" in result.answer
    assert "échec simulé" in ollama_client.calls[1]["messages"][-1]["content"]


def test_orchestrator_stops_repeated_tool_call_rounds(monkeypatch):
    monkeypatch.setattr(agent_module, "MAX_TOOL_ROUNDS", 1)
    repeated_call = _chat_response(
        tool_calls=[
            _tool_call(
                "calculate",
                {"a": 1, "b": 1, "operation": "add"},
            )
        ]
    )
    ollama_client = FakeOllamaClient([repeated_call, repeated_call])
    agent = AgentOrchestrator(
        mcp_client_factory=FakeMCPClient,
        ollama_client=ollama_client,
        model_name="modele-test",
    )

    with pytest.raises(AgentToolLimitError, match="maximal"):
        asyncio.run(agent.ask("Calcule 1 + 1"))


def test_orchestrator_rejects_empty_question():
    agent = AgentOrchestrator(
        mcp_client_factory=FakeMCPClient,
        ollama_client=FakeOllamaClient([]),
        model_name="modele-test",
    )

    with pytest.raises(ValueError, match="question"):
        asyncio.run(agent.ask("  "))


def test_orchestrator_rejects_unavailable_tool_call():
    ollama_client = FakeOllamaClient(
        [
            _chat_response(
                tool_calls=[
                    _tool_call("delete_everything", {})
                ]
            )
        ]
    )
    agent = AgentOrchestrator(
        mcp_client_factory=FakeMCPClient,
        ollama_client=ollama_client,
        model_name="modele-test",
    )

    with pytest.raises(RuntimeError, match="indisponible"):
        asyncio.run(agent.ask("Fais quelque chose"))
