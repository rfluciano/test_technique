import asyncio
import json

import pytest
from mcp import types

from knowledge_agent.mcp_client.client import MCPClient, MCPToolCallError


def test_client_discovers_and_calls_tools_dynamically():
    async def exercise_client():
        async with MCPClient() as client:
            tools = await client.list_tools()

            assert [tool.name for tool in tools] == [
                "calculate",
                "list_clients",
                "search_clients",
            ]
            assert all(tool.input_schema for tool in tools)

            result = await client.call_tool(
                "calculate",
                {"a": 12, "b": 5, "operation": "multiply"},
            )

            assert isinstance(result, types.CallToolResult)
            assert result.content[0].text == "60.0"

            search_result = await client.call_tool(
                "search_clients",
                {"query": "Agriculture"},
            )
            clients = json.loads(search_result.content[0].text)
            assert clients[0]["name"] == "Entreprise Exemple Delta"

    asyncio.run(exercise_client())


def test_client_reports_tool_errors():
    async def exercise_client():
        async with MCPClient() as client:
            with pytest.raises(
                MCPToolCallError,
                match="outil MCP « calculate » a échoué",
            ):
                await client.call_tool(
                    "calculate",
                    {"a": 12, "b": 0, "operation": "divide"},
                )

    asyncio.run(exercise_client())


def test_client_requires_connection_before_discovery():
    client = MCPClient()

    with pytest.raises(RuntimeError, match="async with"):
        asyncio.run(client.list_tools())


def test_client_rejects_empty_server_command():
    with pytest.raises(ValueError, match="commande"):
        MCPClient(command="  ")


def test_client_rejects_empty_tool_name():
    async def exercise_client():
        async with MCPClient() as client:
            with pytest.raises(ValueError, match="nom de l'outil"):
                await client.call_tool("  ")

    asyncio.run(exercise_client())
