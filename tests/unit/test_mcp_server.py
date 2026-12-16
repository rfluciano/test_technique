import asyncio

from mcp_server.server import server


def test_mcp_server_exposes_calculator_tool():
    tools = asyncio.run(server.list_tools())

    assert [tool.name for tool in tools] == [
        "calculate",
        "list_clients",
        "search_clients",
    ]
