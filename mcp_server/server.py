import asyncio
from typing import Literal

from mcp.server.mcpserver import MCPServer

from mcp_server.tools.calculator import calculate

server = MCPServer(
    name="knowledge-action-tools",
    title="Outils Knowledge & Action Agent",
    description="Serveur MCP des outils du Knowledge & Action Agent.",
    instructions=(
        "Utilise la calculatrice pour effectuer des opérations arithmétiques "
        "simples et vérifiables."
    ),
)


@server.tool(
    name="calculate",
    title="Calculatrice",
    description=(
        "Effectue une addition, une soustraction, une multiplication ou une "
        "division entre deux nombres. Les opérations possibles sont add, "
        "subtract, multiply et divide."
    ),
)
def calculate_tool(
    a: float,
    b: float,
    operation: Literal["add", "subtract", "multiply", "divide"],
) -> float:
    """Expose le calcul arithmétique comme outil MCP."""

    return calculate(a, b, operation)


async def main() -> None:
    """Démarre le serveur MCP avec le transport standard par entrée-sortie."""

    await server.run_stdio_async()


if __name__ == "__main__":
    asyncio.run(main())
