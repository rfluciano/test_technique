import asyncio
from typing import Literal

from mcp.server.mcpserver import MCPServer

from mcp_server.tools.business_database import initialize_database
from mcp_server.tools.business_database import list_clients as query_clients
from mcp_server.tools.business_database import search_clients as find_clients
from mcp_server.tools.calculator import calculate

server = MCPServer(
    name="knowledge-action-tools",
    title="Outils Knowledge & Action Agent",
    description="Serveur MCP des outils du Knowledge & Action Agent.",
    instructions=(
        "Utilise la calculatrice pour les opérations arithmétiques. Utilise "
        "les outils clients pour consulter la base métier de démonstration."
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


@server.tool(
    name="list_clients",
    title="Lister les clients",
    description=(
        "Renvoie les clients enregistrés dans la base métier fictive. "
        "La limite doit être comprise entre 1 et 50."
    ),
)
def list_clients_tool(limit: int = 10) -> str:
    """Expose la liste des clients comme outil MCP."""

    return query_clients(limit=limit)


@server.tool(
    name="search_clients",
    title="Rechercher des clients",
    description=(
        "Recherche des clients par nom, secteur ou ville. "
        "La limite doit être comprise entre 1 et 50."
    ),
)
def search_clients_tool(query: str, limit: int = 10) -> str:
    """Expose la recherche de clients comme outil MCP."""

    return find_clients(query=query, limit=limit)


async def main() -> None:
    """Démarre le serveur MCP avec le transport standard par entrée-sortie."""

    initialize_database()
    await server.run_stdio_async()


if __name__ == "__main__":
    asyncio.run(main())
