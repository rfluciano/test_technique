import sys
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack
from pathlib import Path
from types import TracebackType
from typing import Self

from mcp import ClientSession, types
from mcp.client.stdio import StdioServerParameters, stdio_client

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class MCPToolCallError(RuntimeError):
    """Signale qu'un outil MCP a renvoyé une erreur."""


class MCPClient:
    """Découvre et appelle les outils d'un serveur MCP via stdio."""

    def __init__(
        self,
        command: str = sys.executable,
        args: Sequence[str] = ("-m", "mcp_server.server"),
        cwd: str | Path = PROJECT_ROOT,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if not command.strip():
            raise ValueError("La commande du serveur MCP ne peut pas être vide.")

        self._server_parameters = StdioServerParameters(
            command=command,
            args=list(args),
            cwd=str(cwd),
            env=dict(env) if env is not None else None,
        )
        self._exit_stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None

    async def __aenter__(self) -> Self:
        if self._session is not None:
            raise RuntimeError("Le client MCP est déjà connecté.")

        exit_stack = AsyncExitStack()
        self._exit_stack = exit_stack

        try:
            read_stream, write_stream = await exit_stack.enter_async_context(
                stdio_client(self._server_parameters)
            )
            self._session = await exit_stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await self._session.initialize()
        except BaseException:
            await exit_stack.aclose()
            self._exit_stack = None
            self._session = None
            raise

        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        if self._exit_stack is None:
            return False

        exit_stack = self._exit_stack
        self._exit_stack = None
        self._session = None
        return await exit_stack.__aexit__(exc_type, exc_value, traceback)

    async def list_tools(self) -> list[types.Tool]:
        """Découvre tous les outils proposés par le serveur connecté."""

        session = self._require_session()
        tools: list[types.Tool] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()

        while True:
            params = (
                types.PaginatedRequestParams(cursor=cursor)
                if cursor is not None
                else None
            )
            result = await session.list_tools(params=params)
            tools.extend(result.tools)

            next_cursor = result.next_cursor
            if next_cursor is None:
                return tools

            if next_cursor in seen_cursors:
                raise RuntimeError(
                    "Le serveur MCP a renvoyé un curseur de pagination répété."
                )

            seen_cursors.add(next_cursor)
            cursor = next_cursor

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, object] | None = None,
    ) -> types.CallToolResult | types.InputRequiredResult | types.Result:
        """Appelle un outil découvert et renvoie son résultat MCP."""

        if not name.strip():
            raise ValueError("Le nom de l'outil MCP ne peut pas être vide.")

        session = self._require_session()
        result = await session.call_tool(name, arguments)

        if isinstance(result, types.CallToolResult) and result.is_error:
            details = "\n".join(
                item.text
                for item in result.content
                if isinstance(item, types.TextContent)
            )
            if not details:
                details = "Le serveur n'a fourni aucun détail."
            raise MCPToolCallError(
                f"L'outil MCP « {name} » a échoué : {details}"
            )

        return result

    def _require_session(self) -> ClientSession:
        if self._session is None:
            raise RuntimeError(
                "Le client MCP doit être connecté avec « async with »."
            )

        return self._session
