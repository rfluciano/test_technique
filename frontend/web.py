from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import streamlit as st
from httpx import HTTPError
from ollama import ResponseError

from knowledge_agent.config import OLLAMA_MODEL

if TYPE_CHECKING:
    from knowledge_agent.agent.orchestrator import AgentResponse


@dataclass(frozen=True)
class ConversationMessage:
    role: Literal["user", "assistant"]
    content: str
    response: AgentResponse | None = None
    is_error: bool = False


async def _ask_agent(question: str) -> AgentResponse:
    from knowledge_agent.agent.orchestrator import AgentOrchestrator

    return await AgentOrchestrator().ask(question)


def _render_response_details(response: AgentResponse) -> None:
    with st.expander("Détails de la réponse"):
        st.markdown(f"**Stratégie :** `{response.strategy}`")

        tools = ", ".join(response.tools_used) if response.tools_used else "Aucun"
        st.markdown(f"**Outils utilisés :** {tools}")

        if response.sources:
            st.markdown("**Sources documentaires :**")
            for source in response.sources:
                st.markdown(f"- {source.document}, p. {source.page}")


def _render_message(message: ConversationMessage) -> None:
    with st.chat_message(message.role):
        if message.is_error:
            st.error(message.content)
        else:
            st.markdown(message.content)

        if message.response is not None:
            _render_response_details(message.response)


def main() -> None:
    st.set_page_config(
        page_title="Knowledge & Action Agent",
        layout="centered",
    )
    st.title("Knowledge & Action Agent")
    st.caption(
        "Pose une question sur le corpus ou les données métier. "
        "L'agent choisit le RAG, les outils MCP, ou les deux."
    )

    with st.sidebar:
        st.header("Assistant local")
        st.write(f"Modèle Ollama : `{OLLAMA_MODEL}`")
        st.write(
            "Le serveur MCP et sa base SQLite de démonstration sont démarrés "
            "automatiquement pendant chaque question."
        )

        if st.button("Effacer la conversation", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    messages: list[ConversationMessage] = st.session_state["messages"]
    if not messages:
        st.info(
            "Exemples : « Quelle est la politique de congés ? » ou "
            "« Quels clients travaillent dans le secteur Agriculture ? »"
        )

    for message in messages:
        _render_message(message)

    question = st.chat_input("Pose ta question")
    if not question or not question.strip():
        return

    user_message = ConversationMessage(role="user", content=question.strip())
    messages.append(user_message)
    _render_message(user_message)

    with st.chat_message("assistant"):
        with st.spinner("Recherche dans les documents et les outils..."):
            try:
                response = asyncio.run(_ask_agent(question.strip()))
            except (HTTPError, OSError, ResponseError) as error:
                error_message = ConversationMessage(
                    role="assistant",
                    content=f"Impossible de contacter un service nécessaire : {error}",
                    is_error=True,
                )
                messages.append(error_message)
                st.error(error_message.content)
                return

        assistant_message = ConversationMessage(
            role="assistant",
            content=response.answer,
            response=response,
        )
        messages.append(assistant_message)
        st.markdown(assistant_message.content)
        _render_response_details(response)


if __name__ == "__main__":
    main()
