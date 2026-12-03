"""Chat over the active knowledge graph."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st
from langchain_core.language_models import BaseChatModel

from ..errors import GraphRAGError
from ..graph import GraphDocument
from ..logging_config import get_logger
from ..retrieval import GraphIndex, answer_question, sources_from_context
from ..ui import coverage_badge, render_sources, suggested_questions

logger = get_logger("chat")


def _process_prompt(
    prompt: str,
    graph: GraphDocument,
    effort: str,
    model_factory: Callable[[str], BaseChatModel],
) -> bool:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    history = st.session_state.messages[:-1]
    index = GraphIndex(graph)
    condense_model = model_factory("None") if history else None

    result = None
    error_message = None

    with st.chat_message("assistant"):
        with st.status("Searching the graph…", expanded=False) as status:
            try:
                result = answer_question(
                    prompt,
                    index,
                    model_factory(effort),
                    chat_history=history,
                    condense_model=condense_model,
                    on_status=lambda message: status.update(label=message),
                )
            except GraphRAGError as exc:
                status.update(label="Could not answer", state="error")
                error_message = str(exc)
            except Exception:
                logger.exception("Unexpected answer failure")
                status.update(label="Could not answer", state="error")
                error_message = "Could not answer that question."
            else:
                status.update(label="Answer ready", state="complete")

        if error_message is not None:
            st.error(error_message)
            return False

        st.markdown(result.answer)
        coverage_badge(result.coverage)
        sources = sources_from_context(result.context)
        render_sources(sources)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result.answer,
            "sources": sources,
            "coverage": result.coverage,
            "standalone_question": result.standalone_question,
        }
    )
    return True


def render_chat(
    graph: GraphDocument,
    effort: str,
    model_factory: Callable[[str], BaseChatModel],
) -> None:
    """Render conversation history and handle the next question."""
    st.subheader("Ask the graph")
    st.caption(
        "Answers are grounded in the extracted graph. Open Sources to inspect the evidence."
    )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                coverage_badge(float(message.get("coverage", 0)))
                render_sources(message.get("sources", {}))

    suggestions = suggested_questions(graph)
    nonce = st.session_state.get("suggestion_nonce", 0)
    message_count = len(st.session_state.messages)

    if not message_count:
        selected = st.pills(
            "Suggested questions",
            suggestions,
            label_visibility="collapsed",
            key=f"suggested_questions_empty_{nonce}",
        )
    else:
        with st.expander("Suggested questions", icon=":material/lightbulb:"):
            selected = st.pills(
                "Suggested questions",
                suggestions,
                label_visibility="collapsed",
                key=f"suggested_questions_{nonce}_{message_count}",
            )

    if selected:
        if _process_prompt(selected, graph, effort, model_factory):
            st.rerun()
        return

    prompt = st.chat_input("Ask a question about this knowledge graph…")
    if prompt and _process_prompt(prompt, graph, effort, model_factory):
        st.rerun()
