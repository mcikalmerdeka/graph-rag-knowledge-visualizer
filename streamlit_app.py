"""Graph RAG Knowledge Visualizer — Streamlit composition root."""

from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

from graphrag.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    get_api_key,
    get_secret,
)
from graphrag.graph import graph_stats
from graphrag.logging_config import setup_logger
from graphrag.models import EFFORT_LABELS, build_language_model
from graphrag.neo4j_store import is_neo4j_configured
from graphrag.ui import current_theme
from graphrag.views.about import render_about
from graphrag.views.onboarding import render_onboarding

load_dotenv()
setup_logger()

st.set_page_config(
    page_title="Graph RAG Knowledge Visualizer",
    page_icon=":material/hub:",
    layout="wide",
)


def init_session_state() -> None:
    st.session_state.setdefault("graph", None)
    st.session_state.setdefault("graph_html", None)
    st.session_state.setdefault("graph_source", None)
    st.session_state.setdefault("graph_meta", {})
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("effort", "Low")
    st.session_state.setdefault("chunk_size", DEFAULT_CHUNK_SIZE)
    st.session_state.setdefault("chunk_overlap", DEFAULT_CHUNK_OVERLAP)
    st.session_state.setdefault("view", "Knowledge graph")
    st.session_state.setdefault("neo4j_saved", False)
    st.session_state.setdefault("suggestion_nonce", 0)


@st.cache_resource
def get_language_model(effort: str):
    return build_language_model(effort)


def render_setup_panel() -> None:
    st.error("OpenAI API key is not configured, so the app cannot build a graph.")

    st.markdown("**Local `.env`**")
    st.code(
        "OPENAI_API_KEY=sk-...\n"
        "# optional Neo4j Aura\n"
        "NEO4J_URI=neo4j+s://...\n"
        "NEO4J_USERNAME=neo4j\n"
        "NEO4J_PASSWORD=...\n"
        "NEO4J_DATABASE=neo4j",
        language="bash",
    )

    st.markdown("**Streamlit Cloud Secrets (TOML)**")
    st.code(
        'OPENAI_API_KEY = "sk-..."\n'
        "# optional Neo4j Aura\n"
        'NEO4J_URI = "neo4j+s://..."\n'
        'NEO4J_USERNAME = "neo4j"\n'
        'NEO4J_PASSWORD = "..."\n'
        'NEO4J_DATABASE = "neo4j"',
        language="toml",
    )
    st.caption(
        "`.env` uses KEY=value; Streamlit Secrets use TOML. Never commit either file."
    )


def clear_chat() -> None:
    st.session_state.messages = []
    st.session_state.suggestion_nonce = st.session_state.get("suggestion_nonce", 0) + 1
    st.toast("Chat cleared")


@st.dialog("Start a new graph")
def confirm_new_graph() -> None:
    st.warning("This clears the current graph and chat history.")
    left, right = st.columns(2)
    if left.button("Start over", type="primary"):
        st.session_state.graph = None
        st.session_state.graph_html = None
        st.session_state.graph_source = None
        st.session_state.graph_meta = {}
        st.session_state.messages = []
        st.session_state.neo4j_saved = False
        st.session_state.suggestion_nonce = st.session_state.get("suggestion_nonce", 0) + 1
        st.session_state.view = "Knowledge graph"
        st.rerun()
    if right.button("Cancel"):
        st.rerun()


def render_sidebar() -> str:
    with st.sidebar:
        st.badge("GPT-6 Luna", icon=":material/model_training:", color="blue")
        st.caption("gpt-6-luna · OpenAI")

        st.segmented_control(
            "Reasoning effort",
            EFFORT_LABELS,
            key="effort",
            help="Lower effort is faster and cheaper; higher effort is slower and more thorough.",
        )
        effort = st.session_state.get("effort") or "Low"
        st.caption("Effort controls reasoning depth for extraction and answers.")

        graph = st.session_state.graph
        with st.container(horizontal=True):
            new_graph = st.button(
                "New graph",
                icon=":material/add_circle:",
                type="tertiary",
                disabled=graph is None,
            )
            clear = st.button(
                "Clear chat",
                icon=":material/delete_sweep:",
                type="tertiary",
                disabled=not st.session_state.messages,
            )
        if new_graph:
            confirm_new_graph()
        if clear:
            clear_chat()

        with st.expander("Graph settings", icon=":material/tune:"):
            st.number_input(
                "Chunk size",
                min_value=300,
                max_value=6000,
                step=100,
                key="chunk_size",
                help="Characters per extraction chunk. Larger chunks mean fewer calls.",
            )
            st.number_input(
                "Chunk overlap",
                min_value=0,
                max_value=1000,
                step=50,
                key="chunk_overlap",
                help="Characters shared between chunks to preserve context.",
            )
            st.caption("Applies to the next graph you build.")

        with st.expander("Graph database", icon=":material/database:"):
            if is_neo4j_configured():
                st.badge("Neo4j configured", color="green")
                st.caption(
                    f"Database: {get_secret('NEO4J_DATABASE') or 'neo4j'}"
                )
            else:
                st.badge("Session only", color="gray")
                st.caption(
                    "Download graph JSON to keep a graph, or add Neo4j Aura "
                    "credentials to enable saving."
                )

        with st.expander("About", icon=":material/info:"):
            render_about()

        st.caption("Graph RAG Knowledge Visualizer · v0.2.0")

    return effort


def render_header(effort: str) -> None:
    st.title("Graph RAG Knowledge Visualizer")
    st.caption("Turn text into an explorable knowledge graph — then ask it questions.")

    graph = st.session_state.graph
    meta = st.session_state.graph_meta or {}
    with st.container(horizontal=True):
        st.badge(
            f"GPT-6 Luna · {effort}",
            icon=":material/model_training:",
            color="blue",
        )
        st.badge(
            "Neo4j configured" if is_neo4j_configured() else "Session only",
            icon=":material/database:",
            color="green" if is_neo4j_configured() else "gray",
        )
        if graph is not None:
            stats = graph_stats(graph)
            st.badge(
                f"{stats.total_nodes} entities · {stats.total_relationships} relationships",
                icon=":material/account_tree:",
                color="gray",
            )
            st.badge(
                f"{meta.get('chunks', 0)} chunks",
                icon=":material/content_cut:",
                color="gray",
            )


init_session_state()

if not get_api_key():
    render_setup_panel()
    st.stop()
else:
    effort = render_sidebar()
    render_header(effort)

    graph = st.session_state.graph
    theme = current_theme()

    if graph is None:
        render_onboarding(
            effort,
            st.session_state.chunk_size,
            st.session_state.chunk_overlap,
            get_language_model,
        )
    else:
        # A graph import/generation can request a view change after the previous
        # view widget was already instantiated. Apply it before the next widget.
        if "pending_view" in st.session_state:
            st.session_state.view = st.session_state.pop("pending_view")

        view = st.segmented_control(
            "View",
            ["Knowledge graph", "Ask the graph"],
            key="view",
        )
        if view is None:
            view = "Knowledge graph"

        if view == "Knowledge graph":
            from graphrag.views.graph_view import render_graph_view

            render_graph_view(
                graph,
                st.session_state.graph_html,
                st.session_state.graph_source,
                st.session_state.graph_meta or {},
                theme,
            )
        else:
            from graphrag.views.chat import render_chat

            render_chat(graph, effort, get_language_model)
