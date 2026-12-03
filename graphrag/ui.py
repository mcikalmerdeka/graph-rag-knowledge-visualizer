"""Shared presentation helpers for the Graph RAG UI."""

from __future__ import annotations

import streamlit as st

from .graph import GraphDocument, GraphStats, graph_stats
from .retrieval import coverage_label

_STATIC_QUESTIONS = [
    "Summarize the graph.",
    "Which entities have the most connections?",
]


def format_count(value: int) -> str:
    """Format an integer with thousands separators."""
    return f"{value:,}"


def format_bytes(size: int | None) -> str:
    """Format a byte count for source metadata."""
    if size is None:
        return "—"
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            if unit == "B":
                return f"{value:.0f} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def suggested_questions(graph: GraphDocument) -> list[str]:
    """Build up to four graph-specific suggested questions."""
    stats = graph_stats(graph)
    suggestions: list[str] = []

    if stats.top_connected:
        suggestions.append(f"What is connected to {stats.top_connected[0][0]}?")
    if stats.node_types:
        top_type = min(
            stats.node_types.items(),
            key=lambda item: (-item[1], item[0]),
        )[0]
        suggestions.append(f"What {top_type} entities are in the graph?")

    suggestions.extend(_STATIC_QUESTIONS)
    deduplicated = list(dict.fromkeys(suggestions))
    return deduplicated[:4]


def current_theme() -> str:
    """Return the active Streamlit theme base, defaulting to light."""
    try:
        theme = st.context.theme.base
    except Exception:  # noqa: BLE001 - theme context is not always available
        theme = None
    return theme if theme in {"light", "dark"} else "light"


def store_graph(
    graph: GraphDocument,
    graph_html: str,
    source_text: str | None,
    source_meta: dict,
) -> None:
    """Replace the active graph and reset chat state."""
    st.session_state.graph = graph
    st.session_state.graph_html = graph_html
    st.session_state.graph_source = source_text
    st.session_state.graph_meta = source_meta
    st.session_state.messages = []
    st.session_state.neo4j_saved = False
    st.session_state.suggestion_nonce = st.session_state.get("suggestion_nonce", 0) + 1
    # The view widget may already be instantiated (graph-view import), so the
    # desired view is applied by the composition root before the next widget render.
    st.session_state.pending_view = "Knowledge graph"


def render_metric_cards(stats: GraphStats, source_chunks: int) -> None:
    """Render the four graph summary metrics."""
    values = [
        ("Entities", format_count(stats.total_nodes)),
        ("Relationships", format_count(stats.total_relationships)),
        ("Entity types", format_count(len(stats.node_types))),
        ("Source chunks", format_count(source_chunks)),
    ]
    columns = st.columns(4)
    for column, (label, value) in zip(columns, values):
        with column.container(border=True):
            st.metric(label, value)


def render_type_legend(graph: GraphDocument) -> None:
    """Render a compact badge legend for the most common entity types."""
    stats = graph_stats(graph)
    top_types = sorted(stats.node_types.items(), key=lambda item: (-item[1], item[0]))[:6]
    if not top_types:
        return
    colors = ["blue", "green", "orange", "violet", "red", "gray"]
    with st.container(horizontal=True):
        for (node_type, count), color in zip(top_types, colors):
            st.badge(f"{node_type} · {count}", color=color)


def coverage_badge(coverage: float) -> None:
    """Render the context coverage badge."""
    label, color = coverage_label(coverage)
    st.badge(label, color=color)


def render_sources(sources: dict) -> None:
    """Render the entities and relationships used by an answer."""
    entities = sources.get("entities", []) if sources else []
    relationships = sources.get("relationships", []) if sources else []
    if not entities and not relationships:
        st.caption("No sources were returned for this answer.")
        return

    with st.expander(
        f"Sources · {len(entities)} entities · {len(relationships)} relationships",
        icon=":material/account_tree:",
    ):
        if entities:
            st.caption("Entities")
            st.dataframe(
                [
                    {
                        "Entity": entity["id"],
                        "Type": entity["type"],
                        "Properties": ", ".join(
                            f"{key}: {value}"
                            for key, value in sorted(entity.get("properties", {}).items())
                        )
                        or "—",
                    }
                    for entity in entities
                ],
                hide_index=True,
            )
        if relationships:
            st.caption("Relationships")
            st.dataframe(
                [
                    {
                        "Source": relationship["source"],
                        "Relationship": relationship["type"],
                        "Target": relationship["target"],
                    }
                    for relationship in relationships
                ],
                hide_index=True,
            )
