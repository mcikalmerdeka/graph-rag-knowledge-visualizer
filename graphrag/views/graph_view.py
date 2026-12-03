"""Graph workspace: stats, visualization, tables, downloads, and Neo4j save."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from ..errors import GraphRAGError
from ..graph import GraphDocument, graph_from_json, graph_stats, graph_to_json
from ..logging_config import get_logger
from ..neo4j_store import is_neo4j_configured, save_graph_to_neo4j
from ..ui import (
    current_theme,
    format_count,
    render_metric_cards,
    render_type_legend,
    store_graph,
)
from ..visualization import build_graph_html

logger = get_logger("graph_view")


def ensure_graph_html(
    graph: GraphDocument,
    graph_html: str | None,
    graph_meta: dict,
    theme: str,
) -> tuple[str, dict]:
    """Reuse graph HTML only when it was rendered for the active theme."""
    meta = dict(graph_meta or {})
    if graph_html and meta.get("theme") == theme:
        return graph_html, meta

    meta["theme"] = theme
    return build_graph_html(graph, theme=theme), meta


def _download_stem(graph_meta: dict) -> str:
    labels = graph_meta.get("labels") or []
    if labels:
        stem = Path(str(labels[0])).stem
    else:
        stem = "knowledge_graph"
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_") or "knowledge_graph"
    return f"{cleaned}_{datetime.now():%Y-%m-%d}"


def _entity_rows(graph: GraphDocument) -> list[dict]:
    connections: dict[str, int] = {}
    for relationship in graph.relationships:
        connections[relationship.source.id] = connections.get(relationship.source.id, 0) + 1
        connections[relationship.target.id] = connections.get(relationship.target.id, 0) + 1

    return [
        {
            "Entity": node.id,
            "Type": node.type,
            "Connections": connections.get(node.id, 0),
            "Properties": ", ".join(
                f"{key}: {value}" for key, value in sorted(node.properties.items())
            )
            or "—",
        }
        for node in sorted(graph.nodes, key=lambda item: item.id.casefold())
    ]


def _relationship_rows(graph: GraphDocument) -> list[dict]:
    return [
        {
            "Source": relationship.source.id,
            "Relationship": relationship.type,
            "Target": relationship.target.id,
        }
        for relationship in sorted(
            graph.relationships,
            key=lambda item: (
                item.source.id.casefold(),
                item.type,
                item.target.id.casefold(),
            ),
        )
    ]


def _render_json_import(theme: str) -> None:
    with st.popover("Load graph JSON", icon=":material/upload_file:"):
        uploaded = st.file_uploader(
            "Graph JSON",
            type=["json"],
            key="graph_view_json",
        )
        load = st.button("Load graph", type="primary", disabled=uploaded is None)
        if not load or uploaded is None:
            return

        try:
            loaded = graph_from_json(uploaded.getvalue().decode("utf-8"))
            theme = current_theme()
            html = build_graph_html(loaded.graph, theme=theme)
            source_meta = dict(loaded.source_meta)
            source_meta["theme"] = theme
            store_graph(loaded.graph, html, None, source_meta)
            st.toast("Knowledge graph restored")
            st.rerun()
        except GraphRAGError as exc:
            st.error(str(exc))
        except Exception:
            logger.exception("Could not import graph JSON")
            st.error("Could not import that graph file.")


def _render_neo4j_save(graph: GraphDocument, graph_source: str | None) -> None:
    if not is_neo4j_configured():
        st.caption("Session only. Download JSON or configure Neo4j Aura to persist.")
        return

    if st.button("Save to Neo4j", icon=":material/database_upload:"):
        with st.status("Saving graph to Neo4j…", expanded=True) as status:
            try:
                save_graph_to_neo4j(graph, source_text=graph_source)
            except GraphRAGError as exc:
                status.update(label="Could not save to Neo4j", state="error")
                st.error(str(exc))
            except Exception:
                logger.exception("Unexpected Neo4j save failure")
                status.update(label="Could not save to Neo4j", state="error")
                st.error("Could not save the graph to Neo4j.")
            else:
                st.session_state.neo4j_saved = True
                status.update(label="Saved to Neo4j", state="complete")
                st.toast("Graph saved to Neo4j")


def render_graph_view(
    graph: GraphDocument,
    graph_html: str | None,
    graph_source: str | None,
    graph_meta: dict,
    theme: str,
) -> None:
    """Render the active knowledge graph and its actions."""
    graph_html, graph_meta = ensure_graph_html(graph, graph_html, graph_meta, theme)
    if st.session_state.graph_html != graph_html:
        st.session_state.graph_html = graph_html
    if st.session_state.graph_meta != graph_meta:
        st.session_state.graph_meta = graph_meta

    stats = graph_stats(graph)
    chunks = int(graph_meta.get("chunks", 0) or 0)
    render_metric_cards(stats, chunks)

    json_data = graph_to_json(graph, graph_meta)
    stem = _download_stem(graph_meta)

    with st.container(horizontal=True):
        st.download_button(
            "Download graph JSON",
            data=json_data,
            file_name=f"{stem}.json",
            mime="application/json",
            icon=":material/download:",
        )
        if graph_html:
            st.download_button(
                "Download interactive HTML",
                data=graph_html,
                file_name=f"{stem}.html",
                mime="text/html",
                icon=":material/download:",
            )
        _render_json_import(theme)
        _render_neo4j_save(graph, graph_source)

    if st.session_state.get("neo4j_saved"):
        st.caption("Saved to Neo4j this session.")

    with st.container(border=True):
        st.subheader("Knowledge graph")
        st.caption("Drag to pan, scroll to zoom. Node size reflects connections.")
        render_type_legend(graph)
        if graph_html:
            components.html(graph_html, height=640, scrolling=False)
        else:
            st.caption("The interactive visualization is unavailable for this graph.")

    if not graph.relationships:
        st.warning(
            "This graph has no relationships, so the graph view and Q&A will be limited."
        )

    with st.expander("Entities and relationships", icon=":material/table_chart:"):
        st.caption(f"Entities · {format_count(stats.total_nodes)}")
        st.dataframe(_entity_rows(graph), hide_index=True)
        st.caption(f"Relationships · {format_count(stats.total_relationships)}")
        st.dataframe(_relationship_rows(graph), hide_index=True)

    with st.expander("Source text", icon=":material/article:"):
        labels = graph_meta.get("labels") or []
        characters = int(graph_meta.get("characters", 0) or 0)
        if labels:
            st.caption("Sources: " + ", ".join(str(label) for label in labels))
        st.caption(
            f"{format_count(characters)} characters · {format_count(chunks)} chunks"
        )
        if graph_source:
            preview = graph_source[:20_000]
            if len(graph_source) > 20_000:
                preview += "\n\n… (truncated)"
            st.text(preview)
        else:
            st.caption("Source text is unavailable for imported graphs.")
