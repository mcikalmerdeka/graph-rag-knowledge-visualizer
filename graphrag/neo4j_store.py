"""Optional Neo4j Aura persistence, loaded lazily and never required at boot."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_community.graphs.graph_document import (
    GraphDocument as LCGraphDocument,
)
from langchain_community.graphs.graph_document import (
    Node as LCNode,
)
from langchain_community.graphs.graph_document import (
    Relationship as LCRelationship,
)
from langchain_core.documents import Document
from langchain_neo4j import Neo4jGraph

from .config import get_secret
from .errors import Neo4jError
from .graph import GraphDocument
from .logging_config import get_logger

logger = get_logger("neo4j")


@dataclass(frozen=True)
class Neo4jConfig:
    """Connection details for a Neo4j Aura or local instance."""

    uri: str
    username: str
    password: str
    database: str = "neo4j"


def get_neo4j_config() -> Neo4jConfig | None:
    """Read Neo4j settings from env or Streamlit secrets."""
    uri = get_secret("NEO4J_URI")
    username = get_secret("NEO4J_USERNAME")
    password = get_secret("NEO4J_PASSWORD")
    if not (uri and username and password):
        return None

    return Neo4jConfig(
        uri=uri,
        username=username,
        password=password,
        database=get_secret("NEO4J_DATABASE") or "neo4j",
    )


def is_neo4j_configured() -> bool:
    """Return whether the optional graph database has credentials."""
    return get_neo4j_config() is not None


def _to_lc_graph_document(
    graph: GraphDocument,
    source_text: str | None,
) -> LCGraphDocument:
    """Convert the domain graph to LangChain's graph document types."""
    lc_nodes = [
        LCNode(id=node.id, type=node.type, properties=dict(node.properties))
        for node in graph.nodes
    ]
    lc_relationships = [
        LCRelationship(
            source=LCNode(
                id=relationship.source.id,
                type=relationship.source.type,
                properties=dict(relationship.source.properties),
            ),
            target=LCNode(
                id=relationship.target.id,
                type=relationship.target.type,
                properties=dict(relationship.target.properties),
            ),
            type=relationship.type,
            properties=dict(relationship.properties),
        )
        for relationship in graph.relationships
    ]
    # LangChain's GraphDocument requires a source Document even when the
    # caller saves without source provenance.
    return LCGraphDocument(
        nodes=lc_nodes,
        relationships=lc_relationships,
        source=Document(page_content=source_text or ""),
    )


def save_graph_to_neo4j(
    graph: GraphDocument,
    *,
    source_text: str | None = None,
    config: Neo4jConfig | None = None,
) -> None:
    """Save the graph to Neo4j; never called during app boot."""
    resolved_config = config or get_neo4j_config()
    if resolved_config is None:
        raise Neo4jError(
            "Neo4j is not configured. Add NEO4J_URI, NEO4J_USERNAME, and "
            "NEO4J_PASSWORD to .env or Streamlit secrets."
        )

    database_graph = None
    try:
        database_graph = Neo4jGraph(
            url=resolved_config.uri,
            username=resolved_config.username,
            password=resolved_config.password,
            database=resolved_config.database,
        )
        database_graph.add_graph_documents(
            [_to_lc_graph_document(graph, source_text)],
            include_source=bool(source_text),
        )
        logger.info(
            "Saved graph with %s nodes and %s relationships to Neo4j",
            len(graph.nodes),
            len(graph.relationships),
        )
    except Exception as exc:
        logger.error("Neo4j save failed (%s)", type(exc).__name__)
        raise Neo4jError(
            "Could not save the graph to Neo4j. Check the URI, credentials, "
            "and Aura network access."
        ) from exc
    finally:
        driver = getattr(database_graph, "_driver", None)
        if driver is not None:
            try:
                driver.close()
            except Exception:  # noqa: BLE001 - closing is best effort
                logger.debug("Could not close the Neo4j driver")
