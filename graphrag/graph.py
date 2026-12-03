"""Knowledge graph domain models, merge rules, statistics, and indexing."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import networkx as nx

from .errors import GraphLoadError
from .logging_config import get_logger

logger = get_logger("graph")

GRAPH_JSON_VERSION = 1


@dataclass
class Node:
    """A knowledge graph entity."""

    id: str
    type: str
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class Relationship:
    """A directed relationship between two entities."""

    source: Node
    target: Node
    type: str
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphDocument:
    """The graph extracted from one or more chunks."""

    nodes: list[Node]
    relationships: list[Relationship]
    source: str | None = None


@dataclass(frozen=True)
class GraphStats:
    """Summary statistics used by the UI and tests."""

    total_nodes: int
    total_relationships: int
    node_types: dict[str, int]
    relationship_types: dict[str, int]
    density: float
    top_connected: tuple[tuple[str, int], ...]


def normalize_key(value: str) -> str:
    """Normalize an entity name for case-insensitive matching."""
    return " ".join(value.split()).casefold()


def merge_graph_documents(documents: Sequence[GraphDocument]) -> GraphDocument:
    """Merge per-chunk graphs, deduplicating entities and relationships."""
    nodes_by_key: dict[str, Node] = {}
    relationships_by_key: dict[tuple[str, str, str], Relationship] = {}

    for document in documents:
        for node in document.nodes:
            key = normalize_key(node.id)
            if not key:
                logger.warning("Skipping node with empty ID")
                continue

            existing = nodes_by_key.get(key)
            if existing is None:
                nodes_by_key[key] = Node(
                    id=node.id.strip(),
                    type=node.type.strip(),
                    properties=dict(node.properties),
                )
                continue

            if node.type and existing.type and node.type.casefold() != existing.type.casefold():
                logger.warning(
                    "Conflicting types for entity %s: %s vs %s; keeping %s",
                    existing.id,
                    existing.type,
                    node.type,
                    existing.type,
                )
            elif not existing.type and node.type:
                existing.type = node.type.strip()

            for property_name, value in node.properties.items():
                if property_name not in existing.properties:
                    existing.properties[property_name] = value

    for document in documents:
        for relationship in document.relationships:
            source_key = normalize_key(relationship.source.id)
            target_key = normalize_key(relationship.target.id)
            relation_type = relationship.type.strip().upper()
            key = (source_key, relation_type, target_key)

            source = nodes_by_key.get(source_key)
            target = nodes_by_key.get(target_key)
            if source is None or target is None:
                logger.warning(
                    "Dropping relationship %s -> %s because an endpoint is missing",
                    relationship.source.id,
                    relationship.target.id,
                )
                continue

            existing = relationships_by_key.get(key)
            if existing is None:
                relationships_by_key[key] = Relationship(
                    source=source,
                    target=target,
                    type=relation_type,
                    properties=dict(relationship.properties),
                )
                continue

            for property_name, value in relationship.properties.items():
                if property_name not in existing.properties:
                    existing.properties[property_name] = value

    return GraphDocument(
        nodes=list(nodes_by_key.values()),
        relationships=list(relationships_by_key.values()),
        source=None,
    )


def build_networkx_graph(graph: GraphDocument) -> nx.DiGraph:
    """Build a directed NetworkX graph for traversal and statistics."""
    result = nx.DiGraph()
    for node in graph.nodes:
        result.add_node(node.id, type=node.type, properties=dict(node.properties))
    for relationship in graph.relationships:
        result.add_edge(
            relationship.source.id,
            relationship.target.id,
            relation=relationship.type,
            properties=dict(relationship.properties),
        )
    return result


def graph_stats(graph: GraphDocument) -> GraphStats:
    """Count entities, relationship types, density, and top-connected nodes."""
    networkx_graph = build_networkx_graph(graph)
    node_types = Counter(node.type for node in graph.nodes)
    relationship_types = Counter(relationship.type for relationship in graph.relationships)
    top_connected = tuple(
        sorted(
            ((name, degree) for name, degree in networkx_graph.degree()),
            key=lambda item: (-item[1], item[0]),
        )[:5]
    )

    return GraphStats(
        total_nodes=len(graph.nodes),
        total_relationships=len(graph.relationships),
        node_types=dict(node_types),
        relationship_types=dict(relationship_types),
        density=nx.density(networkx_graph),
        top_connected=top_connected,
    )


@dataclass(frozen=True)
class LoadedGraph:
    """A graph plus the source metadata restored from JSON."""

    graph: GraphDocument
    source_meta: dict[str, Any]


def _sorted_properties(properties: dict[str, Any]) -> dict[str, Any]:
    return {key: properties[key] for key in sorted(properties)}


def _source_meta_from(value: Any, *, strict: bool) -> dict[str, Any]:
    """Normalize source metadata, optionally rejecting malformed values."""
    if value is None:
        value = {}
    if not isinstance(value, dict):
        if strict:
            raise GraphLoadError("source must be a JSON object.")
        value = {}

    labels_value = value.get("labels", [])
    if isinstance(labels_value, str):
        labels = [labels_value]
    elif isinstance(labels_value, (list, tuple)):
        labels = [str(label) for label in labels_value]
    elif strict:
        raise GraphLoadError("source.labels must be a string or JSON array.")
    else:
        labels = []

    def _count(name: str) -> int:
        raw = value.get(name, 0)
        try:
            parsed = int(raw)
        except (TypeError, ValueError) as exc:
            if strict:
                raise GraphLoadError(f"source.{name} must be an integer.") from exc
            return 0
        if parsed < 0:
            if strict:
                raise GraphLoadError(f"source.{name} must be non-negative.")
            return 0
        return parsed

    created_at = value.get("created_at")
    if created_at is not None and not isinstance(created_at, str):
        if strict:
            raise GraphLoadError("source.created_at must be a string.")
        created_at = None

    return {
        "labels": labels,
        "chunks": _count("chunks"),
        "characters": _count("characters"),
        "created_at": created_at,
    }


def graph_to_dict(
    graph: GraphDocument,
    source_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize a graph to the versioned JSON payload dictionary."""
    normalized = _source_meta_from(source_meta, strict=False)
    created_at = normalized["created_at"] or datetime.now().isoformat(timespec="seconds")
    source = {
        "labels": normalized["labels"],
        "chunks": normalized["chunks"],
        "characters": normalized["characters"],
    }

    nodes = [
        {
            "id": node.id,
            "type": node.type,
            "properties": _sorted_properties(node.properties),
        }
        for node in sorted(graph.nodes, key=lambda item: (normalize_key(item.id), item.id))
    ]
    relationships = [
        {
            "source": relationship.source.id,
            "target": relationship.target.id,
            "type": relationship.type,
            "properties": _sorted_properties(relationship.properties),
        }
        for relationship in sorted(
            graph.relationships,
            key=lambda item: (
                normalize_key(item.source.id),
                item.type,
                normalize_key(item.target.id),
            ),
        )
    ]

    return {
        "version": GRAPH_JSON_VERSION,
        "created_at": created_at,
        "source": source,
        "nodes": nodes,
        "relationships": relationships,
    }


def graph_to_json(
    graph: GraphDocument,
    source_meta: dict[str, Any] | None = None,
) -> str:
    """Serialize a graph to deterministic, human-readable JSON."""
    return json.dumps(
        graph_to_dict(graph, source_meta),
        indent=2,
        ensure_ascii=False,
    )


def _expect_dict(value: Any, description: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise GraphLoadError(f"{description} must be a JSON object.")
    return value


def _expect_list(value: Any, description: str) -> list[Any]:
    if not isinstance(value, list):
        raise GraphLoadError(f"{description} must be a JSON array.")
    return value


def _properties_from(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise GraphLoadError("Node and relationship properties must be JSON objects.")
    return dict(value)


def graph_from_dict(data: dict[str, Any]) -> LoadedGraph:
    """Validate and restore a graph from a versioned payload dictionary."""
    payload = _expect_dict(data, "Graph payload")
    version = payload.get("version")
    if version != GRAPH_JSON_VERSION:
        raise GraphLoadError(
            f"Unsupported graph JSON version {version!r}; expected {GRAPH_JSON_VERSION}."
        )

    raw_nodes: list[Node] = []
    for index, item in enumerate(_expect_list(payload.get("nodes"), "nodes")):
        node_data = _expect_dict(item, f"nodes[{index}]")
        node_id = node_data.get("id")
        node_type = node_data.get("type", "")
        if not isinstance(node_id, str) or not node_id.strip():
            raise GraphLoadError(f"nodes[{index}].id must be a non-empty string.")
        raw_nodes.append(
            Node(
                id=node_id.strip(),
                type=str(node_type).strip(),
                properties=_properties_from(node_data.get("properties")),
            )
        )

    merged_nodes = merge_graph_documents([GraphDocument(nodes=raw_nodes, relationships=[])])
    nodes_by_key = {normalize_key(node.id): node for node in merged_nodes.nodes}

    raw_relationships: list[Relationship] = []
    missing_endpoints: set[str] = set()
    for index, item in enumerate(
        _expect_list(payload.get("relationships", []), "relationships")
    ):
        relationship_data = _expect_dict(item, f"relationships[{index}]")
        source_id = relationship_data.get("source")
        target_id = relationship_data.get("target")
        relationship_type = relationship_data.get("type")
        if not isinstance(source_id, str) or not source_id.strip():
            raise GraphLoadError(f"relationships[{index}].source must be a string.")
        if not isinstance(target_id, str) or not target_id.strip():
            raise GraphLoadError(f"relationships[{index}].target must be a string.")
        if not isinstance(relationship_type, str) or not relationship_type.strip():
            raise GraphLoadError(f"relationships[{index}].type must be a string.")

        source = nodes_by_key.get(normalize_key(source_id))
        target = nodes_by_key.get(normalize_key(target_id))
        if source is None:
            missing_endpoints.add(source_id)
            continue
        if target is None:
            missing_endpoints.add(target_id)
            continue

        raw_relationships.append(
            Relationship(
                source=source,
                target=target,
                type=relationship_type.strip(),
                properties=_properties_from(relationship_data.get("properties")),
            )
        )

    if missing_endpoints:
        missing = ", ".join(sorted(missing_endpoints))
        raise GraphLoadError(f"Relationship endpoints not found: {missing}")

    graph = merge_graph_documents(
        [GraphDocument(nodes=merged_nodes.nodes, relationships=raw_relationships)]
    )
    source_meta = _source_meta_from(payload.get("source"), strict=True)
    created_at = payload.get("created_at")
    if created_at is not None and not isinstance(created_at, str):
        raise GraphLoadError("created_at must be a string.")
    source_meta["created_at"] = created_at
    return LoadedGraph(graph=graph, source_meta=source_meta)


def graph_from_json(text: str) -> LoadedGraph:
    """Parse and validate a graph from JSON text."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise GraphLoadError(f"Invalid graph JSON: {exc.msg}") from exc
    return graph_from_dict(payload)
