from __future__ import annotations

import logging

import networkx as nx

from graphrag.graph import (
    GraphDocument,
    Node,
    Relationship,
    build_networkx_graph,
    graph_stats,
    merge_graph_documents,
    normalize_key,
)


def make_graphs() -> list[GraphDocument]:
    tesla = Node(id="Tesla", type="Organization")
    elon = Node(id="Elon Musk", type="Person")
    spacex = Node(id="SpaceX", type="Organization")
    return [
        GraphDocument(
            nodes=[tesla, elon],
            relationships=[Relationship(source=tesla, target=elon, type="FOUNDED_BY")],
            source="first",
        ),
        GraphDocument(
            nodes=[
                Node(id="tesla", type="Company", properties={"founded": "2003"}),
                Node(id="Elon Musk", type="Person", properties={"role": "CEO"}),
                spacex,
            ],
            relationships=[
                Relationship(source=elon, target=tesla, type="CEO_OF"),
                Relationship(source=elon, target=spacex, type="FOUNDED"),
            ],
            source="second",
        ),
    ]


def test_normalize_key_collapses_case_and_whitespace():
    assert normalize_key("  Elon   Musk ") == "elon musk"
    assert normalize_key("TESLA") == "tesla"


def test_merge_deduplicates_nodes_case_insensitively():
    merged = merge_graph_documents(make_graphs())

    assert len(merged.nodes) == 3
    assert {node.id for node in merged.nodes} == {"Tesla", "Elon Musk", "SpaceX"}
    assert merged.source is None


def test_merge_fills_missing_properties_and_keeps_existing():
    merged = merge_graph_documents(make_graphs())
    tesla = next(node for node in merged.nodes if normalize_key(node.id) == "tesla")
    elon = next(node for node in merged.nodes if normalize_key(node.id) == "elon musk")

    assert tesla.properties == {"founded": "2003"}
    assert elon.properties == {"role": "CEO"}


def test_merge_keeps_first_type_on_conflict(caplog):
    caplog.set_level(logging.WARNING)
    merged = merge_graph_documents(make_graphs())
    tesla = next(node for node in merged.nodes if normalize_key(node.id) == "tesla")

    assert tesla.type == "Organization"
    assert "conflicting types" in caplog.text.lower()


def test_merge_deduplicates_relationships_by_source_type_target():
    merged = merge_graph_documents(make_graphs())

    keys = {
        (normalize_key(rel.source.id), rel.type, normalize_key(rel.target.id))
        for rel in merged.relationships
    }
    assert keys == {
        ("tesla", "FOUNDED_BY", "elon musk"),
        ("elon musk", "CEO_OF", "tesla"),
        ("elon musk", "FOUNDED", "spacex"),
    }


def test_merge_drops_relationship_with_missing_endpoint():
    elon = Node(id="Elon Musk", type="Person")
    ghost = Node(id="Ghost", type="Person")
    document = GraphDocument(
        nodes=[elon],
        relationships=[Relationship(source=ghost, target=elon, type="KNOWS")],
    )

    merged = merge_graph_documents([document])

    assert merged.relationships == []


def test_graph_stats_counts_types_density_and_top_connected():
    merged = merge_graph_documents(make_graphs())
    stats = graph_stats(merged)

    assert stats.total_nodes == 3
    assert stats.total_relationships == 3
    assert stats.node_types == {"Organization": 2, "Person": 1}
    assert stats.relationship_types == {"FOUNDED_BY": 1, "CEO_OF": 1, "FOUNDED": 1}
    assert stats.density > 0
    assert stats.top_connected[0][0] == "Elon Musk"


def test_build_networkx_graph_preserves_node_and_edge_attributes():
    merged = merge_graph_documents(make_graphs())
    graph = build_networkx_graph(merged)

    assert isinstance(graph, nx.DiGraph)
    assert graph.nodes["Tesla"]["type"] == "Organization"
    assert graph.nodes["Tesla"]["properties"] == {"founded": "2003"}
    assert graph.edges["Tesla", "Elon Musk"]["relation"] == "FOUNDED_BY"

import json

import pytest

from graphrag.errors import GraphLoadError
from graphrag.graph import (
    LoadedGraph,
    graph_from_dict,
    graph_from_json,
    graph_to_dict,
    graph_to_json,
)


def test_graph_json_round_trips_and_is_deterministic():
    merged = merge_graph_documents(make_graphs())
    source_meta = {
        "labels": ["first.txt", "second.txt"],
        "chunks": 2,
        "characters": 123,
        "created_at": "2026-12-03T10:15:00",
    }

    first = graph_to_json(merged, source_meta)
    second = graph_to_json(merged, source_meta)
    loaded = graph_from_json(first)

    assert first == second
    assert isinstance(loaded, LoadedGraph)
    assert len(loaded.graph.nodes) == 3
    assert len(loaded.graph.relationships) == 3
    assert loaded.source_meta["labels"] == ["first.txt", "second.txt"]
    assert loaded.source_meta["created_at"] == "2026-12-03T10:15:00"
    payload = json.loads(first)
    assert payload["version"] == 1
    assert [node["id"] for node in payload["nodes"]] == sorted(
        node["id"] for node in payload["nodes"]
    )


def test_graph_json_rejects_unsupported_version():
    payload = graph_to_dict(merge_graph_documents(make_graphs()))
    payload["version"] = 2

    with pytest.raises(GraphLoadError, match="version"):
        graph_from_dict(payload)


def test_graph_json_rejects_missing_relationship_endpoint():
    payload = {
        "version": 1,
        "source": {},
        "nodes": [{"id": "Tesla", "type": "Organization", "properties": {}}],
        "relationships": [
            {"source": "Tesla", "target": "Ghost", "type": "KNOWS", "properties": {}}
        ],
    }

    with pytest.raises(GraphLoadError, match="Ghost"):
        graph_from_dict(payload)


def test_graph_json_resolves_case_variant_endpoints():
    payload = {
        "version": 1,
        "source": {},
        "nodes": [
            {"id": "Tesla", "type": "Organization", "properties": {}},
            {"id": "tesla", "type": "Company", "properties": {"founded": "2003"}},
            {"id": "Elon Musk", "type": "Person", "properties": {}},
        ],
        "relationships": [
            {"source": "Tesla", "target": "ELON MUSK", "type": "FOUNDED_BY", "properties": {}}
        ],
    }

    loaded = graph_from_dict(payload)

    assert len(loaded.graph.nodes) == 2
    assert len(loaded.graph.relationships) == 1
    assert loaded.graph.relationships[0].target.id == "Elon Musk"


def test_graph_json_merges_duplicate_imported_nodes():
    payload = {
        "version": 1,
        "source": {},
        "nodes": [
            {"id": "Tesla", "type": "Organization", "properties": {"founded": "2003"}},
            {"id": "tesla", "type": "Company", "properties": {"industry": "Automotive"}},
        ],
        "relationships": [],
    }

    loaded = graph_from_dict(payload)

    assert len(loaded.graph.nodes) == 1
    assert loaded.graph.nodes[0].type == "Organization"
    assert loaded.graph.nodes[0].properties == {
        "founded": "2003",
        "industry": "Automotive",
    }


def test_graph_json_rejects_malformed_payload():
    with pytest.raises(GraphLoadError):
        graph_from_json("not-json")

    with pytest.raises(GraphLoadError):
        graph_from_dict({"version": 1, "nodes": "wrong"})

def test_graph_json_rejects_non_integer_source_counts():
    payload = graph_to_dict(merge_graph_documents(make_graphs()))
    payload["source"] = {"labels": ["a.txt"], "chunks": "nope", "characters": 1}

    with pytest.raises(GraphLoadError, match="chunks"):
        graph_from_dict(payload)


def test_graph_json_normalizes_string_source_labels():
    payload = graph_to_dict(merge_graph_documents(make_graphs()))
    payload["source"] = {"labels": "a.txt", "chunks": 1, "characters": 5}

    loaded = graph_from_dict(payload)

    assert loaded.source_meta["labels"] == ["a.txt"]
    assert loaded.source_meta["chunks"] == 1


def test_graph_to_json_coerces_invalid_source_counts():
    merged = merge_graph_documents(make_graphs())

    text = graph_to_json(
        merged,
        {"labels": "a.txt", "chunks": "nope", "characters": None},
    )
    payload = json.loads(text)

    assert payload["source"]["labels"] == ["a.txt"]
    assert payload["source"]["chunks"] == 0
    assert payload["source"]["characters"] == 0
