from __future__ import annotations

import pytest

from graphrag.errors import Neo4jError
from graphrag.graph import GraphDocument, Node, Relationship
from graphrag.neo4j_store import (
    Neo4jConfig,
    _to_lc_graph_document,
    get_neo4j_config,
    is_neo4j_configured,
    save_graph_to_neo4j,
)


def make_graph() -> GraphDocument:
    tesla = Node(id="Tesla", type="Organization", properties={"industry": "Automotive"})
    elon = Node(id="Elon Musk", type="Person")
    return GraphDocument(
        nodes=[tesla, elon],
        relationships=[Relationship(source=tesla, target=elon, type="FOUNDED_BY")],
    )


def test_is_configured_requires_uri_username_and_password(monkeypatch):
    secrets = {
        "NEO4J_URI": "neo4j+s://example.databases.neo4j.io",
        "NEO4J_USERNAME": "neo4j",
        "NEO4J_PASSWORD": "secret",
    }
    monkeypatch.setattr("graphrag.neo4j_store.get_secret", secrets.get)

    assert is_neo4j_configured() is True

    secrets.pop("NEO4J_PASSWORD")
    assert is_neo4j_configured() is False


def test_is_configured_does_not_construct_a_connection(monkeypatch):
    monkeypatch.setattr(
        "graphrag.neo4j_store.get_secret",
        {"NEO4J_URI": "uri", "NEO4J_USERNAME": "user", "NEO4J_PASSWORD": "pass"}.get,
    )
    monkeypatch.setattr(
        "graphrag.neo4j_store.Neo4jGraph",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("connected")),
    )

    assert is_neo4j_configured() is True


def test_conversion_includes_source_document_and_all_relationships():
    lc_document = _to_lc_graph_document(make_graph(), source_text="Source text")

    assert len(lc_document.nodes) == 2
    assert len(lc_document.relationships) == 1
    assert lc_document.relationships[0].type == "FOUNDED_BY"
    assert lc_document.source is not None
    assert lc_document.source.page_content == "Source text"


def test_save_calls_add_graph_documents_with_source(monkeypatch):
    calls = {}

    class FakeNeo4jGraph:
        def __init__(self, **kwargs):
            calls["init"] = kwargs
            self._driver = None

        def add_graph_documents(self, documents, include_source):
            calls["documents"] = documents
            calls["include_source"] = include_source

    monkeypatch.setattr("graphrag.neo4j_store.Neo4jGraph", FakeNeo4jGraph)
    config = Neo4jConfig("uri", "user", "pass", "neo4j")

    save_graph_to_neo4j(make_graph(), source_text="Source text", config=config)

    assert calls["init"]["url"] == "uri"
    assert calls["include_source"] is True
    assert calls["documents"][0].source.page_content == "Source text"


def test_save_without_source_uses_include_source_false(monkeypatch):
    calls = {}

    class FakeNeo4jGraph:
        def __init__(self, **kwargs):
            self._driver = None

        def add_graph_documents(self, documents, include_source):
            calls["include_source"] = include_source

    monkeypatch.setattr("graphrag.neo4j_store.Neo4jGraph", FakeNeo4jGraph)
    config = Neo4jConfig("uri", "user", "pass", "neo4j")

    save_graph_to_neo4j(make_graph(), source_text=None, config=config)

    assert calls["include_source"] is False


def test_save_failure_wraps_neo4j_error_without_leaking_password(monkeypatch):
    class FailingNeo4jGraph:
        def __init__(self, **kwargs):
            self._driver = None

        def add_graph_documents(self, documents, include_source):
            raise RuntimeError("password=secret")

    monkeypatch.setattr("graphrag.neo4j_store.Neo4jGraph", FailingNeo4jGraph)
    config = Neo4jConfig("uri", "user", "pass", "neo4j")

    with pytest.raises(Neo4jError) as exc_info:
        save_graph_to_neo4j(make_graph(), source_text="Source", config=config)

    assert "secret" not in str(exc_info.value)
    assert "Neo4j" in str(exc_info.value)


def test_save_without_configuration_raises(monkeypatch):
    monkeypatch.setattr("graphrag.neo4j_store.get_neo4j_config", lambda: None)

    with pytest.raises(Neo4jError, match="not configured"):
        save_graph_to_neo4j(make_graph())


def test_get_neo4j_config_reads_database_default(monkeypatch):
    monkeypatch.setattr(
        "graphrag.neo4j_store.get_secret",
        {
            "NEO4J_URI": "uri",
            "NEO4J_USERNAME": "user",
            "NEO4J_PASSWORD": "pass",
        }.get,
    )

    config = get_neo4j_config()

    assert config == Neo4jConfig("uri", "user", "pass", "neo4j")
