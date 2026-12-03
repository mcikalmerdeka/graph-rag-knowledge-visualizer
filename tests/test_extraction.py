from __future__ import annotations

import pytest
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

from graphrag.config import MAX_CHUNKS
from graphrag.errors import ExtractionError
from graphrag.extraction import extract_graph


class FakeTransformer:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.documents = []
        self.fail = False
        self.result = []

    async def aconvert_to_graph_documents(self, documents):
        self.documents = list(documents)
        if self.fail:
            raise RuntimeError("transformer exploded")
        return self.result


def lc_node(node_id: str, node_type: str, **properties) -> LCNode:
    return LCNode(id=node_id, type=node_type, properties=properties)


def test_extract_graph_merges_per_chunk_nodes_and_relationships(monkeypatch):

    def factory(**kwargs):
        instance = FakeTransformer(**kwargs)
        tesla = lc_node("Tesla", "Organization", founded="2003")
        elon = lc_node("Elon Musk", "Person")
        instance.result = [
            LCGraphDocument(
                nodes=[tesla, elon],
                relationships=[
                    LCRelationship(source=tesla, target=elon, type="FOUNDED_BY")
                ],
                source=Document(page_content="first chunk"),
            ),
            LCGraphDocument(
                nodes=[lc_node("tesla", "Company"), elon],
                relationships=[
                    LCRelationship(source=elon, target=tesla, type="CEO_OF")
                ],
                source=Document(page_content="second chunk"),
            ),
        ]
        return instance

    monkeypatch.setattr("graphrag.extraction.LLMGraphTransformer", factory)

    result = extract_graph(
        [Document(page_content="first chunk"), Document(page_content="second chunk")],
        object(),
        labels=["source.txt"],
        characters=42,
    )

    assert result.chunks == 2
    assert result.labels == ["source.txt"]
    assert result.characters == 42
    assert result.elapsed_seconds >= 0
    assert len(result.graph.nodes) == 2
    assert len(result.graph.relationships) == 2
    assert result.graph.source is None


def test_extract_graph_passes_node_properties_true(monkeypatch):
    monkeypatch.setattr("graphrag.extraction.LLMGraphTransformer", FakeTransformer)

    transformer = FakeTransformer()
    tesla = lc_node("Tesla", "Organization")
    transformer.result = [
        LCGraphDocument(
            nodes=[tesla, lc_node("Elon Musk", "Person")],
            relationships=[
                LCRelationship(source=tesla, target=lc_node("Elon Musk", "Person"), type="FOUNDED_BY")
            ],
            source=Document(page_content="chunk"),
        )
    ]

    class Factory:
        def __call__(self, **kwargs):
            transformer.kwargs = kwargs
            return transformer

    monkeypatch.setattr("graphrag.extraction.LLMGraphTransformer", Factory())

    extract_graph([Document(page_content="chunk")], object())

    assert transformer.kwargs["node_properties"] is True


def test_extract_graph_rejects_more_than_max_chunks():
    chunks = [Document(page_content=f"chunk {index}") for index in range(MAX_CHUNKS + 1)]

    with pytest.raises(ExtractionError, match="maximum"):
        extract_graph(chunks, object())


def test_extract_graph_raises_on_empty_result(monkeypatch):
    monkeypatch.setattr("graphrag.extraction.LLMGraphTransformer", FakeTransformer)

    with pytest.raises(ExtractionError, match="no graph"):
        extract_graph([Document(page_content="chunk")], object())


def test_extract_graph_wraps_transformer_failure(monkeypatch):
    class FailingTransformer(FakeTransformer):
        async def aconvert_to_graph_documents(self, documents):
            raise RuntimeError("transformer exploded")

    monkeypatch.setattr("graphrag.extraction.LLMGraphTransformer", FailingTransformer)

    with pytest.raises(ExtractionError, match="transformer exploded") as exc_info:
        extract_graph([Document(page_content="chunk")], object())

    assert isinstance(exc_info.value.__cause__, RuntimeError)
