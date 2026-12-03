"""Chunk-aware graph extraction with GPT-6 Luna."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_experimental.graph_transformers import LLMGraphTransformer

from .config import MAX_CHUNKS
from .errors import ExtractionError
from .graph import GraphDocument, Node, Relationship, merge_graph_documents
from .logging_config import get_logger

logger = get_logger("extraction")


@dataclass(frozen=True)
class ExtractionResult:
    """The merged graph plus the source metadata the UI needs."""

    graph: GraphDocument
    chunks: int
    labels: list[str]
    characters: int
    elapsed_seconds: float


async def _extract_raw(
    chunks: list[Document],
    model: BaseChatModel,
) -> list:
    transformer = LLMGraphTransformer(llm=model, node_properties=True)
    return await transformer.aconvert_to_graph_documents(chunks)


def _to_domain_node(raw_node) -> Node:
    return Node(
        id=str(raw_node.id),
        type=str(raw_node.type),
        properties=dict(raw_node.properties or {}),
    )


def _to_domain_document(raw_document) -> GraphDocument:
    nodes = [_to_domain_node(raw_node) for raw_node in raw_document.nodes]
    relationships = [
        Relationship(
            source=_to_domain_node(raw_relationship.source),
            target=_to_domain_node(raw_relationship.target),
            type=str(raw_relationship.type),
            properties=dict(raw_relationship.properties or {}),
        )
        for raw_relationship in raw_document.relationships
    ]
    source = raw_document.source.page_content if raw_document.source else None
    return GraphDocument(nodes=nodes, relationships=relationships, source=source)


def extract_graph(
    chunks: Sequence[Document],
    model: BaseChatModel,
    *,
    labels: Sequence[str] | None = None,
    characters: int | None = None,
) -> ExtractionResult:
    """Extract one merged graph from all chunks."""
    chunk_list = list(chunks)
    if not chunk_list:
        raise ExtractionError("No chunks were provided for extraction.")
    if len(chunk_list) > MAX_CHUNKS:
        raise ExtractionError(
            f"Input produced {len(chunk_list)} chunks, above the {MAX_CHUNKS}-chunk "
            "maximum. Increase the chunk size or shorten the input."
        )

    started = time.perf_counter()
    try:
        raw_documents = asyncio.run(_extract_raw(chunk_list, model))
    except Exception as exc:
        logger.exception("Graph extraction failed")
        raise ExtractionError(f"Graph extraction failed: {exc}") from exc

    merged = merge_graph_documents(
        [_to_domain_document(document) for document in raw_documents]
    )
    if not merged.nodes or not merged.relationships:
        raise ExtractionError(
            "The model returned no graph. Try clearer source text with named "
            "entities and explicit relationships."
        )

    elapsed = time.perf_counter() - started
    logger.info(
        "Extracted graph from %s chunk(s): %s nodes, %s relationships in %.2fs",
        len(chunk_list),
        len(merged.nodes),
        len(merged.relationships),
        elapsed,
    )
    return ExtractionResult(
        graph=merged,
        chunks=len(chunk_list),
        labels=list(labels or []),
        characters=int(characters or 0),
        elapsed_seconds=elapsed,
    )
