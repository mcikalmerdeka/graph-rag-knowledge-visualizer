"""Entity matching, subgraph retrieval, and context formatting."""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

import networkx as nx

from .config import (
    MAX_CONTEXT_EDGES,
    MAX_CONTEXT_NODES,
    RETRIEVAL_MAX_DEPTH,
    RETRIEVAL_SEEDS,
)
from .graph import (
    GraphDocument,
    GraphStats,
    Node,
    Relationship,
    build_networkx_graph,
    graph_stats,
    normalize_key,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a",
    "about",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "of",
    "on",
    "or",
    "please",
    "tell",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


@dataclass(frozen=True)
class GraphContext:
    """The evidence retrieved for one question."""

    nodes: list[Node]
    relationships: list[Relationship]
    paths: list[list[str]]
    seed_ids: list[str]
    coverage: float


def tokenize(text: str) -> list[str]:
    """Return lowercase content tokens used by the entity matcher."""
    return [
        token
        for token in _TOKEN_RE.findall(text.lower())
        if len(token) >= 2 and token not in _STOPWORDS
    ]


def coverage_label(coverage: float) -> tuple[str, str]:
    """Map a context coverage score to a UI label and badge color."""
    if coverage >= 0.60:
        return "Strong context", "green"
    if coverage >= 0.30:
        return "Partial context", "orange"
    if coverage > 0:
        return "Limited context", "gray"
    return "No graph match", "gray"


def _context_text(nodes: list[Node], relationships: list[Relationship]) -> str:
    lines: list[str] = []
    for node in nodes:
        properties = ", ".join(
            f"{key}: {value}" for key, value in sorted(node.properties.items())
        )
        suffix = f" ({properties})" if properties else ""
        lines.append(f"{node.id} {node.type} {suffix}")
    for relationship in relationships:
        lines.append(
            f"{relationship.source.id} {relationship.type} "
            f"{relationship.target.id} {relationship.properties}"
        )
    return " ".join(lines).casefold()


def _coverage(
    question_tokens: list[str],
    nodes: list[Node],
    relationships: list[Relationship],
    seed_ids: list[str],
) -> float:
    if not question_tokens:
        return 0.0
    context_text = _context_text(nodes, relationships)
    matched = sum(1 for token in question_tokens if token in context_text)
    token_coverage = matched / len(question_tokens)
    seed_strength = min(len(seed_ids) / 3, 1.0)
    return round(0.7 * token_coverage + 0.3 * seed_strength, 2)


class GraphIndex:
    """Searchable NetworkX index over one merged graph."""

    def __init__(self, graph: GraphDocument):
        self.graph_document = graph
        self.networkx = build_networkx_graph(graph)
        self.nodes_by_id = {node.id: node for node in graph.nodes}

    def find_seeds(self, question: str, top_k: int = RETRIEVAL_SEEDS) -> list[tuple[str, float]]:
        """Find the entities most likely relevant to the question."""
        question_tokens = tokenize(question)
        if not question_tokens:
            return []

        scores: dict[str, float] = {}
        for token in question_tokens:
            for node in self.graph_document.nodes:
                node_name = normalize_key(node.id)
                node_tokens = set(tokenize(node.id))
                score = 0

                if token in node_tokens:
                    score += 3
                elif token in node_name:
                    score += 2

                type_and_properties = " ".join(
                    [
                        node.type,
                        *(str(value) for value in node.properties.values()),
                    ]
                ).casefold()
                if token in type_and_properties:
                    score += 1

                if score:
                    scores[node.id] = scores.get(node.id, 0) + score

        if not scores:
            for node in self.graph_document.nodes:
                node_name = normalize_key(node.id)
                ratio = max(
                    SequenceMatcher(None, token, node_name).ratio()
                    for token in question_tokens
                )
                if ratio >= 0.72:
                    scores[node.id] = ratio

        divisor = max(len(question_tokens), 1)
        ranked = sorted(
            ((node_id, round(score / divisor, 3)) for node_id, score in scores.items()),
            key=lambda item: (-item[1], item[0]),
        )
        return ranked[:top_k]

    def _top_connected_ids(self) -> list[str]:
        """Return the most-connected entity IDs for graph-level questions."""
        stats = graph_stats(self.graph_document)
        connected = [name for name, degree in stats.top_connected if degree > 0]
        if not connected:
            connected = [node.id for node in self.graph_document.nodes]
        return connected[:RETRIEVAL_SEEDS]

    def _graph_intent_ids(self, question_tokens: list[str]) -> list[str]:
        """Resolve summary/most-connected questions to graph-wide seeds."""
        token_set = set(question_tokens)
        if {"summarize", "summary", "overview"} & token_set:
            return self._top_connected_ids()
        if "most" in token_set and {
            "connection",
            "connections",
            "connected",
            "relationships",
        } & token_set:
            return self._top_connected_ids()
        return []

    def extract_context(self, question: str) -> GraphContext:
        """Collect the seeds and their k-hop neighborhood for a question."""
        question_tokens = tokenize(question)
        seeds = self.find_seeds(question)
        graph_intent = False

        if not seeds:
            intent_ids = self._graph_intent_ids(question_tokens)
            if intent_ids:
                graph_intent = True
                seeds = [(node_id, 1.0) for node_id in intent_ids]

        if not seeds:
            return GraphContext(
                nodes=[],
                relationships=[],
                paths=[],
                seed_ids=[],
                coverage=0.0,
            )

        seed_ids = [node_id for node_id, _ in seeds]
        undirected = self.networkx.to_undirected(as_view=True)
        candidates: dict[str, tuple[int, int, str]] = {}

        for rank, seed_id in enumerate(seed_ids):
            try:
                distances = nx.single_source_shortest_path_length(
                    undirected,
                    seed_id,
                    cutoff=RETRIEVAL_MAX_DEPTH,
                )
            except nx.NetworkXError:
                continue
            for node_id, distance in distances.items():
                candidate = (distance, rank, node_id)
                existing = candidates.get(node_id)
                if existing is None or candidate < existing:
                    candidates[node_id] = candidate

        ordered_ids = [
            node_id
            for node_id, _ in sorted(
                candidates.items(), key=lambda item: item[1]
            )[:MAX_CONTEXT_NODES]
        ]
        selected = set(ordered_ids)
        nodes = [self.nodes_by_id[node_id] for node_id in ordered_ids]

        relationships: list[Relationship] = []
        seen_relationships: set[tuple[str, str, str]] = set()
        for relationship in sorted(
            self.graph_document.relationships,
            key=lambda item: (
                item.source.id.casefold(),
                item.type,
                item.target.id.casefold(),
            ),
        ):
            if relationship.source.id not in selected or relationship.target.id not in selected:
                continue
            relationship_key = (
                normalize_key(relationship.source.id),
                relationship.type.upper(),
                normalize_key(relationship.target.id),
            )
            if relationship_key in seen_relationships:
                continue
            seen_relationships.add(relationship_key)
            relationships.append(relationship)
            if len(relationships) >= MAX_CONTEXT_EDGES:
                break

        paths: list[list[str]] = []
        for left_index in range(min(3, len(seed_ids))):
            for right_index in range(left_index + 1, min(3, len(seed_ids))):
                try:
                    path = nx.shortest_path(
                        undirected,
                        seed_ids[left_index],
                        seed_ids[right_index],
                    )
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    continue
                if path not in paths:
                    paths.append(path)

        coverage = _coverage(question_tokens, nodes, relationships, seed_ids)
        if graph_intent:
            coverage = max(coverage, 0.60)

        return GraphContext(
            nodes=nodes,
            relationships=relationships,
            paths=paths,
            seed_ids=seed_ids,
            coverage=coverage,
        )

    def format_context(self, context: GraphContext) -> str:
        """Format retrieved evidence as a compact block for the answer model."""
        if not context.nodes:
            return "No graph context."

        lines = ["Entities:"]
        for node in context.nodes:
            properties = ", ".join(
                f"{key}: {value}" for key, value in sorted(node.properties.items())
            )
            suffix = f" — {properties}" if properties else ""
            lines.append(f"- {node.id} ({node.type}){suffix}")

        lines.append("")
        lines.append("Relationships:")
        if context.relationships:
            for relationship in context.relationships:
                lines.append(
                    f"- {relationship.source.id} --[{relationship.type}]--> "
                    f"{relationship.target.id}"
                )
        else:
            lines.append("- None")

        if context.paths:
            lines.append("")
            lines.append("Connection paths:")
            for path in context.paths:
                lines.append(f"- {' -> '.join(path)}")

        return "\n".join(lines)

    def stats(self) -> GraphStats:
        """Return the graph statistics used by the UI."""
        return graph_stats(self.graph_document)

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from .config import MAX_HISTORY_MESSAGES
from .errors import AnswerError
from .logging_config import get_logger
from .prompts import (
    ANSWER_INSTRUCTIONS,
    CONDENSE_INSTRUCTIONS,
    NO_CONTEXT_ANSWER,
    SYSTEM_PROMPT,
)

logger = get_logger("retrieval")


@dataclass(frozen=True)
class AnswerResult:
    """The grounded answer and the evidence the UI renders."""

    answer: str
    standalone_question: str
    context: GraphContext
    coverage: float


def _response_text(response) -> str:
    text = getattr(response, "text", None)
    if text:
        return str(text)

    content = getattr(response, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(part for part in parts if part)
    return str(content)


def _history_messages(history: list[dict]) -> list:
    messages: list = []
    for message in history[-MAX_HISTORY_MESSAGES:]:
        content = str(message.get("content", ""))
        if not content:
            continue
        if message.get("role") == "user":
            messages.append(HumanMessage(content=content))
        elif message.get("role") == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def condense_question(
    question: str,
    history: list[dict],
    model: BaseChatModel,
) -> str:
    """Rewrite a follow-up into a standalone retrieval query."""
    if not history:
        return question

    messages = [
        *_history_messages(history),
        HumanMessage(
            content=(
                f"{CONDENSE_INSTRUCTIONS}\n\n"
                f"Follow-up question: {question}\n\n"
                "Standalone question:"
            )
        ),
    ]
    try:
        response = model.invoke(messages)
        rewritten = _response_text(response).strip()
        return rewritten or question
    except Exception:
        logger.exception("Could not condense the follow-up question")
        return question


def answer_question(
    question: str,
    index: GraphIndex,
    model: BaseChatModel,
    *,
    chat_history: list[dict] | None = None,
    condense_model: BaseChatModel | None = None,
    on_status=None,
) -> AnswerResult:
    """Retrieve graph context and generate a grounded answer."""
    history = list(chat_history or [])
    if history and on_status:
        on_status("Resolving the follow-up…")

    standalone_question = condense_question(
        question,
        history,
        condense_model or model,
    )

    if on_status:
        on_status("Searching the graph…")
    context = index.extract_context(standalone_question)

    if not context.nodes:
        logger.info("No graph context found for %r", standalone_question[:80])
        return AnswerResult(
            answer=NO_CONTEXT_ANSWER,
            standalone_question=standalone_question,
            context=context,
            coverage=0.0,
        )

    if on_status:
        on_status("Writing the answer…")

    prompt = (
        f"{ANSWER_INSTRUCTIONS}\n\n"
        f"Graph context:\n{index.format_context(context)}\n\n"
        f"Question: {standalone_question}"
    )
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        *_history_messages(history),
        HumanMessage(content=prompt),
    ]

    try:
        response = model.invoke(messages)
    except Exception as exc:
        logger.exception("Answer generation failed")
        raise AnswerError(f"Could not generate an answer: {exc}") from exc

    answer = _response_text(response).strip()
    if not answer:
        answer = NO_CONTEXT_ANSWER

    logger.info(
        "Answered question with %s nodes, %s relationships, coverage %.2f",
        len(context.nodes),
        len(context.relationships),
        context.coverage,
    )
    return AnswerResult(
        answer=answer,
        standalone_question=standalone_question,
        context=context,
        coverage=context.coverage,
    )


def sources_from_context(context: GraphContext) -> dict[str, list[dict]]:
    """Convert retrieved context to JSON-serializable source summaries."""
    return {
        "entities": [
            {
                "id": node.id,
                "type": node.type,
                "properties": dict(node.properties),
            }
            for node in context.nodes
        ],
        "relationships": [
            {
                "source": relationship.source.id,
                "type": relationship.type,
                "target": relationship.target.id,
            }
            for relationship in context.relationships
        ],
    }
