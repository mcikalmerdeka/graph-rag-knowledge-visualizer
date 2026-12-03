from __future__ import annotations

from graphrag.graph import GraphDocument, Node, Relationship
from graphrag.retrieval import GraphIndex, coverage_label


def make_graph() -> GraphDocument:
    tesla = Node(id="Tesla", type="Organization", properties={"industry": "Automotive"})
    elon = Node(id="Elon Musk", type="Person", properties={"role": "CEO"})
    spacex = Node(id="SpaceX", type="Organization", properties={"industry": "Aerospace"})
    austin = Node(id="Austin", type="Place")
    return GraphDocument(
        nodes=[tesla, elon, spacex, austin],
        relationships=[
            Relationship(source=tesla, target=elon, type="FOUNDED_BY"),
            Relationship(source=elon, target=tesla, type="CEO_OF"),
            Relationship(source=elon, target=spacex, type="FOUNDED"),
            Relationship(source=spacex, target=austin, type="HEADQUARTERED_IN"),
        ],
    )


def test_find_seeds_matches_entity_names():
    index = GraphIndex(make_graph())

    seeds = index.find_seeds("Who founded Tesla?")
    seed_ids = [seed_id for seed_id, _ in seeds]

    assert "Tesla" in seed_ids


def test_find_seeds_falls_back_to_fuzzy_matching():
    index = GraphIndex(make_graph())

    seeds = index.find_seeds("Tell me about Teslaa")

    assert seeds[0][0] == "Tesla"
    assert seeds[0][1] >= 0.72


def test_no_seed_returns_empty_context_with_zero_coverage():
    index = GraphIndex(make_graph())

    context = index.extract_context("quantum zebra")

    assert context.nodes == []
    assert context.relationships == []
    assert context.paths == []
    assert context.coverage == 0


def test_extract_context_includes_neighbors_and_relationships():
    index = GraphIndex(make_graph())

    context = index.extract_context("Who founded Tesla?")

    node_ids = {node.id for node in context.nodes}
    assert {"Tesla", "Elon Musk"}.issubset(node_ids)
    relationship_keys = {
        (relationship.source.id, relationship.type, relationship.target.id)
        for relationship in context.relationships
    }
    assert ("Tesla", "FOUNDED_BY", "Elon Musk") in relationship_keys


def test_extract_context_respects_node_and_edge_caps():
    center = Node(id="Hub", type="Entity")
    leaves = [
        Node(id=f"Leaf {index}", type="Leaf") for index in range(50)
    ]
    relationships = [
        Relationship(source=center, target=leaf, type="CONNECTED_TO")
        for leaf in leaves
    ]
    index = GraphIndex(GraphDocument(nodes=[center, *leaves], relationships=relationships))

    context = index.extract_context("Hub")

    assert len(context.nodes) <= 30
    assert len(context.relationships) <= 60


def test_format_context_lists_entities_relationships_and_properties():
    index = GraphIndex(make_graph())
    context = index.extract_context("Who founded Tesla?")

    text = index.format_context(context)

    assert "Entities:" in text
    assert "Relationships:" in text
    assert "Tesla" in text
    assert "FOUNDED_BY" in text
    assert "industry: Automotive" in text


def test_coverage_label_thresholds():
    assert coverage_label(0.8) == ("Strong context", "green")
    assert coverage_label(0.4) == ("Partial context", "orange")
    assert coverage_label(0.1) == ("Limited context", "gray")
    assert coverage_label(0) == ("No graph match", "gray")

import json

import pytest

from graphrag.errors import AnswerError
from graphrag.retrieval import (
    AnswerResult,
    answer_question,
    condense_question,
    sources_from_context,
)
from tests.conftest import FakeChatModel


def test_no_context_returns_deterministic_answer_without_model_call():
    model = FakeChatModel()
    index = GraphIndex(GraphDocument(nodes=[], relationships=[]))

    result = answer_question("quantum zebra", index, model)

    assert "couldn't find" in result.answer.lower() or "could not find" in result.answer.lower()
    assert result.context.nodes == []
    assert model.calls == []


def test_answer_question_includes_context_and_returns_sources():
    model = FakeChatModel("Tesla was founded by Elon Musk.")
    index = GraphIndex(make_graph())

    result = answer_question("Who founded Tesla?", index, model)

    assert isinstance(result, AnswerResult)
    assert result.answer == "Tesla was founded by Elon Musk."
    assert result.standalone_question == "Who founded Tesla?"
    assert result.coverage > 0
    assert result.context.nodes
    assert len(model.calls) == 1
    prompt = model.calls[0][-1].content
    assert "FOUNDED_BY" in prompt
    assert "Tesla" in prompt


def test_condense_question_uses_history_model_and_returns_rewrite():
    model = FakeChatModel("Who founded Tesla?")
    history = [
        {"role": "user", "content": "Tell me about Tesla."},
        {"role": "assistant", "content": "Tesla is an automotive company."},
    ]

    rewritten = condense_question("Who founded it?", history, model)

    assert rewritten == "Who founded Tesla?"
    assert len(model.calls) == 1
    assert "Follow-up question" in model.calls[0][-1].content


def test_condense_question_without_history_does_not_call_model():
    model = FakeChatModel()

    assert condense_question("Who founded Tesla?", [], model) == "Who founded Tesla?"
    assert model.calls == []


def test_condense_failure_falls_back_to_original_question():
    model = FakeChatModel(fail=True)
    history = [{"role": "user", "content": "Tell me about Tesla."}]

    assert condense_question("Who founded it?", history, model) == "Who founded it?"


def test_answer_question_reports_status_phases():
    model = FakeChatModel("Answer")
    index = GraphIndex(make_graph())
    statuses: list[str] = []

    answer_question(
        "Who founded Tesla?",
        index,
        model,
        chat_history=[{"role": "user", "content": "Tell me about Tesla."}],
        condense_model=FakeChatModel("Who founded Tesla?"),
        on_status=statuses.append,
    )

    assert statuses == [
        "Resolving the follow-up…",
        "Searching the graph…",
        "Writing the answer…",
    ]


def test_sources_from_context_is_json_serializable():
    index = GraphIndex(make_graph())
    context = index.extract_context("Who founded Tesla?")

    sources = sources_from_context(context)
    encoded = json.dumps(sources)

    assert "entities" in sources
    assert "relationships" in sources
    assert "Tesla" in encoded


def test_answer_failure_wraps_answer_error():
    model = FakeChatModel(fail=True)
    index = GraphIndex(make_graph())

    with pytest.raises(AnswerError):
        answer_question("Who founded Tesla?", index, model)


def test_summary_question_returns_graph_context():
    index = GraphIndex(make_graph())

    context = index.extract_context("Summarize the graph.")

    assert context.nodes
    assert context.coverage >= 0.6


def test_most_connected_question_returns_graph_context():
    index = GraphIndex(make_graph())

    context = index.extract_context("Which entities have the most connections?")

    assert context.nodes
    assert context.coverage >= 0.6


def test_every_suggested_question_produces_context():
    from graphrag.ui import suggested_questions

    graph = make_graph()
    index = GraphIndex(graph)

    for question in suggested_questions(graph):
        assert index.extract_context(question).nodes, question


def test_extract_context_keeps_parallel_relationships_between_same_nodes():
    tesla = Node(id="Tesla", type="Organization")
    elon = Node(id="Elon Musk", type="Person")
    graph = GraphDocument(
        nodes=[tesla, elon],
        relationships=[
            Relationship(source=tesla, target=elon, type="FOUNDED_BY"),
            Relationship(source=tesla, target=elon, type="EMPLOYS"),
        ],
    )

    context = GraphIndex(graph).extract_context("Tesla")

    relationship_types = {relationship.type for relationship in context.relationships}
    assert {"FOUNDED_BY", "EMPLOYS"}.issubset(relationship_types)
