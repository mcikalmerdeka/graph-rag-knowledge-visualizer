from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def test_app_boots_into_onboarding(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.run()

    assert not app.exception
    assert app.title[0].value == "Graph RAG Knowledge Visualizer"
    assert app.text_area
    assert any("Generate knowledge graph" in button.label for button in app.button)

from graphrag.graph import GraphDocument, Node, Relationship


def make_graph_document() -> GraphDocument:
    tesla = Node(id="Tesla", type="Organization")
    elon = Node(id="Elon Musk", type="Person")
    return GraphDocument(
        nodes=[tesla, elon],
        relationships=[Relationship(source=tesla, target=elon, type="FOUNDED_BY")],
    )


def seed_graph(app, *, view: str = "Knowledge graph") -> None:
    app.session_state["graph"] = make_graph_document()
    app.session_state["graph_html"] = None
    app.session_state["graph_source"] = "Tesla was founded by Elon Musk."
    app.session_state["graph_meta"] = {
        "labels": ["seed.txt"],
        "chunks": 1,
        "characters": 31,
        "created_at": "2026-12-03T10:15:00",
    }
    app.session_state["messages"] = []
    app.session_state["view"] = view


def test_seeded_graph_renders_metrics_and_view_switch(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    seed_graph(app)
    app.run()

    assert not app.exception
    assert len(app.metric) == 4
    assert any(subheader.value == "Knowledge graph" for subheader in app.subheader)


def test_switching_to_chat_shows_chat_input(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    seed_graph(app, view="Ask the graph")
    app.run()

    assert not app.exception
    assert app.chat_input


def test_chat_history_renders_answer_and_sources(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    seed_graph(app, view="Ask the graph")
    app.session_state["messages"] = [
        {"role": "user", "content": "Who founded Tesla?"},
        {
            "role": "assistant",
            "content": "Tesla was founded by Elon Musk.",
            "coverage": 0.8,
            "standalone_question": "Who founded Tesla?",
            "sources": {
                "entities": [
                    {"id": "Tesla", "type": "Organization", "properties": {}},
                    {"id": "Elon Musk", "type": "Person", "properties": {}},
                ],
                "relationships": [
                    {"source": "Tesla", "type": "FOUNDED_BY", "target": "Elon Musk"}
                ],
            },
        },
    ]
    app.run()

    assert not app.exception
    assert any(
        "Tesla was founded by Elon Musk." in markdown.value
        for markdown in app.markdown
    )

def test_store_graph_does_not_modify_an_instantiated_view_widget():
    script = """
import streamlit as st
from graphrag.graph import GraphDocument
from graphrag.ui import store_graph

st.segmented_control("View", ["Knowledge graph", "Ask the graph"], key="view")
store_graph(GraphDocument(nodes=[], relationships=[]), "<html></html>", None, {})
"""
    app = AppTest.from_string(script, default_timeout=30)
    app.run()

    assert not app.exception



def test_chat_answer_renders_outside_status():
    script = """
import streamlit as st
import graphrag.views.chat as chat
from graphrag.graph import GraphDocument, Node
from graphrag.retrieval import AnswerResult, GraphContext

def fake_answer_question(question, index, model, **kwargs):
    return AnswerResult(
        answer="VISIBLE_ANSWER",
        standalone_question=question,
        context=GraphContext(
            nodes=[Node(id="Tesla", type="Organization")],
            relationships=[],
            paths=[],
            seed_ids=["Tesla"],
            coverage=0.8,
        ),
        coverage=0.8,
    )

chat.answer_question = fake_answer_question
st.session_state.setdefault("messages", [])
graph = GraphDocument(nodes=[Node(id="Tesla", type="Organization")], relationships=[])
chat._process_prompt("Who founded Tesla?", graph, "Low", lambda effort: object())
"""
    app = AppTest.from_string(script, default_timeout=30)
    app.run()

    assert not app.exception
    assert any(markdown.value == "VISIBLE_ANSWER" for markdown in app.markdown)
    answer_status = next(status for status in app.status if status.label == "Answer ready")
    assert all(
        getattr(child, "value", None) != "VISIBLE_ANSWER"
        for child in answer_status.children.values()
    )

def test_suggested_questions_remain_available_after_messages(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    seed_graph(app, view="Ask the graph")
    app.session_state["messages"] = [
        {"role": "user", "content": "Who founded Tesla?"},
        {
            "role": "assistant",
            "content": "Tesla was founded by Elon Musk.",
            "coverage": 0.8,
            "sources": {},
        },
    ]
    app.run()

    assert not app.exception
    assert any(status.label == "Suggested questions" for status in app.status)

def test_selecting_suggestion_processes_and_keeps_suggestions_available(monkeypatch):
    from graphrag.retrieval import AnswerResult, GraphContext
    from graphrag.views import chat

    def fake_answer_question(question, index, model, **kwargs):
        return AnswerResult(
            answer="FAKE SUGGESTION ANSWER",
            standalone_question=question,
            context=GraphContext(
                nodes=[Node(id="Tesla", type="Organization")],
                relationships=[],
                paths=[],
                seed_ids=["Tesla"],
                coverage=0.8,
            ),
            coverage=0.8,
        )

    monkeypatch.setattr(chat, "answer_question", fake_answer_question)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    seed_graph(app, view="Ask the graph")
    app.session_state["suggested_questions_empty_0"] = "Summarize the graph."
    app.run()

    assert not app.exception
    assert len(app.session_state["messages"]) == 2
    assert any(status.label == "Suggested questions" for status in app.status)
    assert app.chat_input
