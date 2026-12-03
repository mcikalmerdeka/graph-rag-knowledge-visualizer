from __future__ import annotations

from graphrag.graph import GraphDocument, Node, Relationship
from graphrag.ui import format_bytes, format_count, suggested_questions


def make_graph() -> GraphDocument:
    tesla = Node(id="Tesla", type="Organization")
    elon = Node(id="Elon Musk", type="Person")
    spacex = Node(id="SpaceX", type="Organization")
    return GraphDocument(
        nodes=[tesla, elon, spacex],
        relationships=[
            Relationship(source=tesla, target=elon, type="FOUNDED_BY"),
            Relationship(source=elon, target=tesla, type="CEO_OF"),
            Relationship(source=elon, target=spacex, type="FOUNDED"),
        ],
    )


def test_format_count_uses_thousands_separator():
    assert format_count(12345) == "12,345"


def test_format_bytes_handles_none_and_units():
    assert format_bytes(None) == "—"
    assert format_bytes(0) == "0 B"
    assert format_bytes(1536) == "1.5 KB"
    assert format_bytes(2 * 1024 * 1024) == "2.0 MB"


def test_suggested_questions_include_top_entity_and_type():
    suggestions = suggested_questions(make_graph())

    assert any("Elon Musk" in suggestion for suggestion in suggestions)
    assert any("Organization" in suggestion for suggestion in suggestions)


def test_suggested_questions_are_deduplicated():
    suggestions = suggested_questions(make_graph())

    assert len(suggestions) == len(set(suggestions))
    assert 1 <= len(suggestions) <= 4

from graphrag.views.graph_view import ensure_graph_html


def test_ensure_graph_html_reuses_html_when_theme_matches(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "graphrag.views.graph_view.build_graph_html",
        lambda graph, theme: calls.append(theme) or "<html>new</html>",
    )

    html, meta = ensure_graph_html(
        make_graph(),
        "<html>old</html>",
        {"theme": "light"},
        "light",
    )

    assert html == "<html>old</html>"
    assert meta["theme"] == "light"
    assert calls == []


def test_ensure_graph_html_rebuilds_when_theme_changes(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "graphrag.views.graph_view.build_graph_html",
        lambda graph, theme: calls.append(theme) or "<html>new</html>",
    )

    html, meta = ensure_graph_html(
        make_graph(),
        "<html>old</html>",
        {"theme": "light"},
        "dark",
    )

    assert html == "<html>new</html>"
    assert meta["theme"] == "dark"
    assert calls == ["dark"]


def test_ensure_graph_html_rebuilds_when_theme_is_missing(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "graphrag.views.graph_view.build_graph_html",
        lambda graph, theme: calls.append(theme) or "<html>new</html>",
    )

    html, meta = ensure_graph_html(make_graph(), "<html>old</html>", {}, "light")

    assert html == "<html>new</html>"
    assert meta["theme"] == "light"
    assert calls == ["light"]
