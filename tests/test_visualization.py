from __future__ import annotations

from unittest.mock import MagicMock

from graphrag.graph import GraphDocument, Node, Relationship
from graphrag.visualization import build_graph_html, node_size


def make_graph() -> GraphDocument:
    tesla = Node(id="Tesla", type="Organization", properties={"industry": "Automotive"})
    elon = Node(id="Elon Musk", type="Person")
    return GraphDocument(
        nodes=[tesla, elon],
        relationships=[
            Relationship(source=tesla, target=elon, type="FOUNDED_BY")
        ],
    )


def test_build_graph_html_contains_nodes_and_edges():
    html = build_graph_html(make_graph(), theme="light")

    assert "Tesla" in html
    assert "Elon Musk" in html
    assert "founded_by" in html


def test_light_and_dark_themes_use_different_canvas_colors(monkeypatch):
    created = []

    def fake_network(**kwargs):
        network = MagicMock()
        network.generate_html.return_value = "<html></html>"
        created.append((kwargs, network))
        return network

    monkeypatch.setattr("graphrag.visualization.Network", fake_network)

    build_graph_html(make_graph(), theme="light")
    build_graph_html(make_graph(), theme="dark")

    assert created[0][0]["bgcolor"] != created[1][0]["bgcolor"]
    assert created[0][0]["font_color"] != created[1][0]["font_color"]


def test_node_size_grows_with_degree_and_is_capped():
    assert node_size(0) < node_size(5)
    assert node_size(100) == node_size(1000)
    assert node_size(5) <= 34


def test_build_graph_html_never_calls_save_graph(monkeypatch):
    network = MagicMock()
    network.generate_html.return_value = "<html></html>"
    monkeypatch.setattr("graphrag.visualization.Network", lambda **kwargs: network)

    html = build_graph_html(make_graph())

    assert html == "<html></html>"
    network.generate_html.assert_called_once()
    network.save_graph.assert_not_called()
