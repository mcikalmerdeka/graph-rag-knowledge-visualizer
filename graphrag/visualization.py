"""In-memory, theme-aware PyVis rendering."""

from __future__ import annotations

import json
from collections import Counter

from pyvis.network import Network

from .graph import GraphDocument

_LIGHT = {
    "bgcolor": "#F8FAFC",
    "font_color": "#0F172A",
    "edge_color": "#64748B",
    "palette": [
        "#1D4ED8",
        "#0F766E",
        "#B45309",
        "#BE123C",
        "#4D7C0F",
        "#6D28D9",
        "#0891B2",
    ],
}
_DARK = {
    "bgcolor": "#0B1220",
    "font_color": "#E2E8F0",
    "edge_color": "#94A3B8",
    "palette": [
        "#60A5FA",
        "#5EEAD4",
        "#FBBF24",
        "#FB7185",
        "#A3E635",
        "#A78BFA",
        "#22D3EE",
    ],
}

NODE_PALETTES = {"light": _LIGHT, "dark": _DARK}


def node_size(degree: int) -> int:
    """Scale node size with degree, capped for readability."""
    return min(12 + max(degree, 0) * 2, 34)


def _theme(theme: str) -> dict:
    return NODE_PALETTES.get(theme, _LIGHT)


def _node_title(node) -> str:
    title = f"Type: {node.type}"
    if node.properties:
        properties = "\n".join(
            f"{key}: {value}" for key, value in sorted(node.properties.items())
        )
        title += f"\n\nProperties:\n{properties}"
    return title


def build_graph_html(
    graph: GraphDocument,
    theme: str = "light",
    height: int = 640,
) -> str:
    """Build a complete interactive graph HTML document in memory."""
    palette_config = _theme(theme)
    palette = palette_config["palette"]
    node_types = sorted({node.type for node in graph.nodes})
    type_colors = {
        node_type: palette[index % len(palette)]
        for index, node_type in enumerate(node_types)
    }

    degrees = Counter()
    for relationship in graph.relationships:
        degrees[relationship.source.id] += 1
        degrees[relationship.target.id] += 1

    network = Network(
        height=f"{height}px",
        width="100%",
        directed=True,
        notebook=False,
        bgcolor=palette_config["bgcolor"],
        font_color=palette_config["font_color"],
        cdn_resources="remote",
    )
    network.set_options(
        json.dumps(
            {
                "physics": {
                    "forceAtlas2Based": {
                        "gravitationalConstant": -90,
                        "centralGravity": 0.015,
                        "springLength": 180,
                        "springConstant": 0.08,
                    },
                    "minVelocity": 0.75,
                    "solver": "forceAtlas2Based",
                    "stabilization": {"iterations": 150},
                },
                "edges": {
                    "smooth": True,
                    "arrows": {"to": {"enabled": True, "scaleFactor": 0.7}},
                    "color": {"color": palette_config["edge_color"], "opacity": 0.65},
                },
                "nodes": {
                    "font": {"size": 14},
                    "borderWidth": 1,
                },
                "interaction": {"hover": True, "navigationButtons": False},
            }
        )
    )

    for node in graph.nodes:
        network.add_node(
            node.id,
            label=node.id,
            title=_node_title(node),
            group=node.type,
            color=type_colors.get(node.type, palette[0]),
            size=node_size(degrees.get(node.id, 0)),
        )

    for relationship in graph.relationships:
        network.add_edge(
            relationship.source.id,
            relationship.target.id,
            label=relationship.type.lower(),
            title=f"Type: {relationship.type}",
        )

    return network.generate_html()
