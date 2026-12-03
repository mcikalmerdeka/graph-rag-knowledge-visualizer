"""About and model-card content."""

from __future__ import annotations

import streamlit as st


def render_about() -> None:
    """Render the model card, pipeline, privacy notes, and limitations."""
    st.markdown("**Model card**")
    st.markdown(
        "- **GPT-6 Luna** · `gpt-6-luna` (OpenAI)\n"
        "- **Reasoning effort** · None / Low / Medium / High; default Low\n"
        "- **Extraction** · `LLMGraphTransformer` with node properties\n"
        "- **Retrieval** · entity matching + 2-hop graph traversal\n"
        "- **Visualization** · PyVis, rendered in memory"
    )

    st.markdown("**Pipeline**")
    st.markdown(
        "1. Load and chunk the source.\n"
        "2. Extract entities and relationships from every chunk.\n"
        "3. Merge and deduplicate into one graph.\n"
        "4. Match question entities and expand their neighborhood.\n"
        "5. Answer from the retrieved graph context only."
    )

    st.markdown("**Privacy**")
    st.markdown(
        "- Source text and questions are sent to OpenAI.\n"
        "- Neo4j receives data only when you press **Save to Neo4j**.\n"
        "- No embeddings or vector store; the graph stays in your session.\n"
        "- Graph JSON downloads are under your control."
    )

    st.markdown("**Limitations**")
    st.markdown(
        "- Extraction is probabilistic; the graph can miss or mislabel facts.\n"
        "- No schema enforcement; relation labels come from the model.\n"
        "- Keyword-plus-traversal retrieval works best when you name entities.\n"
        "- Cloud sessions are ephemeral; download JSON or use Neo4j Aura.\n"
        "- The PyVis HTML loads vis-network from a CDN."
    )

    st.markdown("**Author**")
    st.markdown(
        "Developed by **Muhammad Cikal Merdeka**\n\n"
        "[Email](mailto:mcikalmerdeka@gmail.com) · "
        "[GitHub](https://github.com/mcikalmerdeka) · "
        "[LinkedIn](https://www.linkedin.com/in/mcikalmerdeka)"
    )
    st.caption("Switch light/dark mode from the app menu (⋮ → Settings → Theme).")
