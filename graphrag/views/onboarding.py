"""First-run onboarding: input, generation, and saved-graph import."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

import streamlit as st
from langchain_core.language_models import BaseChatModel

from ..config import CHUNK_WARNING_THRESHOLD, DATA_DIR
from ..errors import GraphRAGError
from ..extraction import extract_graph
from ..graph import graph_from_json
from ..inputs import (
    available_examples,
    chunk_documents,
    load_example,
    load_pasted_text,
    load_uploaded_files,
)
from ..logging_config import get_logger
from ..ui import current_theme, store_graph
from ..visualization import build_graph_html

logger = get_logger("onboarding")

_FORMAT_CARDS = [
    (":material/notes:", "Text & Markdown", "Paste or upload `.txt` / `.md`"),
    (":material/picture_as_pdf:", "PDF", "Page text with page markers"),
    (":material/description:", "Word `.docx`", "Paragraphs and tables"),
]


def _source_meta(
    labels: list[str],
    chunks: int,
    characters: int,
    theme: str,
) -> dict:
    return {
        "labels": labels,
        "chunks": chunks,
        "characters": characters,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "theme": theme,
    }


def _render_format_cards() -> None:
    columns = st.columns(3, gap="medium")
    for column, (icon, title, description) in zip(columns, _FORMAT_CARDS):
        with column.container(border=True):
            st.markdown(f"{icon} **{title}**")
            st.caption(description)


def _render_saved_graph_import() -> None:
    with st.expander("Load a saved graph", icon=":material/upload_file:"):
        uploaded = st.file_uploader(
            "Graph JSON",
            type=["json"],
            key="onboarding_graph_json",
            help="Restore a graph downloaded from the graph view.",
        )
        if uploaded is None:
            return

        try:
            loaded = graph_from_json(uploaded.getvalue().decode("utf-8"))
            theme = current_theme()
            html = build_graph_html(loaded.graph, theme=theme)
        except GraphRAGError as exc:
            st.error(str(exc))
            return
        except Exception:
            logger.exception("Could not import graph JSON")
            st.error("Could not import that graph file.")
            return

        source_meta = dict(loaded.source_meta)
        source_meta["theme"] = theme
        store_graph(loaded.graph, html, None, source_meta)
        st.toast("Knowledge graph restored")
        st.rerun()


def render_onboarding(
    effort: str,
    chunk_size: int,
    chunk_overlap: int,
    model_factory: Callable[[str], BaseChatModel],
) -> None:
    """Render the first-run input experience."""
    with st.container(border=True):
        st.subheader("Build your first knowledge graph")
        st.caption(
            "Paste text, upload a document, or start from an example. "
            "GPT-6 Luna extracts entities and relationships."
        )

        input_mode = st.segmented_control(
            "Input",
            ["Paste text", "Upload files", "Example"],
            default="Paste text",
            key="onboarding_input_mode",
        )
        if input_mode is None:
            input_mode = "Paste text"

        files = None
        example = None
        if input_mode == "Paste text":
            st.text_area(
                "Source text",
                height=220,
                placeholder="Enter the text you want to turn into a knowledge graph…",
                key="onboarding_paste_text",
            )
        elif input_mode == "Upload files":
            files = st.file_uploader(
                "Documents",
                type=["txt", "md", "pdf", "docx"],
                accept_multiple_files=True,
                key="onboarding_files",
                help="TXT, Markdown, PDF, and Word .docx.",
            )
            if files:
                st.caption(
                    "Selected: " + ", ".join(file.name for file in files)
                )
        else:
            examples = available_examples()
            if not examples:
                st.warning("No example files were found in `data/`.")
            else:
                example = st.selectbox("Example", examples, key="onboarding_example")
                preview_path = DATA_DIR / example
                if preview_path.exists():
                    preview = preview_path.read_text(encoding="utf-8")
                    with st.expander("Preview", icon=":material/visibility:"):
                        st.text(preview[:1200] + ("\n\n…" if len(preview) > 1200 else ""))

        has_input = False
        if input_mode == "Paste text":
            has_input = bool(st.session_state.get("onboarding_paste_text", "").strip())
        elif input_mode == "Upload files":
            has_input = bool(files)
        else:
            has_input = bool(example)

        generate = st.button(
            "Generate knowledge graph",
            type="primary",
            icon=":material/hub:",
            width="stretch",
            disabled=not has_input,
        )
        st.caption(
            "Long inputs are split into chunks; each chunk is one model call."
        )

        if generate:
            with st.status("Building knowledge graph…", expanded=True) as status:
                try:
                    status.update(label="Loading and chunking source…", state="running")
                    if input_mode == "Paste text":
                        loaded = load_pasted_text(
                            st.session_state.get("onboarding_paste_text", "")
                        )
                    elif input_mode == "Upload files":
                        loaded = load_uploaded_files(files or [])
                    else:
                        loaded = load_example(example)

                    if loaded.errors:
                        st.warning(
                            "Some files failed:\n" + "\n".join(loaded.errors)
                        )

                    chunks = chunk_documents(
                        loaded.documents,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                    if len(chunks) > CHUNK_WARNING_THRESHOLD:
                        st.warning(
                            f"This input will make {len(chunks)} extraction calls. "
                            "Increase the chunk size or shorten the source to reduce cost."
                        )

                    status.update(
                        label=f"Extracting from {len(chunks)} chunk(s)…",
                        state="running",
                    )
                    model = model_factory(effort)
                    result = extract_graph(
                        chunks,
                        model,
                        labels=loaded.labels,
                        characters=loaded.characters,
                    )

                    status.update(label="Merging and rendering…", state="running")
                    theme = current_theme()
                    html = build_graph_html(result.graph, theme=theme)
                    store_graph(
                        result.graph,
                        html,
                        loaded.text,
                        _source_meta(
                            result.labels,
                            result.chunks,
                            result.characters,
                            theme,
                        ),
                    )
                    status.update(label="Graph ready", state="complete")
                    st.toast("Knowledge graph ready")
                    st.rerun()
                except GraphRAGError as exc:
                    status.update(label="Could not build graph", state="error")
                    st.error(str(exc))
                except Exception:
                    logger.exception("Unexpected graph generation failure")
                    status.update(label="Could not build graph", state="error")
                    st.error("Something went wrong while building the graph.")

    _render_saved_graph_import()
    _render_format_cards()

    with st.expander("How it works", icon=":material/route:"):
        st.markdown(
            "1. **Load** text from your paste, upload, or example.\n"
            "2. **Chunk** it with overlap so context is not lost at boundaries.\n"
            "3. **Extract** entities and relationships from every chunk.\n"
            "4. **Merge** the results into one graph for visualization and Q&A."
        )
