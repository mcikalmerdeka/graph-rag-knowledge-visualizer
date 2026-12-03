"""Application paths, limits, supported formats, and secret lookup."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ASSETS_DIR = PROJECT_ROOT / "assets"
LOG_DIR = PROJECT_ROOT / "logs"

DEFAULT_CHUNK_SIZE = 1500
DEFAULT_CHUNK_OVERLAP = 200
MAX_SOURCE_CHARS = 250_000
MAX_CHUNKS = 40
CHUNK_WARNING_THRESHOLD = 20
LLM_MAX_TOKENS = 8192
MAX_HISTORY_MESSAGES = 6
MAX_CONTEXT_NODES = 30
MAX_CONTEXT_EDGES = 60
RETRIEVAL_MAX_DEPTH = 2
RETRIEVAL_SEEDS = 6

SUPPORTED_FILE_TYPES = {
    "text": ("txt",),
    "markdown": ("md",),
    "pdf": ("pdf",),
    "word": ("docx",),
}
ALL_SUPPORTED_EXTENSIONS = tuple(
    extension
    for extensions in SUPPORTED_FILE_TYPES.values()
    for extension in extensions
)


def get_secret(name: str) -> str | None:
    """Read a secret from the environment, then Streamlit secrets.

    Environment variables win so local `.env` files keep working. The
    Streamlit fallback supports Community Cloud deployments without logging
    the value.
    """
    value = os.getenv(name)
    if value:
        return value

    try:
        import streamlit as st

        secret = st.secrets.get(name) if hasattr(st.secrets, "get") else st.secrets[name]
        if secret:
            return str(secret)
    except Exception:  # noqa: BLE001 - Streamlit raises several internal secret errors
        return None

    return None


def get_api_key(env_name: str = "OPENAI_API_KEY") -> str | None:
    """Return a provider API key without caching it at import time."""
    return get_secret(env_name)
