"""Source loading for pasted text, files, examples, and chunking."""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import (
    DATA_DIR,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    MAX_SOURCE_CHARS,
    SUPPORTED_FILE_TYPES,
)
from .errors import ConfigurationError, InputLoadError
from .logging_config import get_logger

logger = get_logger("inputs")

_FILE_TYPE_LABELS = {
    "txt": "TEXT",
    "md": "MARKDOWN",
    "pdf": "PDF",
    "docx": "WORD",
}
_SUPPORTED_DISPLAY = "TXT, MD, PDF, DOCX"


@dataclass
class LoadedInput:
    """One or more source documents ready for chunking."""

    documents: list[Document]
    labels: list[str]
    errors: list[str]

    @property
    def text(self) -> str:
        return "\n\n---\n\n".join(
            document.page_content.strip()
            for document in self.documents
            if document.page_content.strip()
        )

    @property
    def characters(self) -> int:
        return len(self.text)


def _validate_size(loaded: LoadedInput) -> LoadedInput:
    if loaded.characters > MAX_SOURCE_CHARS:
        raise InputLoadError(
            f"Source is {loaded.characters:,} characters, above the "
            f"{MAX_SOURCE_CHARS:,}-character maximum. Shorten the input or "
            "split it into multiple graphs."
        )
    if not loaded.documents:
        raise InputLoadError("No content was loaded.")
    return loaded


def _document(filename: str, text: str, file_type: str, **metadata: Any) -> Document:
    return Document(
        page_content=text.strip(),
        metadata={
            "filename": filename,
            "source": filename,
            "file_type": file_type,
            **metadata,
        },
    )


def load_pasted_text(text: str) -> LoadedInput:
    """Normalize pasted text into a single source document."""
    cleaned = text.strip()
    if not cleaned:
        raise InputLoadError("Paste some text before building a graph.")

    return _validate_size(
        LoadedInput(
            documents=[_document("Pasted text", cleaned, "TEXT")],
            labels=["Pasted text"],
            errors=[],
        )
    )


def available_examples() -> list[str]:
    """Return the sorted example filenames in data/."""
    if not DATA_DIR.exists():
        return []
    return sorted(path.name for path in DATA_DIR.glob("*.txt"))


def load_example(filename: str) -> LoadedInput:
    """Load one example document from data/."""
    path = DATA_DIR / filename
    if not path.exists():
        raise InputLoadError(f"Example '{filename}' was not found in {DATA_DIR}.")

    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise InputLoadError(f"Example '{filename}' is empty.")

    return _validate_size(
        LoadedInput(
            documents=[_document(filename, text, "TEXT")],
            labels=[filename],
            errors=[],
        )
    )


def _load_text_file(name: str, data: bytes, file_type: str) -> Document:
    text = data.decode("utf-8", errors="replace").strip()
    if not text:
        raise InputLoadError(f"'{name}' is empty.")
    return _document(name, text, file_type)


def _load_pdf_file(name: str, data: bytes) -> Document:
    document = pymupdf.open(stream=data, filetype="pdf")
    try:
        if document.needs_pass:
            raise InputLoadError(
                f"PDF '{name}' is encrypted and cannot be read without a password."
            )

        pages: list[str] = []
        for page_number, page in enumerate(document, start=1):
            page_text = page.get_text("text").strip()
            if page_text:
                pages.append(f"Page {page_number}\n{page_text}")

        if not pages:
            raise InputLoadError(
                f"PDF '{name}' contains no extractable text (it may be image-only or empty)."
            )

        return _document(
            name,
            "\n\n".join(pages),
            "PDF",
            page_count=document.page_count,
        )
    finally:
        document.close()


def _load_docx_file(name: str, data: bytes) -> Document:
    document = DocxDocument(io.BytesIO(data))
    parts: list[str] = []

    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            parts.append(paragraph.text.strip())

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    text = "\n\n".join(parts).strip()
    if not text:
        raise InputLoadError(f"Word document '{name}' contains no text or tables.")
    return _document(name, text, "WORD")


def _load_uploaded_file(file: Any) -> Document:
    name = str(file.name)
    extension = Path(name).suffix.lower().lstrip(".")
    file_type = _FILE_TYPE_LABELS.get(extension)
    if file_type is None:
        raise InputLoadError(
            f"Unsupported file type '.{extension}' for '{name}'. "
            f"Supported formats: {_SUPPORTED_DISPLAY}."
        )

    data = file.getvalue()
    if extension in SUPPORTED_FILE_TYPES["text"] + SUPPORTED_FILE_TYPES["markdown"]:
        return _load_text_file(name, data, file_type)
    if extension == "pdf":
        return _load_pdf_file(name, data)
    return _load_docx_file(name, data)


def load_uploaded_files(files: Sequence[Any]) -> LoadedInput:
    """Load many uploaded files, collecting per-file failures."""
    if not files:
        raise InputLoadError("Choose at least one file to load.")

    documents: list[Document] = []
    labels: list[str] = []
    errors: list[str] = []

    for file in files:
        name = str(getattr(file, "name", "unknown"))
        try:
            document = _load_uploaded_file(file)
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the batch
            logger.warning("Could not load %s: %s", name, exc)
            errors.append(f"{name}: {exc}")
            continue

        documents.append(document)
        labels.append(name)

    if not documents:
        details = "\n".join(errors) if errors else "No files were provided."
        raise InputLoadError(f"Failed to load all documents:\n{details}")

    loaded = _validate_size(LoadedInput(documents=documents, labels=labels, errors=errors))
    if errors:
        logger.warning("Some files failed to load: %s", "; ".join(errors))
    return loaded


def chunk_documents(
    documents: Sequence[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Split source documents into overlapping chunks with global indexes."""
    if not documents:
        raise InputLoadError("No documents to chunk.")
    if chunk_size <= 0:
        raise ConfigurationError("chunk_size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ConfigurationError(
            "chunk_overlap must be greater than or equal to zero and smaller "
            "than chunk_size."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", ", ", " ", ""],
    )

    chunks: list[Document] = []
    for document in documents:
        chunks.extend(splitter.split_documents([document]))

    if not chunks:
        raise InputLoadError("Chunking produced no text.")

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
        chunk.metadata["total_chunks"] = len(chunks)

    logger.info("Created %s chunk(s) from %s document(s)", len(chunks), len(documents))
    return chunks
