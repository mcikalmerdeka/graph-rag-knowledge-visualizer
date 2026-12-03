from __future__ import annotations

import pytest

from graphrag.config import MAX_SOURCE_CHARS
from graphrag.errors import InputLoadError
from graphrag.inputs import (
    available_examples,
    load_example,
    load_pasted_text,
    load_uploaded_files,
)
from tests.conftest import (
    FakeUploadedFile,
    make_docx_bytes,
    make_empty_pdf_bytes,
    make_encrypted_pdf_bytes,
    make_pdf_bytes,
)


def test_load_pasted_text_trims_and_rejects_empty():
    loaded = load_pasted_text("  Hello graph  ")
    assert loaded.text == "Hello graph"
    assert loaded.labels == ["Pasted text"]
    assert loaded.characters == len("Hello graph")

    with pytest.raises(InputLoadError):
        load_pasted_text("   ")


def test_load_text_and_markdown_files_preserve_labels():
    files = [
        FakeUploadedFile("notes.txt", b"Plain text"),
        FakeUploadedFile("readme.md", b"# Heading"),
    ]

    loaded = load_uploaded_files(files)

    assert loaded.labels == ["notes.txt", "readme.md"]
    assert "Plain text" in loaded.text
    assert "# Heading" in loaded.text
    assert loaded.documents[0].metadata["file_type"] == "TEXT"
    assert loaded.documents[1].metadata["file_type"] == "MARKDOWN"


def test_load_pdf_extracts_text_and_page_markers():
    loaded = load_uploaded_files([FakeUploadedFile("paper.pdf", make_pdf_bytes())])

    assert "Hello graph" in loaded.text
    assert "Page 1" in loaded.text
    assert loaded.documents[0].metadata["file_type"] == "PDF"
    assert loaded.documents[0].metadata["page_count"] == 1


def test_load_empty_pdf_raises_clear_error():
    with pytest.raises(InputLoadError, match="extractable text"):
        load_uploaded_files([FakeUploadedFile("empty.pdf", make_empty_pdf_bytes())])


def test_load_encrypted_pdf_raises_clear_error():
    with pytest.raises(InputLoadError, match="encrypted"):
        load_uploaded_files(
            [FakeUploadedFile("secret.pdf", make_encrypted_pdf_bytes())]
        )


def test_load_docx_includes_paragraphs_and_tables():
    data = make_docx_bytes(
        ["Company overview"],
        [["Name", "Role"], ["Tesla", "Automotive"]],
    )

    loaded = load_uploaded_files([FakeUploadedFile("company.docx", data)])

    assert "Company overview" in loaded.text
    assert "Tesla" in loaded.text
    assert "Automotive" in loaded.text
    assert loaded.documents[0].metadata["file_type"] == "WORD"


def test_load_docx_with_only_tables_is_not_empty():
    data = make_docx_bytes([], [["Name", "Role"], ["SpaceX", "Aerospace"]])

    loaded = load_uploaded_files([FakeUploadedFile("table.docx", data)])

    assert "SpaceX" in loaded.text
    assert "Aerospace" in loaded.text


def test_load_multiple_files_collects_errors_but_keeps_successes():
    files = [
        FakeUploadedFile("good.txt", b"Good content"),
        FakeUploadedFile("bad.exe", b"binary"),
    ]

    loaded = load_uploaded_files(files)

    assert loaded.labels == ["good.txt"]
    assert len(loaded.errors) == 1
    assert "bad.exe" in loaded.errors[0]
    assert "Good content" in loaded.text


def test_load_all_failed_files_raises_combined_error():
    with pytest.raises(InputLoadError, match="bad.exe"):
        load_uploaded_files(
            [
                FakeUploadedFile("bad.exe", b"binary"),
                FakeUploadedFile("also.bad", b"binary"),
            ]
        )


def test_load_unsupported_extension_reports_format():
    loaded_error = None
    try:
        load_uploaded_files([FakeUploadedFile("bad.exe", b"binary")])
    except InputLoadError as exc:
        loaded_error = str(exc)

    assert loaded_error is not None
    assert "Unsupported file type" in loaded_error


def test_source_over_limit_raises_input_load_error():
    oversized = "x" * (MAX_SOURCE_CHARS + 1)

    with pytest.raises(InputLoadError, match="maximum"):
        load_uploaded_files([FakeUploadedFile("huge.txt", oversized.encode())])


def test_available_examples_and_load_example():
    examples = available_examples()
    assert "family_tree.txt" in examples

    loaded = load_example("family_tree.txt")
    assert loaded.labels == ["family_tree.txt"]
    assert loaded.characters > 0

from langchain_core.documents import Document

from graphrag.errors import ConfigurationError
from graphrag.inputs import chunk_documents


def _source(text: str, filename: str = "source.txt") -> Document:
    return Document(
        page_content=text,
        metadata={"filename": filename, "file_type": "TEXT", "source": filename},
    )


def test_short_document_produces_one_chunk_with_global_metadata():
    chunks = chunk_documents([_source("Short text.")], chunk_size=100, chunk_overlap=10)

    assert len(chunks) == 1
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[0].metadata["total_chunks"] == 1


def test_long_document_produces_multiple_chunks_with_indexes():
    text = "Sentence one. " * 100
    chunks = chunk_documents([_source(text)], chunk_size=100, chunk_overlap=10)

    assert len(chunks) > 1
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.metadata["total_chunks"] == len(chunks) for chunk in chunks)


def test_chunking_preserves_filename_and_file_type():
    chunks = chunk_documents([_source("Hello world", "notes.md")], chunk_size=100, chunk_overlap=10)

    assert chunks[0].metadata["filename"] == "notes.md"
    assert chunks[0].metadata["file_type"] == "TEXT"


def test_chunk_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ConfigurationError, match="overlap"):
        chunk_documents([_source("Hello")], chunk_size=100, chunk_overlap=100)


def test_chunking_no_documents_raises_input_error():
    with pytest.raises(InputLoadError):
        chunk_documents([], chunk_size=100)
