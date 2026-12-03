from __future__ import annotations

import io

import pymupdf
from docx import Document as DocxDocument
from langchain_core.messages import AIMessage


class FakeChatModel:
    """Small chat-model double for retrieval tests."""

    def __init__(self, response: str = "Fake answer", fail: bool = False):
        self.response = response
        self.fail = fail
        self.calls: list = []

    def invoke(self, messages):
        self.calls.append(messages)
        if self.fail:
            raise RuntimeError("model failed")
        return AIMessage(content=self.response)


class FakeUploadedFile:
    """Minimal stand-in for Streamlit's UploadedFile."""

    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data

    def getbuffer(self) -> memoryview:
        return memoryview(self._data)

    @property
    def size(self) -> int:
        return len(self._data)


def make_pdf_bytes(text: str = "Hello graph") -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    data = document.tobytes()
    document.close()
    return data


def make_empty_pdf_bytes() -> bytes:
    document = pymupdf.open()
    document.new_page()
    data = document.tobytes()
    document.close()
    return data


def make_encrypted_pdf_bytes(text: str = "Secret graph") -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    data = document.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner",
        user_pw="user",
    )
    document.close()
    return data


def make_docx_bytes(
    paragraphs: list[str],
    table_rows: list[list[str]] | None = None,
) -> bytes:
    document = DocxDocument()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    if table_rows:
        table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for row_index, row in enumerate(table_rows):
            for column_index, value in enumerate(row):
                table.cell(row_index, column_index).text = value
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()
