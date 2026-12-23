"""Tests for text splitting, chunk sizing, empty filtering, and metadata preservation."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from app.services.text_splitter import split_book_documents


def test_split_book_documents_preserves_metadata_and_assigns_chunk_ids():
    long_text = " ".join(f"spiritual_concept_{i}" for i in range(400))
    docs = [
        Document(
            page_content=long_text,
            metadata={
                "book_name": "Asrar Ul Qadri",
                "file_name": "asrar-ul-qadri.pdf",
                "page_number": 5,
                "source": "books/asrar-ul-qadri.pdf",
            },
        )
    ]

    result = split_book_documents(docs, chunk_size=1000, chunk_overlap=200)
    assert result.total_pages == 1
    assert result.total_chunks > 1
    assert result.chunk_size == 1000
    assert result.chunk_overlap == 200

    for idx, chunk in enumerate(result.chunks):
        assert len(chunk.page_content) <= 1000
        assert chunk.page_content.strip() != ""
        assert chunk.metadata["book_name"] == "Asrar Ul Qadri"
        assert chunk.metadata["page_number"] == 5
        assert chunk.metadata["chunk_index"] == idx
        assert chunk.metadata["chunk_id"] == f"books/asrar-ul-qadri.pdf:5:{idx}"


def test_split_book_documents_ignores_empty_pages():
    docs = [
        Document(page_content="   \n  ", metadata={"source": "books/a.pdf", "page_number": 1}),
        Document(page_content="Meaningful sentence.", metadata={"source": "books/a.pdf", "page_number": 2}),
    ]
    result = split_book_documents(docs, chunk_size=1000, chunk_overlap=200)
    assert result.total_chunks == 1
    assert result.chunks[0].metadata["page_number"] == 2


def test_split_book_documents_validates_chunk_parameters():
    with pytest.raises(ValueError):
        split_book_documents([], chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        split_book_documents([], chunk_size=500, chunk_overlap=500)
