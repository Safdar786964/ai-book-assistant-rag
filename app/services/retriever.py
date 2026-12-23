"""Semantic retrieval service over the persistent ChromaDB vector store."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chromadb
from langchain_core.embeddings import Embeddings

from app import config
from app.services.vector_store import get_chroma_vector_store


class EmptyVectorStoreError(RuntimeError):
    """Raised when querying before any books have been indexed into ChromaDB."""


@dataclass
class RetrievedPassage:
    """A single retrieved book chunk with citation metadata."""

    book_name: str
    file_name: str
    page_number: int | str
    source: str
    chunk_id: str
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


def retrieve_relevant_passages(
    query: str,
    k: int | None = None,
    book_filter: str | None = None,
    embeddings: Embeddings | None = None,
    chroma_db_dir: Path | None = None,
    collection_name: str | None = None,
) -> list[RetrievedPassage]:
    """Perform semantic similarity search across all books or a selected book."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        raise ValueError("Question cannot be empty.")

    target_dir = Path(chroma_db_dir or config.CHROMA_DB_DIR)
    target_collection = collection_name or config.CHROMA_COLLECTION_NAME
    top_k = k or config.DEFAULT_TOP_K

    store = get_chroma_vector_store(
        embeddings=embeddings,
        chroma_db_dir=target_dir,
        collection_name=target_collection,
    )

    if store._collection.count() == 0:
        raise EmptyVectorStoreError(
            "No indexed book chunks found in ChromaDB. Please index your books first."
        )

    search_filter: dict[str, Any] | None = None
    if book_filter and book_filter != "All Books":
        search_filter = {"book_name": book_filter}

    results = store.similarity_search_with_score(
        cleaned_query,
        k=top_k,
        filter=search_filter,
    )

    passages: list[RetrievedPassage] = []
    for doc, distance in results:
        meta = dict(doc.metadata or {})
        # Chroma cosine distance is in [0, 2]; convert to bounded similarity score.
        similarity = max(0.0, min(1.0, 1.0 - float(distance))) if distance is not None else 0.0
        passages.append(
            RetrievedPassage(
                book_name=str(meta.get("book_name", "Unknown Book")),
                file_name=str(meta.get("file_name", "unknown.pdf")),
                page_number=meta.get("page_number", meta.get("page", "?")),
                source=str(meta.get("source", "")),
                chunk_id=str(meta.get("chunk_id", meta.get("id", ""))),
                content=doc.page_content or "",
                score=similarity,
                metadata=meta,
            )
        )
    return passages


def get_book_passages_for_summary(
    book_name: str,
    max_chunks: int = 12,
    chroma_db_dir: Path | None = None,
    collection_name: str | None = None,
) -> tuple[list[RetrievedPassage], int]:
    """Sample representative chunks evenly across an indexed book without an API embedding call."""
    target_dir = Path(chroma_db_dir or config.CHROMA_DB_DIR)
    target_collection = collection_name or config.CHROMA_COLLECTION_NAME

    if not target_dir.exists():
        raise EmptyVectorStoreError("Vector database directory does not exist yet.")

    client = chromadb.PersistentClient(path=str(target_dir))
    try:
        collection = client.get_collection(name=target_collection)
    except Exception as exc:
        raise EmptyVectorStoreError("No indexed book collection found.") from exc

    raw = collection.get(
        where={"book_name": book_name},
        include=["documents", "metadatas"],
    )
    ids = raw.get("ids") or []
    docs = raw.get("documents") or []
    metas = raw.get("metadatas") or []

    total_chunks = len(ids)
    if total_chunks == 0:
        raise EmptyVectorStoreError(f"No indexed chunks found for book '{book_name}'.")

    items = list(zip(ids, docs, metas))
    items.sort(
        key=lambda row: (
            int((row[2] or {}).get("page_number", 0)),
            int((row[2] or {}).get("chunk_index", 0)),
        )
    )

    if len(items) > max_chunks:
        step = len(items) / max_chunks
        sampled = [items[int(i * step)] for i in range(max_chunks)]
    else:
        sampled = items

    passages = [
        RetrievedPassage(
            book_name=str((meta or {}).get("book_name", book_name)),
            file_name=str((meta or {}).get("file_name", "")),
            page_number=(meta or {}).get("page_number", "?"),
            source=str((meta or {}).get("source", "")),
            chunk_id=str(cid),
            content=text or "",
            score=1.0,
            metadata=dict(meta or {}),
        )
        for cid, text, meta in sampled
    ]
    return passages, total_chunks
