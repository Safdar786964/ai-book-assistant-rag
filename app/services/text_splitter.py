"""Text chunking service using LangChain's `RecursiveCharacterTextSplitter`.

Preserves book and page metadata, drops empty chunks, and assigns deterministic
chunk IDs (`<source>:<page_number>:<chunk_index>`).
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config


@dataclass
class SplitResult:
    """Output of splitting extracted book pages into chunks."""

    chunks: list[Document]
    total_pages: int
    total_chunks: int
    chunk_size: int
    chunk_overlap: int


def split_book_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    deduplicate: bool = True,
) -> SplitResult:
    """Split extracted page documents into overlapping chunks while preserving metadata."""
    resolved_size = chunk_size if chunk_size is not None else config.CHUNK_SIZE
    resolved_overlap = chunk_overlap if chunk_overlap is not None else config.CHUNK_OVERLAP

    if resolved_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if resolved_overlap < 0 or resolved_overlap >= resolved_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    if not documents:
        return SplitResult(
            chunks=[],
            total_pages=0,
            total_chunks=0,
            chunk_size=resolved_size,
            chunk_overlap=resolved_overlap,
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=resolved_size,
        chunk_overlap=resolved_overlap,
        length_function=len,
        is_separator_regex=False,
    )

    raw_chunks = splitter.split_documents(documents)

    clean_chunks: list[Document] = []
    seen_texts: set[tuple[str, str]] = set()
    last_page_key: str | None = None
    chunk_idx = 0

    for chunk in raw_chunks:
        text = (chunk.page_content or "").strip()
        if not text:
            continue

        meta = dict(chunk.metadata or {})
        if deduplicate:
            dedup_key = (
                str(meta.get("book_name", meta.get("source", ""))).strip().lower(),
                " ".join(text.lower().split()),
            )
            if dedup_key in seen_texts:
                continue
            seen_texts.add(dedup_key)
        source = str(meta.get("source", "unknown"))
        page_num = meta.get("page_number", meta.get("page", 1))
        page_key = f"{source}:{page_num}"

        if page_key == last_page_key:
            chunk_idx += 1
        else:
            chunk_idx = 0
            last_page_key = page_key

        chunk_id = f"{page_key}:{chunk_idx}"
        meta["chunk_index"] = chunk_idx
        meta["chunk_id"] = chunk_id
        meta["id"] = chunk_id

        clean_chunks.append(Document(page_content=text, metadata=meta))

    return SplitResult(
        chunks=clean_chunks,
        total_pages=len(documents),
        total_chunks=len(clean_chunks),
        chunk_size=resolved_size,
        chunk_overlap=resolved_overlap,
    )
