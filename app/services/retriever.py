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


@dataclass
class RetrievalOutcome:
    """Detailed result returned by Stage 2 Advanced RAG hybrid retrieval."""

    passages: list[RetrievedPassage]
    original_query: str
    effective_query: str
    query_rewritten: bool = False
    used_hybrid: bool = False
    used_reranker: bool = False
    vector_count: int = 0
    bm25_count: int = 0
    reranker_note: str = ""


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedPassage]],
    weights: list[float] | None = None,
    rrf_k: int | None = None,
) -> list[RetrievedPassage]:
    """Combine multiple ranked passage lists using Reciprocal Rank Fusion (RRF).

    score(d) = sum_i weight_i / (rrf_k + rank_i(d)), where rank_i starts at 1.
    """
    k_const = rrf_k if rrf_k is not None else config.RRF_K
    if weights is None:
        weights = [1.0] * len(ranked_lists)

    fused_scores: dict[str, float] = {}
    best_passage: dict[str, RetrievedPassage] = {}
    sources_map: dict[str, set[str]] = {}

    for list_idx, passage_list in enumerate(ranked_lists):
        weight = weights[list_idx] if list_idx < len(weights) else 1.0
        for rank, passage in enumerate(passage_list, start=1):
            key = passage.chunk_id or f"{passage.source}:{passage.page_number}:{passage.content[:40]}"
            fused_scores[key] = fused_scores.get(key, 0.0) + (weight / (k_const + rank))

            method = str(passage.metadata.get("retrieval_method", f"list_{list_idx}"))
            sources_map.setdefault(key, set()).add(method)

            if key not in best_passage:
                best_passage[key] = passage

    if not fused_scores:
        return []

    max_rrf = max(fused_scores.values()) or 1.0
    ordered_keys = sorted(fused_scores.keys(), key=lambda key: fused_scores[key], reverse=True)

    fused_passages: list[RetrievedPassage] = []
    for key in ordered_keys:
        base = best_passage[key]
        raw_rrf = fused_scores[key]
        meta = dict(base.metadata)
        meta["rrf_score"] = round(raw_rrf, 6)
        meta["retrieval_methods"] = sorted(sources_map.get(key, set()))
        fused_passages.append(
            RetrievedPassage(
                book_name=base.book_name,
                file_name=base.file_name,
                page_number=base.page_number,
                source=base.source,
                chunk_id=base.chunk_id,
                content=base.content,
                score=min(1.0, max(0.0, raw_rrf / max_rrf)),
                metadata=meta,
            )
        )
    return fused_passages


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
        meta.setdefault("retrieval_method", "vector")
        meta["vector_score"] = round(similarity, 4)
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


def retrieve_advanced_passages(
    query: str,
    k: int | None = None,
    candidate_k: int | None = None,
    book_filter: str | None = None,
    use_hybrid: bool = True,
    use_reranker: bool = True,
    use_query_rewrite: bool = True,
    chat_history: list[dict[str, Any]] | None = None,
    embeddings: Embeddings | None = None,
    llm: Any | None = None,
    rerank_scorer: Any | None = None,
    chroma_db_dir: Path | None = None,
    collection_name: str | None = None,
) -> RetrievalOutcome:
    """Stage 2 Advanced RAG retrieval: Query Rewrite -> Vector + BM25 -> RRF -> Reranker."""
    from app.services.bm25_retriever import bm25_search
    from app.services.query_rewriter import rewrite_query
    from app.services.reranker import rerank_passages

    top_k = k or config.DEFAULT_TOP_K
    cand_k = max(top_k, candidate_k or config.RETRIEVAL_CANDIDATE_K)

    rewrite_res = rewrite_query(
        question=query,
        chat_history=chat_history,
        llm=llm,
        enabled=use_query_rewrite,
    )
    effective_query = rewrite_res.rewritten_query

    vector_passages = retrieve_relevant_passages(
        query=effective_query,
        k=cand_k if (use_hybrid or use_reranker) else top_k,
        book_filter=book_filter,
        embeddings=embeddings,
        chroma_db_dir=chroma_db_dir,
        collection_name=collection_name,
    )

    bm25_passages: list[RetrievedPassage] = []
    if use_hybrid:
        bm25_passages = bm25_search(
            query=effective_query,
            k=cand_k,
            book_filter=book_filter,
            chroma_db_dir=chroma_db_dir,
            collection_name=collection_name,
            raise_if_empty=False,
        )
        # Also run BM25 on the original query if LLM rewriting changed wording.
        if rewrite_res.was_rewritten:
            orig_bm25 = bm25_search(
                query=query,
                k=cand_k,
                book_filter=book_filter,
                chroma_db_dir=chroma_db_dir,
                collection_name=collection_name,
                raise_if_empty=False,
            )
            fused_passages = reciprocal_rank_fusion(
                [vector_passages, bm25_passages, orig_bm25],
                weights=[config.HYBRID_VECTOR_WEIGHT, config.HYBRID_BM25_WEIGHT, 0.7],
                rrf_k=config.RRF_K,
            )
        else:
            fused_passages = reciprocal_rank_fusion(
                [vector_passages, bm25_passages],
                weights=[config.HYBRID_VECTOR_WEIGHT, config.HYBRID_BM25_WEIGHT],
                rrf_k=config.RRF_K,
            )
    else:
        fused_passages = vector_passages

    rerank_res = rerank_passages(
        query=effective_query,
        passages=fused_passages,
        top_k=top_k,
        enabled=use_reranker,
        scorer=rerank_scorer,
    )

    return RetrievalOutcome(
        passages=rerank_res.passages,
        original_query=query,
        effective_query=effective_query,
        query_rewritten=rewrite_res.was_rewritten,
        used_hybrid=use_hybrid,
        used_reranker=rerank_res.applied,
        vector_count=len(vector_passages),
        bm25_count=len(bm25_passages),
        reranker_note=rerank_res.note,
    )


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
