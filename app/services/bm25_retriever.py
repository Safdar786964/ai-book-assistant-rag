"""Local BM25 lexical search over chunks stored in the persistent ChromaDB database.

Uses `rank_bm25.BM25Okapi` (free, offline, zero API calls) and reads existing
documents/metadata directly from `data/chroma_db/` for full backward compatibility.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi

from app import config
from app.services.retriever import EmptyVectorStoreError, RetrievedPassage
from app.services.urdu_text import normalize_urdu_for_search

# Match ASCII/Latin words/numbers as well as Urdu/Arabic Unicode script words.
_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+|[\u0600-\u06FF]+")


def tokenize_multilingual(text: str) -> list[str]:
    """Tokenize and normalize English and Urdu/Arabic text for BM25 matching."""
    if not text:
        return []
    normalized = normalize_urdu_for_search(text)
    tokens = _TOKEN_PATTERN.findall(normalized)
    return [tok for tok in tokens if len(tok) > 1 or ("\u0600" <= tok <= "\u06ff")]


@dataclass
class _CachedCorpus:
    doc_count: int
    ids: list[str]
    documents: list[str]
    metadatas: list[dict[str, Any]]
    tokenized_docs: list[list[str]]
    bm25: BM25Okapi


_INDEX_CACHE: dict[tuple[str, str], _CachedCorpus] = {}


def invalidate_bm25_cache() -> None:
    """Clear the in-memory BM25 cache (useful after re-indexing or in tests)."""
    _INDEX_CACHE.clear()


def _load_or_build_corpus(
    chroma_db_dir: Path,
    collection_name: str,
) -> _CachedCorpus | None:
    if not chroma_db_dir.exists():
        return None

    client = chromadb.PersistentClient(path=str(chroma_db_dir))
    try:
        collection = client.get_collection(name=collection_name)
    except Exception:
        return None

    doc_count = int(collection.count())
    if doc_count == 0:
        return None

    cache_key = (str(chroma_db_dir.resolve()), collection_name)
    cached = _INDEX_CACHE.get(cache_key)
    if cached is not None and cached.doc_count == doc_count:
        return cached

    raw = collection.get(include=["documents", "metadatas"])
    ids = [str(cid) for cid in (raw.get("ids") or [])]
    docs = [str(d or "") for d in (raw.get("documents") or [])]
    metas = [dict(m or {}) for m in (raw.get("metadatas") or [])]

    tokenized = [tokenize_multilingual(doc) for doc in docs]
    # Guard against an empty vocabulary if all docs had no valid tokens.
    safe_tokenized = [toks if toks else ["_empty_"] for toks in tokenized]
    bm25 = BM25Okapi(safe_tokenized)

    corpus = _CachedCorpus(
        doc_count=doc_count,
        ids=ids,
        documents=docs,
        metadatas=metas,
        tokenized_docs=safe_tokenized,
        bm25=bm25,
    )
    _INDEX_CACHE[cache_key] = corpus
    return corpus


def bm25_search(
    query: str,
    k: int = 10,
    book_filter: str | None = None,
    language_filter: set[str] | None = None,
    chroma_db_dir: Path | None = None,
    collection_name: str | None = None,
    raise_if_empty: bool = False,
) -> list[RetrievedPassage]:
    """Run local BM25 keyword search over the indexed ChromaDB chunks."""
    cleaned = (query or "").strip()
    if not cleaned:
        raise ValueError("Search query cannot be empty.")

    target_dir = Path(chroma_db_dir or config.CHROMA_DB_DIR)
    target_collection = collection_name or config.CHROMA_COLLECTION_NAME

    corpus = _load_or_build_corpus(target_dir, target_collection)
    if corpus is None:
        if raise_if_empty:
            raise EmptyVectorStoreError(
                "No indexed book chunks found in ChromaDB. Please index your books first."
            )
        return []

    query_tokens = tokenize_multilingual(cleaned)
    if not query_tokens:
        return []

    raw_scores = corpus.bm25.get_scores(query_tokens)

    scored_indices: list[tuple[int, float]] = []
    for idx, raw_score in enumerate(raw_scores):
        score_val = float(raw_score)
        if score_val <= 0.0:
            continue
        meta = corpus.metadatas[idx]
        if book_filter and book_filter != "All Books":
            if meta.get("book_name") != book_filter:
                continue
        if language_filter:
            lang = meta.get("page_language") or meta.get("book_language")
            if lang not in language_filter:
                continue
        scored_indices.append((idx, score_val))

    # On tiny corpora (e.g. <= 4 chunks), BM25Okapi IDF can equal 0.0 when a term appears
    # in >= 50% of chunks. Fall back to smoothed term-frequency overlap in that edge case.
    if not scored_indices and corpus.doc_count <= 4:
        q_set = set(query_tokens)
        for idx, doc_toks in enumerate(corpus.tokenized_docs):
            meta = corpus.metadatas[idx]
            if book_filter and book_filter != "All Books":
                if meta.get("book_name") != book_filter:
                    continue
            if language_filter:
                lang = meta.get("page_language") or meta.get("book_language")
                if lang not in language_filter:
                    continue
            hits = sum(doc_toks.count(tok) for tok in q_set)
            if hits > 0:
                scored_indices.append((idx, hits / (len(doc_toks) + 1.0)))

    if not scored_indices:
        return []

    scored_indices.sort(key=lambda pair: pair[1], reverse=True)
    top_pairs = scored_indices[:k]
    max_score = top_pairs[0][1] if top_pairs[0][1] > 0 else 1.0

    passages: list[RetrievedPassage] = []
    for idx, raw_score in top_pairs:
        meta = dict(corpus.metadatas[idx])
        meta["raw_bm25_score"] = round(raw_score, 4)
        meta["retrieval_method"] = "bm25"
        passages.append(
            RetrievedPassage(
                book_name=str(meta.get("book_name", "Unknown Book")),
                file_name=str(meta.get("file_name", "unknown.pdf")),
                page_number=meta.get("page_number", meta.get("page", "?")),
                source=str(meta.get("source", "")),
                chunk_id=corpus.ids[idx],
                content=corpus.documents[idx],
                score=min(1.0, max(0.0, raw_score / max_score)),
                metadata=meta,
            )
        )
    return passages
