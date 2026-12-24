"""Local document re-ranking using Sentence Transformers CrossEncoder.

Runs completely locally (free, open-source, zero API calls) and degrades
gracefully to original ranking if disabled or if the model cannot be loaded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

from app import config
from app.services.retriever import RetrievedPassage
from app.services.urdu_text import normalize_urdu_for_search

ScorerFn = Callable[[list[tuple[str, str]]], list[float]]


@dataclass
class RerankResult:
    """Output of local CrossEncoder re-ranking."""

    passages: list[RetrievedPassage]
    model_name: str
    applied: bool
    note: str = ""


@lru_cache(maxsize=1)
def _get_cross_encoder(model_name: str):
    config.apply_cpu_resource_limits(apply_torch=True)
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name, device="cpu")


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _lightweight_multilingual_rerank(
    query: str,
    passages: list[RetrievedPassage],
    top_k: int,
) -> RerankResult:
    """Zero-PyTorch fallback reranker using normalized Urdu/English lexical & phrase overlap."""
    q_norm = normalize_urdu_for_search(query)
    q_tokens = {t for t in q_norm.split() if len(t) > 1}

    rescored: list[RetrievedPassage] = []
    for p in passages:
        doc_norm = normalize_urdu_for_search(p.content)
        doc_tokens = set(doc_norm.split())
        overlap = len(q_tokens & doc_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
        phrase_bonus = 0.25 if (len(q_norm) >= 6 and q_norm in doc_norm) else 0.0
        blended = min(1.0, round(0.55 * float(p.score) + 0.45 * min(1.0, overlap + phrase_bonus), 4))
        meta = dict(p.metadata)
        meta["rerank_score"] = blended
        rescored.append(
            RetrievedPassage(
                book_name=p.book_name,
                file_name=p.file_name,
                page_number=p.page_number,
                source=p.source,
                chunk_id=p.chunk_id,
                content=p.content,
                score=blended,
                metadata=meta,
            )
        )
    rescored.sort(key=lambda item: item.score, reverse=True)
    return RerankResult(
        passages=rescored[:top_k],
        model_name="lightweight-multilingual-lexical",
        applied=True,
        note="Reranked via lightweight multilingual lexical scorer (zero-PyTorch cloud fallback)",
    )


def rerank_passages(
    query: str,
    passages: list[RetrievedPassage],
    top_k: int | None = None,
    model_name: str | None = None,
    enabled: bool = True,
    scorer: ScorerFn | None = None,
) -> RerankResult:
    """Re-rank retrieved passages locally using CrossEncoder (or lightweight cloud fallback)."""
    limit = top_k or config.DEFAULT_TOP_K
    target_model = model_name or config.RERANKER_MODEL

    if not passages:
        return RerankResult(passages=[], model_name=target_model, applied=False, note="No passages")

    if not enabled:
        return RerankResult(
            passages=passages[:limit],
            model_name=target_model,
            applied=False,
            note="Reranker disabled",
        )

    if scorer is None and not config.local_embeddings_available():
        return _lightweight_multilingual_rerank(query, passages, limit)

    pairs = [(query, p.content) for p in passages]
    try:
        if scorer is not None:
            raw_scores = [float(s) for s in scorer(pairs)]
        else:
            encoder = _get_cross_encoder(target_model)
            raw_scores = [
                float(s)
                for s in encoder.predict(
                    pairs,
                    batch_size=config.RERANK_BATCH_SIZE,
                    show_progress_bar=False,
                )
            ]
    except ImportError:
        return _lightweight_multilingual_rerank(query, passages, limit)
    except Exception as exc:
        return RerankResult(
            passages=passages[:limit],
            model_name=target_model,
            applied=False,
            note=f"Reranker unavailable ({exc}); kept fusion order",
        )

    reranked: list[RetrievedPassage] = []
    for passage, raw_score in zip(passages, raw_scores):
        norm_score = _sigmoid(raw_score)
        meta = dict(passage.metadata)
        meta["raw_rerank_score"] = round(raw_score, 4)
        meta["rerank_score"] = round(norm_score, 4)
        reranked.append(
            RetrievedPassage(
                book_name=passage.book_name,
                file_name=passage.file_name,
                page_number=passage.page_number,
                source=passage.source,
                chunk_id=passage.chunk_id,
                content=passage.content,
                score=norm_score,
                metadata=meta,
            )
        )

    reranked.sort(key=lambda item: item.score, reverse=True)
    return RerankResult(
        passages=reranked[:limit],
        model_name=target_model,
        applied=True,
        note=f"Reranked {len(passages)} candidates locally via {target_model}",
    )
