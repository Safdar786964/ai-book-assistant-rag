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


def rerank_passages(
    query: str,
    passages: list[RetrievedPassage],
    top_k: int | None = None,
    model_name: str | None = None,
    enabled: bool = True,
    scorer: ScorerFn | None = None,
) -> RerankResult:
    """Re-rank retrieved passages locally using a Sentence Transformers CrossEncoder."""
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
