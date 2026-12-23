"""RAG evaluation service supporting RAGAS metrics and offline heuristic checks.

Provides:
  - Offline, zero-API heuristic evaluation (citation coverage, context lexical grounding,
    reference overlap) suitable for free-tier testing without consuming quota.
  - RAGAS evaluation (`Faithfulness`, `ResponseRelevancy`, `LLMContextPrecisionWithoutReference`)
    wrapped safely with `LangchainLLMWrapper` and `LangchainEmbeddingsWrapper`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from app.services.embeddings import MissingAPIKeyError, get_embeddings_model
from app.services.rag_pipeline import get_chat_model
from app.services.urdu_text import normalize_urdu_for_search
from app.utils.helpers import mask_secrets


@dataclass
class EvalSampleInput:
    """Single RAG evaluation example."""

    question: str
    answer: str
    contexts: list[str]
    reference: str = ""


@dataclass
class EvaluationSummary:
    """Combined RAGAS + local groundedness evaluation scores."""

    ragas_used: bool = False
    ragas_scores: dict[str, float] = field(default_factory=dict)
    local_scores: dict[str, float] = field(default_factory=dict)
    per_sample: list[dict[str, Any]] = field(default_factory=list)
    note: str = ""


def evaluate_locally(samples: list[EvalSampleInput]) -> EvaluationSummary:
    """Compute deterministic offline RAG quality metrics with zero API calls."""
    if not samples:
        return EvaluationSummary(ragas_used=False, note="No evaluation samples provided.")

    citation_scores: list[float] = []
    grounding_scores: list[float] = []
    ref_scores: list[float] = []
    per_sample: list[dict[str, Any]] = []

    for item in samples:
        ans = (item.answer or "").strip()
        ans_lower = ans.lower()
        ans_norm = normalize_urdu_for_search(ans)
        context_norm = normalize_urdu_for_search(" ".join(item.contexts))

        has_citation = bool(
            re.search(r"\[[^\]]*(page|صفحہ)\s*\d*[^\]]*\]", ans, re.IGNORECASE)
            or re.search(r"\bpage\s+\d+\b", ans, re.IGNORECASE)
            or "صفحہ" in ans
        )
        cit_score = 1.0 if has_citation else 0.0

        ans_tokens = set(re.findall(r"[a-zA-Z]{4,}|[\u0600-\u06FF]{2,}", ans_norm))
        if ans_tokens and context_norm:
            overlap = sum(1 for tok in ans_tokens if tok in context_norm) / len(ans_tokens)
        else:
            overlap = 0.0

        ref_overlap = None
        if item.reference.strip():
            ref_norm = normalize_urdu_for_search(item.reference)
            ref_tokens = set(
                re.findall(r"[a-zA-Z]{4,}|[\u0600-\u06FF]{2,}", ref_norm)
            )
            if ref_tokens:
                ref_overlap = sum(1 for tok in ref_tokens if tok in ans_norm or tok in ans_lower) / len(ref_tokens)
                ref_scores.append(ref_overlap)

        citation_scores.append(cit_score)
        grounding_scores.append(overlap)

        row: dict[str, Any] = {
            "question": item.question,
            "citation_present": round(cit_score, 3),
            "context_lexical_overlap": round(overlap, 3),
        }
        if ref_overlap is not None:
            row["reference_term_recall"] = round(ref_overlap, 3)
        per_sample.append(row)

    local_summary = {
        "citation_presence": round(sum(citation_scores) / len(citation_scores), 3),
        "context_lexical_grounding": round(sum(grounding_scores) / len(grounding_scores), 3),
    }
    if ref_scores:
        local_summary["reference_term_recall"] = round(sum(ref_scores) / len(ref_scores), 3)

    return EvaluationSummary(
        ragas_used=False,
        local_scores=local_summary,
        per_sample=per_sample,
        note="Offline heuristic evaluation completed (zero API calls).",
    )


def evaluate_with_ragas(
    samples: list[EvalSampleInput],
    llm: BaseChatModel | None = None,
    embeddings: Embeddings | None = None,
    run_ragas: bool = True,
) -> EvaluationSummary:
    """Run RAGAS evaluation (`Faithfulness`, `ResponseRelevancy`, `ContextPrecision`),
    always returning local heuristic metrics alongside RAGAS results.
    """
    local_res = evaluate_locally(samples)
    if not samples or not run_ragas:
        return local_res

    try:
        from ragas import EvaluationDataset, SingleTurnSample, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics._answer_relevance import ResponseRelevancy
        from ragas.metrics._context_precision import LLMContextPrecisionWithoutReference
        from ragas.metrics._faithfulness import Faithfulness
    except Exception as exc:
        local_res.note = f"RAGAS unavailable ({exc}); returned offline heuristic metrics."
        return local_res

    try:
        active_llm = llm or get_chat_model(temperature=0.0)
        active_emb = embeddings or get_embeddings_model()
    except MissingAPIKeyError as exc:
        local_res.note = f"{exc} Returned offline heuristic metrics only."
        return local_res

    ragas_samples = [
        SingleTurnSample(
            user_input=s.question,
            response=s.answer,
            retrieved_contexts=s.contexts or [""],
            reference=s.reference or None,
        )
        for s in samples
    ]
    dataset = EvaluationDataset(samples=ragas_samples)

    metrics = [
        Faithfulness(),
        ResponseRelevancy(),
        LLMContextPrecisionWithoutReference(),
    ]

    try:
        eval_result = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=LangchainLLMWrapper(active_llm),
            embeddings=LangchainEmbeddingsWrapper(active_emb),
            raise_exceptions=False,
            show_progress=False,
        )
        df = eval_result.to_pandas()
        ragas_scores: dict[str, float] = {}
        for col in df.columns:
            if col in {"user_input", "retrieved_contexts", "response", "reference"}:
                continue
            vals = [float(v) for v in df[col].tolist() if isinstance(v, (int, float)) and not math.isnan(float(v))]
            if vals:
                ragas_scores[col] = round(sum(vals) / len(vals), 3)

        if not ragas_scores:
            local_res.note = (
                "RAGAS returned no numeric scores (likely free-tier rate limit or JSON format mismatch); "
                "offline heuristic metrics are shown."
            )
            return local_res

        local_res.ragas_used = True
        local_res.ragas_scores = ragas_scores
        local_res.note = "RAGAS evaluation completed."
        return local_res
    except Exception as exc:
        local_res.note = (
            f"RAGAS evaluation fell back to offline metrics ({mask_secrets(str(exc))})."
        )
        return local_res
