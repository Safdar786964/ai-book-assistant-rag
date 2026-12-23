"""LLM-based query rewriting for Stage 2 Advanced RAG.

Rewrites conversational follow-ups and bilingual (English/Urdu) user queries into
clear standalone search queries for better dense + BM25 retrieval. Falls back
gracefully to the original query on disabled mode, missing keys, or rate limits.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.services.embeddings import MissingAPIKeyError
from app.services.rag_pipeline import get_chat_model

_REWRITE_SYSTEM_PROMPT = (
    "You optimize search queries for a bilingual (English and Urdu) PDF book library "
    "about Sultan Bahoo and Sufism. Given a user question (and optional recent conversation), "
    "output ONLY a single concise search query (no quotes, no explanation). "
    "Preserve key spiritual terms (e.g., Faqr, Murshid, Talib, Ishq, Dhikr, Tawajjah, Kalma). "
    "If the question is in Urdu script, include both the core Urdu phrase and concise English "
    "transliterated keywords so both lexical BM25 and semantic search match accurately."
)


@dataclass
class RewriteResult:
    """Outcome of query rewriting."""

    original_query: str
    rewritten_query: str
    was_rewritten: bool
    reason: str = ""


def rewrite_query(
    question: str,
    chat_history: Sequence[dict[str, Any]] | None = None,
    llm: BaseChatModel | None = None,
    enabled: bool = True,
) -> RewriteResult:
    """Rewrite `question` into a retrieval-optimized query via Gemini (with safe fallback)."""
    cleaned = (question or "").strip()
    if not cleaned:
        return RewriteResult(
            original_query=question,
            rewritten_query=cleaned,
            was_rewritten=False,
            reason="Empty query",
        )

    if not enabled:
        return RewriteResult(
            original_query=cleaned,
            rewritten_query=cleaned,
            was_rewritten=False,
            reason="Query rewriting disabled",
        )

    history_lines: list[str] = []
    if chat_history:
        for msg in list(chat_history)[-4:]:
            role = msg.get("role", "user")
            content = str(msg.get("content", "")).strip()
            if content:
                history_lines.append(f"{role}: {content[:240]}")

    history_block = "\n".join(history_lines) if history_lines else "None"
    prompt = (
        f"Recent conversation:\n{history_block}\n\n"
        f"User question: {cleaned}\n\n"
        f"Standalone search query:"
    )

    try:
        model = llm or get_chat_model(temperature=0.0)
    except MissingAPIKeyError:
        return RewriteResult(
            original_query=cleaned,
            rewritten_query=cleaned,
            was_rewritten=False,
            reason="API key unavailable; using original query",
        )

    delay = 5
    for attempt in range(2):
        try:
            response = model.invoke(
                [
                    SystemMessage(content=_REWRITE_SYSTEM_PROMPT),
                    HumanMessage(content=prompt),
                ]
            )
            rewritten = _extract_text(response).strip().strip('"').strip("'")
            if not rewritten or len(rewritten) > 300:
                return RewriteResult(
                    original_query=cleaned,
                    rewritten_query=cleaned,
                    was_rewritten=False,
                    reason="Fallback to original query",
                )
            return RewriteResult(
                original_query=cleaned,
                rewritten_query=rewritten,
                was_rewritten=(rewritten.lower() != cleaned.lower()),
                reason="Rewritten by LLM",
            )
        except Exception as exc:
            msg = str(exc).lower()
            if ("429" in msg or "resource_exhausted" in msg) and attempt == 0:
                time.sleep(delay)
                continue
            return RewriteResult(
                original_query=cleaned,
                rewritten_query=cleaned,
                was_rewritten=False,
                reason=f"Rewrite skipped due to error: {exc}",
            )

    return RewriteResult(
        original_query=cleaned,
        rewritten_query=cleaned,
        was_rewritten=False,
        reason="Rewrite skipped",
    )


def _extract_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, list):
        parts = [
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        ]
        return " ".join(p for p in parts if p)
    return str(content or "")
