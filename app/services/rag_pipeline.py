"""Grounded Retrieval-Augmented Generation (RAG) pipeline using Gemini 2.5 Flash."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from app import config
from app.services.embeddings import MissingAPIKeyError
from app.services.retriever import (
    RetrievalOutcome,
    RetrievedPassage,
    get_book_passages_for_summary,
    retrieve_advanced_passages,
    retrieve_relevant_passages,
)
from app.utils.helpers import mask_secrets

DetailLevel = Literal["concise", "detailed"]
ResponseLanguage = Literal["auto", "english", "urdu"]

SYSTEM_PROMPT = (
    "You are Books Assistant RAG System, a careful scholarly research assistant for a personal PDF book library. "
    "Answer questions using ONLY the retrieved book excerpts provided in the context. "
    "You support both English and Urdu (اردو), including cross-lingual retrieval when the context is in English "
    "and the user's question is in Urdu (or vice versa). "
    "Rules:\n"
    "1. Never invent facts, quotes, or page numbers not present in the context.\n"
    "2. If the provided excerpts do not contain enough information, state clearly: "
    "'The indexed books do not provide enough information to answer this question.' "
    "(or in Urdu: 'دستیاب کتابوں میں اس سوال کا جواب دینے کے لیے کافی معلومات موجود نہیں ہیں۔').\n"
    "3. Always cite supporting sources inline using [Book Name, Page X].\n"
    "4. When multiple books contribute relevant ideas, synthesize across them and cite each book."
)


@dataclass
class RAGResponse:
    """Structured answer returned by Standard, Advanced, and Agentic RAG pipelines."""

    question: str
    answer: str
    passages: list[RetrievedPassage] = field(default_factory=list)
    model_name: str = config.GEMINI_CHAT_MODEL
    detail_level: DetailLevel = "concise"
    response_language: ResponseLanguage = "auto"
    book_filter: str | None = None
    coverage_note: str | None = None
    effective_query: str | None = None
    query_rewritten: bool = False
    used_hybrid: bool = False
    used_reranker: bool = False
    reranker_note: str = ""


def get_chat_model(
    model: str | None = None,
    temperature: float | None = None,
    api_key: str | None = None,
) -> BaseChatModel:
    """Return a configured `ChatGoogleGenerativeAI` (`gemini-2.5-flash`)."""
    resolved_key = (api_key if api_key is not None else config.get_google_api_key()).strip()
    if not resolved_key or resolved_key == config.API_KEY_PLACEHOLDER:
        raise MissingAPIKeyError()

    return ChatGoogleGenerativeAI(
        model=model or config.GEMINI_CHAT_MODEL,
        temperature=config.GEMINI_TEMPERATURE if temperature is None else temperature,
        api_key=resolved_key,
    )


def format_context_blocks(passages: list[RetrievedPassage]) -> str:
    """Format retrieved passages into numbered, cited context blocks."""
    if not passages:
        return "No relevant passages were retrieved."
    blocks: list[str] = []
    for idx, passage in enumerate(passages, start=1):
        blocks.append(
            f"[{idx}] Book: {passage.book_name} | Page: {passage.page_number} | "
            f"File: {passage.file_name}\n{passage.content}"
        )
    return "\n\n---\n\n".join(blocks)


def _language_instruction(response_language: ResponseLanguage) -> str:
    if response_language == "urdu":
        return (
            "Language requirement: Respond in clear, natural Urdu (اردو), even if the retrieved "
            "excerpts are in English. Keep inline source citations in [Book Name, Page X] format."
        )
    if response_language == "english":
        return (
            "Language requirement: Respond in clear English, even if the question is written in another "
            "language. Keep inline source citations in [Book Name, Page X] format."
        )
    return (
        "Language requirement: Reply strictly in English when the User Question is written in "
        "English/Latin letters (unless the user explicitly requests Urdu), even if some retrieved "
        "book excerpts contain Urdu or Persian text. Reply in clear, natural Urdu (اردو) when "
        "the User Question is written in Urdu script or explicitly requests Urdu. "
        "Always keep inline source citations in [Book Name, Page X] format."
    )


def build_rag_prompt(
    question: str,
    passages: list[RetrievedPassage],
    detail_level: DetailLevel = "concise",
    response_language: ResponseLanguage = "auto",
    chat_history: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Construct the grounded prompt sent to Gemini."""
    style_instruction = (
        "Provide a clear, concise answer (3-6 sentences or bullet points) with inline citations like [Book Name, Page X]."
        if detail_level == "concise"
        else (
            "Provide a thorough, well-structured detailed explanation with supporting arguments, "
            "nuances across the retrieved passages, and inline citations like [Book Name, Page X]."
        )
    )
    lang_instruction = _language_instruction(response_language)
    context_text = format_context_blocks(passages)

    history_section = ""
    if chat_history:
        turns: list[str] = []
        for msg in list(chat_history)[-4:]:
            role = str(msg.get("role", "user")).capitalize()
            content = str(msg.get("content", "")).strip()
            if content:
                turns.append(f"{role}: {content[:300]}")
        if turns:
            history_section = "Recent Conversation Context:\n" + "\n".join(turns) + "\n\n"

    return (
        f"Style requirement: {style_instruction}\n"
        f"{lang_instruction}\n\n"
        f"{history_section}"
        f"Retrieved Book Context:\n{context_text}\n\n"
        f"---\n\n"
        f"User Question: {question}\n\n"
        f"Grounded Answer:"
    )


def _invoke_chat_with_retry(
    chat_model: BaseChatModel,
    messages: list[Any],
    max_retries: int = 2,
) -> str:
    """Invoke Gemini chat model with transient 429 rate-limit retries."""
    delay = 8
    for attempt in range(max_retries + 1):
        try:
            response = chat_model.invoke(messages)
            return _extract_text_content(response).strip()
        except MissingAPIKeyError:
            raise
        except Exception as exc:
            msg = str(exc).lower()
            is_rate_limit = "429" in msg or "resource_exhausted" in msg or "quota" in msg
            if is_rate_limit and attempt < max_retries:
                time.sleep(delay)
                delay *= 2
                continue
            raise RuntimeError(f"Gemini generation failed: {mask_secrets(str(exc))}") from exc
    return ""


def _resolve_language(response_language: ResponseLanguage | None) -> ResponseLanguage:
    if response_language in ("auto", "english", "urdu"):
        return response_language
    if config.DEFAULT_RESPONSE_LANGUAGE in ("auto", "english", "urdu"):
        return config.DEFAULT_RESPONSE_LANGUAGE  # type: ignore[return-value]
    return "auto"


def ask_books(
    question: str,
    k: int | None = None,
    book_filter: str | None = None,
    detail_level: DetailLevel = "concise",
    response_language: ResponseLanguage | None = None,
    chat_history: Sequence[dict[str, Any]] | None = None,
    embeddings: Embeddings | None = None,
    llm: BaseChatModel | None = None,
    chroma_db_dir: Path | None = None,
    collection_name: str | None = None,
) -> RAGResponse:
    """Execute standard semantic retrieval + Gemini grounded generation."""
    resolved_lang = _resolve_language(response_language)
    passages = retrieve_relevant_passages(
        query=question,
        k=k,
        book_filter=book_filter,
        embeddings=embeddings,
        chroma_db_dir=chroma_db_dir,
        collection_name=collection_name,
    )

    chat_model = llm or get_chat_model()
    user_prompt = build_rag_prompt(
        question,
        passages,
        detail_level=detail_level,
        response_language=resolved_lang,
        chat_history=chat_history,
    )
    answer_text = _invoke_chat_with_retry(
        chat_model,
        [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_prompt)],
    )

    return RAGResponse(
        question=question,
        answer=answer_text,
        passages=passages,
        model_name=getattr(chat_model, "model", config.GEMINI_CHAT_MODEL),
        detail_level=detail_level,
        response_language=resolved_lang,
        book_filter=book_filter,
        effective_query=question,
    )


def ask_books_advanced(
    question: str,
    k: int | None = None,
    candidate_k: int | None = None,
    book_filter: str | None = None,
    detail_level: DetailLevel = "concise",
    response_language: ResponseLanguage | None = None,
    use_hybrid: bool = True,
    use_reranker: bool = True,
    use_query_rewrite: bool = True,
    chat_history: Sequence[dict[str, Any]] | None = None,
    embeddings: Embeddings | None = None,
    llm: BaseChatModel | None = None,
    rerank_scorer: Any | None = None,
    chroma_db_dir: Path | None = None,
    collection_name: str | None = None,
) -> RAGResponse:
    """Stage 2 Advanced RAG: Query Rewrite -> Hybrid (Vector+BM25+RRF) -> Rerank -> Gemini."""
    resolved_lang = _resolve_language(response_language)
    chat_model = llm or get_chat_model()

    retrieval: RetrievalOutcome = retrieve_advanced_passages(
        query=question,
        k=k,
        candidate_k=candidate_k,
        book_filter=book_filter,
        use_hybrid=use_hybrid,
        use_reranker=use_reranker,
        use_query_rewrite=use_query_rewrite,
        chat_history=list(chat_history) if chat_history else None,
        embeddings=embeddings,
        llm=chat_model,
        rerank_scorer=rerank_scorer,
        chroma_db_dir=chroma_db_dir,
        collection_name=collection_name,
    )

    user_prompt = build_rag_prompt(
        question,
        retrieval.passages,
        detail_level=detail_level,
        response_language=resolved_lang,
        chat_history=chat_history,
    )
    answer_text = _invoke_chat_with_retry(
        chat_model,
        [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_prompt)],
    )

    return RAGResponse(
        question=question,
        answer=answer_text,
        passages=retrieval.passages,
        model_name=getattr(chat_model, "model", config.GEMINI_CHAT_MODEL),
        detail_level=detail_level,
        response_language=resolved_lang,
        book_filter=book_filter,
        effective_query=retrieval.effective_query,
        query_rewritten=retrieval.query_rewritten,
        used_hybrid=retrieval.used_hybrid,
        used_reranker=retrieval.used_reranker,
        reranker_note=retrieval.reranker_note,
    )


def summarize_book(
    book_name: str,
    max_chunks: int = 12,
    detail_level: DetailLevel = "detailed",
    response_language: ResponseLanguage = "auto",
    llm: BaseChatModel | None = None,
    chroma_db_dir: Path | None = None,
    collection_name: str | None = None,
) -> RAGResponse:
    """Summarize a selected book from evenly sampled ChromaDB chunks with coverage disclosure."""
    passages, total_chunks = get_book_passages_for_summary(
        book_name=book_name,
        max_chunks=max_chunks,
        chroma_db_dir=chroma_db_dir,
        collection_name=collection_name,
    )

    coverage_note = (
        f"Note: This summary was generated from {len(passages)} sampled section(s) "
        f"out of {total_chunks} total indexed chunk(s) in '{book_name}'. "
        "For large books, some intermediate sections may not be represented."
    )

    chat_model = llm or get_chat_model()
    context_text = format_context_blocks(passages)
    lang_instruction = _language_instruction(
        "english" if response_language == "auto" else response_language
    )
    summary_prompt = (
        f"Summarize the main themes, structure, and key teachings of '{book_name}' based ONLY on "
        f"these sampled excerpts distributed across the book. Cite page numbers like [{book_name}, Page X]. "
        f"Do not extrapolate beyond the excerpts.\n"
        f"{lang_instruction}\n\n"
        f"Sampled Excerpts:\n{context_text}\n\n"
        f"Structured Summary:"
    )

    try:
        response = chat_model.invoke(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=summary_prompt),
            ]
        )
        answer_text = _extract_text_content(response).strip()
    except MissingAPIKeyError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Book summarization failed: {mask_secrets(str(exc))}") from exc

    return RAGResponse(
        question=f"Summarize '{book_name}'",
        answer=answer_text,
        passages=passages,
        model_name=getattr(chat_model, "model", config.GEMINI_CHAT_MODEL),
        detail_level=detail_level,
        response_language=response_language,
        book_filter=book_name,
        coverage_note=coverage_note,
    )


def _extract_text_content(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, list):
        parts = [
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        ]
        return "\n".join(p for p in parts if p)
    return str(content or "")
