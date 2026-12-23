"""Grounded Retrieval-Augmented Generation (RAG) pipeline using Gemini 2.5 Flash."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from app import config
from app.services.embeddings import MissingAPIKeyError
from app.services.retriever import (
    RetrievedPassage,
    get_book_passages_for_summary,
    retrieve_relevant_passages,
)
from app.utils.helpers import mask_secrets

DetailLevel = Literal["concise", "detailed"]
ResponseLanguage = Literal["auto", "english", "urdu"]

SYSTEM_PROMPT = (
    "You are Sultan Bahoo Books Assistant, a careful scholarly research assistant for a personal PDF book library. "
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
    """Structured answer returned by the RAG pipeline."""

    question: str
    answer: str
    passages: list[RetrievedPassage] = field(default_factory=list)
    model_name: str = config.GEMINI_CHAT_MODEL
    detail_level: DetailLevel = "concise"
    response_language: ResponseLanguage = "auto"
    book_filter: str | None = None
    coverage_note: str | None = None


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
        "Language requirement: Respond in the same language as the user's question (English or Urdu). "
        "If the question is in Urdu script or requests Urdu, reply in clear, natural Urdu (اردو) "
        "while keeping inline source citations in [Book Name, Page X] format."
    )


def build_rag_prompt(
    question: str,
    passages: list[RetrievedPassage],
    detail_level: DetailLevel = "concise",
    response_language: ResponseLanguage = "auto",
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
    return (
        f"Style requirement: {style_instruction}\n"
        f"{lang_instruction}\n\n"
        f"Retrieved Book Context:\n{context_text}\n\n"
        f"---\n\n"
        f"User Question: {question}\n\n"
        f"Grounded Answer:"
    )


def ask_books(
    question: str,
    k: int | None = None,
    book_filter: str | None = None,
    detail_level: DetailLevel = "concise",
    response_language: ResponseLanguage | None = None,
    embeddings: Embeddings | None = None,
    llm: BaseChatModel | None = None,
    chroma_db_dir: Path | None = None,
    collection_name: str | None = None,
) -> RAGResponse:
    """Execute full semantic retrieval + Gemini grounded generation."""
    resolved_lang: ResponseLanguage = (
        response_language
        if response_language in ("auto", "english", "urdu")
        else (
            config.DEFAULT_RESPONSE_LANGUAGE
            if config.DEFAULT_RESPONSE_LANGUAGE in ("auto", "english", "urdu")
            else "auto"
        )
    )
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
    )

    try:
        response = chat_model.invoke(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        )
        answer_text = _extract_text_content(response).strip()
    except MissingAPIKeyError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Gemini generation failed: {mask_secrets(str(exc))}") from exc

    return RAGResponse(
        question=question,
        answer=answer_text,
        passages=passages,
        model_name=getattr(chat_model, "model", config.GEMINI_CHAT_MODEL),
        detail_level=detail_level,
        response_language=resolved_lang,
        book_filter=book_filter,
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
