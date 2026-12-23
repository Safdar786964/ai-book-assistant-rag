"""Stage 5 Agentic RAG workflow built with LangGraph and SQLite memory.

Features:
  - Intelligent question classification (`book_qa`, `book_summary`, `book_search`,
    `greeting_or_meta`, `out_of_scope`)
  - Explicit tools for book search, grounded Q&A, and book summarization
  - Conditional routing and automatic query-rewrite retrieval retries
  - Answer-groundedness verification (citation + lexical/optional LLM faithfulness)
  - Persistent SQLite conversation memory via LangGraph `SqliteSaver` + thread store
  - Strict `max_iterations` and `max_retries` bounds to prevent infinite loops
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, TypedDict

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph

from app import config
from app.services.memory import SQLiteConversationMemory, get_langgraph_checkpointer
from app.services.query_rewriter import rewrite_query
from app.services.rag_pipeline import (
    SYSTEM_PROMPT,
    DetailLevel,
    ResponseLanguage,
    _invoke_chat_with_retry,
    build_rag_prompt,
    get_chat_model,
    summarize_book,
)
from app.services.retriever import (
    EmptyVectorStoreError,
    RetrievedPassage,
    analyze_query,
    retrieve_advanced_passages,
)
from app.services.urdu_text import detect_text_language, normalize_urdu_for_search
from app.services.vector_store import get_library_stats

QuestionCategory = Literal[
    "greeting_or_meta",
    "book_summary",
    "book_search",
    "out_of_scope",
    "book_qa",
]


class AgentState(TypedDict, total=False):
    """Typed LangGraph state passed across Agentic RAG nodes."""

    question: str
    effective_query: str
    classification: QuestionCategory
    book_filter: str | None
    detail_level: DetailLevel
    response_language: ResponseLanguage
    k: int
    use_hybrid: bool
    use_reranker: bool
    use_query_rewrite: bool
    use_llm_groundedness: bool
    min_relevance_score: float
    query_rewritten: bool
    chat_history: list[dict[str, Any]]
    passages: list[dict[str, Any]]
    draft_answer: str
    final_answer: str
    coverage_note: str | None
    groundedness_ok: bool
    groundedness_reason: str
    tool_used: str
    retry_count: int
    max_retries: int
    iteration: int
    max_iterations: int
    trace_steps: list[str]
    retrieval_score: float
    query_language: str
    detected_book: str | None


@dataclass
class AgenticRAGResponse:
    """Structured response returned by the LangGraph Agentic RAG workflow."""

    question: str
    answer: str
    passages: list[RetrievedPassage] = field(default_factory=list)
    classification: str = "book_qa"
    tool_used: str = "question_answering"
    groundedness_ok: bool = True
    groundedness_reason: str = ""
    retry_count: int = 0
    iteration: int = 0
    effective_query: str = ""
    trace_steps: list[str] = field(default_factory=list)
    coverage_note: str | None = None
    thread_id: str = "default"
    model_name: str = config.GEMINI_CHAT_MODEL
    query_language: str = "en"
    detected_book: str | None = None


_GREETING_PATTERNS = re.compile(
    r"^(hi|hello|hey|salam|assalam[\w\s\-]*|good\s*(morning|evening|afternoon)|"
    r"who are you|what can you do|which books|list books|help|السلام عليكم|سلام)[\?\!\.\s]*$",
    re.IGNORECASE,
)
_SUMMARY_PATTERNS = re.compile(
    r"\b(summarize|summary|overview|synopsis|main themes of the book)\b|"
    r"(خلاصہ|مختصر تعارف)",
    re.IGNORECASE,
)
_SEARCH_PATTERNS = re.compile(
    r"\b(find passages|search passages|locate pages|which pages mention|show quotes|search for)\b|"
    r"(حوالے تلاش|صفحات بتائیں)",
    re.IGNORECASE,
)
_OUT_OF_SCOPE_PATTERNS = re.compile(
    r"\b(weather|stock market|bitcoin|cryptocurrency|fifa|world cup|python code|"
    r"javascript|recipe|cricket score|election results|quantum computing)\b|"
    r"(اسٹاک مارکیٹ|موسم کا حال|کرکٹ سکور)",
    re.IGNORECASE,
)


def _detect_urdu_script(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text or ""))


def _unavailable_message(language: ResponseLanguage, question: str) -> str:
    use_urdu = language == "urdu" or (language == "auto" and _detect_urdu_script(question))
    if use_urdu:
        return (
            "معذرت، دستیاب کتابوں میں اس سوال کا جواب دینے کے لیے کافی یا متعلقہ معلومات موجود نہیں ہیں۔ "
            "براہِ کرم کتابوں کے روحانی موضوعات، تعلیمات یا ابواب سے متعلق سوال پوچھیں۔"
        )
    return (
        "The indexed books do not provide enough information to answer this question. "
        "Please ask about topics, teachings, or passages covered in your book library."
    )


def classify_question(
    question: str,
    llm: BaseChatModel | None = None,
    use_llm_fallback: bool = False,
) -> QuestionCategory:
    """Classify user intent into greeting/meta, summary, search, out_of_scope, or book_qa."""
    cleaned = (question or "").strip()
    if not cleaned:
        return "out_of_scope"

    if _GREETING_PATTERNS.match(cleaned):
        return "greeting_or_meta"
    if _OUT_OF_SCOPE_PATTERNS.search(cleaned):
        return "out_of_scope"
    if _SUMMARY_PATTERNS.search(cleaned):
        return "book_summary"
    if _SEARCH_PATTERNS.search(cleaned):
        return "book_search"

    if use_llm_fallback and llm is not None:
        prompt = (
            "Classify this user message into exactly one label: "
            "greeting_or_meta, book_summary, book_search, out_of_scope, or book_qa.\n"
            f"Message: {cleaned}\nLabel:"
        )
        try:
            label = _invoke_chat_with_retry(llm, [HumanMessage(content=prompt)], max_retries=0)
            lowered = label.strip().lower()
            for candidate in (
                "greeting_or_meta",
                "book_summary",
                "book_search",
                "out_of_scope",
                "book_qa",
            ):
                if candidate in lowered:
                    return candidate  # type: ignore[return-value]
        except Exception:
            pass

    return "book_qa"


def check_answer_groundedness(
    answer: str,
    passages: list[RetrievedPassage],
    question: str,
    llm: BaseChatModel | None = None,
    use_llm_check: bool = False,
) -> tuple[bool, str]:
    """Verify whether `answer` is grounded in `passages` with citations or overlap."""
    text = (answer or "").strip()
    if not text:
        return False, "Empty answer generated."

    # Explicit grounded refusal is valid.
    lowered = text.lower()
    if (
        "do not provide enough information" in lowered
        or "کافی معلومات موجود نہیں" in text
        or "کافی یا متعلقہ معلومات موجود نہیں" in text
    ):
        return True, "Model properly declined due to insufficient context."

    if not passages:
        return False, "No supporting passages were retrieved."

    has_citation = bool(
        re.search(r"\[[^\]]*(page|صفحہ)\s*\d*[^\]]*\]", text, re.IGNORECASE)
        or any(p.book_name.lower() in lowered for p in passages if p.book_name)
        or bool(re.search(r"\bpage\s+\d+\b", text, re.IGNORECASE))
        or "صفحہ" in text
    )

    # Check lexical overlap in both English and normalized Urdu script.
    context_blob = " ".join(p.content.lower() for p in passages)
    context_urdu = normalize_urdu_for_search(context_blob)
    en_words = set(re.findall(r"[a-zA-Z]{4,}", lowered))
    ur_words = set(re.findall(r"[\u0600-\u06FF]{2,}", normalize_urdu_for_search(text)))
    overlap_count = sum(1 for w in en_words if w in context_blob) + sum(
        1 for w in ur_words if w in context_urdu
    )
    total_terms = len(en_words) + len(ur_words)
    overlap_ratio = overlap_count / max(1, total_terms) if total_terms else 1.0

    if not has_citation and overlap_ratio < 0.18:
        return False, f"Answer lacks citations and has low context overlap ({overlap_ratio:.2f})."

    if use_llm_check and llm is not None:
        context_preview = "\n".join(f"- {p.content[:250]}" for p in passages[:3])
        judge_prompt = (
            "Is the answer supported by the context? Reply ONLY 'GROUNDED' or 'UNGROUNDED'.\n"
            f"Context:\n{context_preview}\n\nQuestion: {question}\nAnswer: {text[:500]}\nVerdict:"
        )
        try:
            verdict = _invoke_chat_with_retry(llm, [HumanMessage(content=judge_prompt)], max_retries=0)
            if "ungrounded" in verdict.lower():
                return False, "LLM faithfulness check flagged unsupported claims."
        except Exception:
            pass

    return True, "Grounded in retrieved passages with source support."


def create_agent_tools(
    embeddings: Embeddings | None = None,
    llm: BaseChatModel | None = None,
    chroma_db_dir: Path | None = None,
    collection_name: str | None = None,
):
    """Build LangChain `@tool` wrappers for book search, Q&A, and summarization."""

    @tool
    def book_search_tool(query: str, book_filter: str = "All Books", k: int = 5) -> str:
        """Search indexed PDF books using Stage 2 hybrid retrieval (BM25 + Vector + RRF)."""
        outcome = retrieve_advanced_passages(
            query=query,
            k=k,
            book_filter=None if book_filter == "All Books" else book_filter,
            use_hybrid=True,
            use_reranker=False,
            use_query_rewrite=False,
            embeddings=embeddings,
            chroma_db_dir=chroma_db_dir,
            collection_name=collection_name,
        )
        if not outcome.passages:
            return "No matching passages found."
        return "\n\n".join(
            f"[{i}] {p.book_name} (Page {p.page_number}): {p.content[:300]}"
            for i, p in enumerate(outcome.passages, start=1)
        )

    @tool
    def question_answering_tool(question: str, book_filter: str = "All Books") -> str:
        """Answer a user question strictly from retrieved book excerpts with page citations."""
        from app.services.rag_pipeline import ask_books_advanced

        res = ask_books_advanced(
            question=question,
            book_filter=None if book_filter == "All Books" else book_filter,
            embeddings=embeddings,
            llm=llm,
            chroma_db_dir=chroma_db_dir,
            collection_name=collection_name,
        )
        return res.answer

    @tool
    def book_summarization_tool(book_name: str) -> str:
        """Summarize a specific indexed book using evenly sampled sections."""
        res = summarize_book(
            book_name=book_name,
            llm=llm,
            chroma_db_dir=chroma_db_dir,
            collection_name=collection_name,
        )
        return f"{res.coverage_note}\n\n{res.answer}"

    return [book_search_tool, question_answering_tool, book_summarization_tool]


def _pick_summary_target(
    question: str,
    book_filter: str | None,
    books_dir: Path | None,
    chroma_db_dir: Path | None,
    collection_name: str | None,
) -> str | None:
    if book_filter and book_filter != "All Books":
        return book_filter

    qa = analyze_query(question)
    if qa.requested_book:
        return qa.requested_book

    stats = get_library_stats(
        books_dir=books_dir,
        chroma_db_dir=chroma_db_dir,
        collection_name=collection_name,
    )
    indexed = [
        b["book_name"]
        for b in stats.books
        if b.get("status") in {"Indexed", "Partial OCR"}
    ]
    if not indexed:
        return None

    lowered_q = question.lower()
    for name in indexed:
        if name.lower() in lowered_q or any(
            part in lowered_q for part in name.lower().split() if len(part) >= 4
        ):
            return name
    return indexed[0]


def run_agentic_rag(
    question: str,
    thread_id: str = "default",
    k: int | None = None,
    book_filter: str | None = None,
    detail_level: DetailLevel = "concise",
    response_language: ResponseLanguage = "auto",
    use_hybrid: bool = True,
    use_reranker: bool = True,
    use_query_rewrite: bool = False,
    use_llm_classifier: bool | None = None,
    use_llm_groundedness: bool | None = None,
    min_relevance_score: float | None = None,
    max_iterations: int | None = None,
    max_retries: int | None = None,
    embeddings: Embeddings | None = None,
    llm: BaseChatModel | None = None,
    rerank_scorer: Any | None = None,
    books_dir: Path | None = None,
    chroma_db_dir: Path | None = None,
    collection_name: str | None = None,
    conversations_db_path: Path | None = None,
    save_to_memory: bool = True,
) -> AgenticRAGResponse:
    """Execute the Stage 5 LangGraph Agentic RAG pipeline with SQLite memory."""
    iter_limit = max_iterations or config.AGENT_MAX_ITERATIONS
    retry_limit = max_retries if max_retries is not None else config.AGENT_MAX_RETRIES
    top_k = k or config.DEFAULT_TOP_K
    enable_rewrite = bool(use_query_rewrite)
    enable_llm_cls = config.AGENT_USE_LLM_CLASSIFIER if use_llm_classifier is None else use_llm_classifier
    enable_llm_ground = (
        config.AGENT_USE_LLM_GROUNDEDNESS
        if use_llm_groundedness is None
        else use_llm_groundedness
    )
    min_rel = config.AGENT_MIN_RELEVANCE_SCORE if min_relevance_score is None else min_relevance_score

    memory = SQLiteConversationMemory(db_path=conversations_db_path)
    raw_history = memory.get_messages(thread_id) if save_to_memory else []
    prior_history = [
        {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
        for m in raw_history
    ]

    # Build LangGraph workflow with dependency injection for testability.
    def classify_node(state: AgentState) -> dict[str, Any]:
        step = state.get("iteration", 0) + 1
        category = classify_question(state["question"], llm=llm, use_llm_fallback=enable_llm_cls)
        qa = analyze_query(
            state["question"],
            chroma_db_dir=chroma_db_dir,
            collection_name=collection_name,
        )
        traces = list(state.get("trace_steps", []))
        book_note = f", requested_book=`{qa.requested_book}`" if qa.requested_book else ""
        traces.append(
            f"[{step}] Classified as `{category}` (query_lang=`{qa.language}`{book_note})"
        )
        return {
            "classification": category,
            "effective_query": state["question"],
            "query_language": qa.language,
            "detected_book": qa.requested_book,
            "iteration": step,
            "trace_steps": traces,
        }

    def meta_node(state: AgentState) -> dict[str, Any]:
        step = state.get("iteration", 0) + 1
        stats = get_library_stats(
            books_dir=books_dir,
            chroma_db_dir=chroma_db_dir,
            collection_name=collection_name,
        )
        indexed_names = [
            b["book_name"] for b in stats.books if b.get("status") in {"Indexed", "Partial OCR"}
        ]
        book_list_str = ", ".join(indexed_names) if indexed_names else "none indexed yet"
        if state.get("response_language") == "urdu" or _detect_urdu_script(state["question"]):
            answer = (
                f"السلام علیکم! میں **{config.APP_TITLE}** ہوں۔ "
                f"اس وقت لائبریری میں {stats.indexed_book_count} کتاب(یں) ({stats.total_chunks} حصے) انڈیکس ہیں: {book_list_str}۔ "
                "آپ اردو یا انگریزی میں کسی بھی کتاب کے بارے میں سوال پوچھ سکتے ہیں۔"
            )
        else:
            answer = (
                f"Hello! I am **{config.APP_TITLE}**. "
                f"Currently {stats.indexed_book_count} book(s) ({stats.total_chunks} chunks) are indexed: {book_list_str}. "
                "Ask me any question in English or Urdu, search for specific passages, or request a book summary."
            )
        traces = list(state.get("trace_steps", []))
        traces.append(f"[{step}] Responded directly for greeting/library overview")
        return {
            "final_answer": answer,
            "tool_used": "library_metadata",
            "groundedness_ok": True,
            "groundedness_reason": "Library metadata response.",
            "iteration": step,
            "trace_steps": traces,
        }

    def summarize_node(state: AgentState) -> dict[str, Any]:
        step = state.get("iteration", 0) + 1
        traces = list(state.get("trace_steps", []))
        target_book = _pick_summary_target(
            state["question"],
            state.get("book_filter"),
            books_dir=books_dir,
            chroma_db_dir=chroma_db_dir,
            collection_name=collection_name,
        )
        if not target_book:
            traces.append(f"[{step}] No indexed book found to summarize")
            return {
                "final_answer": _unavailable_message(
                    state.get("response_language", "auto"), state["question"]
                ),
                "tool_used": "book_summarization",
                "groundedness_ok": True,
                "groundedness_reason": "No indexed books available.",
                "iteration": step,
                "trace_steps": traces,
            }

        res = summarize_book(
            book_name=target_book,
            detail_level=state.get("detail_level", "detailed"),
            response_language=state.get("response_language", "auto"),
            llm=llm,
            chroma_db_dir=chroma_db_dir,
            collection_name=collection_name,
        )
        traces.append(f"[{step}] Tool `book_summarization` summarized '{target_book}'")
        return {
            "final_answer": res.answer,
            "passages": [asdict(p) for p in res.passages],
            "coverage_note": res.coverage_note,
            "tool_used": "book_summarization",
            "groundedness_ok": True,
            "groundedness_reason": "Summarized directly from evenly sampled ChromaDB chunks.",
            "iteration": step,
            "trace_steps": traces,
        }

    def retrieve_node(state: AgentState) -> dict[str, Any]:
        step = state.get("iteration", 0) + 1
        traces = list(state.get("trace_steps", []))
        query = state.get("effective_query") or state["question"]

        effective_used = query
        rewritten_flag = bool(state.get("query_rewritten", False))
        try:
            outcome = retrieve_advanced_passages(
                query=query,
                k=state.get("k", top_k),
                book_filter=state.get("book_filter"),
                use_hybrid=state.get("use_hybrid", True),
                use_reranker=state.get("use_reranker", True),
                use_query_rewrite=bool(state.get("use_query_rewrite", False) and state.get("retry_count", 0) == 0),
                chat_history=state.get("chat_history"),
                embeddings=embeddings,
                llm=llm,
                rerank_scorer=rerank_scorer,
                chroma_db_dir=chroma_db_dir,
                collection_name=collection_name,
            )
            passages = outcome.passages
            effective_used = outcome.effective_query
            rewritten_flag = rewritten_flag or outcome.query_rewritten
        except EmptyVectorStoreError:
            passages = []

        top_score = max((p.score for p in passages), default=0.0)
        lang_summary = ", ".join(
            sorted({str(p.metadata.get("book_language", p.metadata.get("page_language", "?"))) for p in passages})
        ) or "none"
        traces.append(
            f"[{step}] Tool `book_search` retrieved {len(passages)} passage(s) "
            f"(top score={top_score:.2f}, langs=[{lang_summary}], query='{effective_used[:60]}')"
        )
        return {
            "passages": [asdict(p) for p in passages],
            "effective_query": effective_used,
            "query_rewritten": rewritten_flag,
            "retrieval_score": top_score,
            "tool_used": "book_search"
            if state.get("classification") == "book_search"
            else "question_answering",
            "iteration": step,
            "trace_steps": traces,
        }

    def format_search_node(state: AgentState) -> dict[str, Any]:
        step = state.get("iteration", 0) + 1
        traces = list(state.get("trace_steps", []))
        passages = [RetrievedPassage(**p) for p in state.get("passages", [])]
        lines = [f"Found **{len(passages)}** relevant passage(s) across your books:"]
        for idx, p in enumerate(passages, start=1):
            snippet = p.content.strip().replace("\n", " ")[:220]
            lines.append(f"{idx}. **{p.book_name}** (Page {p.page_number}, score {p.score:.2f}): {snippet}...")
        traces.append(f"[{step}] Formatted direct book search results")
        return {
            "final_answer": "\n".join(lines),
            "groundedness_ok": True,
            "groundedness_reason": "Direct passages returned from vector/BM25 search.",
            "iteration": step,
            "trace_steps": traces,
        }

    def rewrite_and_retry_node(state: AgentState) -> dict[str, Any]:
        step = state.get("iteration", 0) + 1
        retries = state.get("retry_count", 0) + 1
        traces = list(state.get("trace_steps", []))

        active_llm = llm
        if active_llm is None:
            try:
                active_llm = get_chat_model(temperature=0.0)
            except Exception:
                active_llm = None

        rw = rewrite_query(
            state["question"],
            chat_history=state.get("chat_history"),
            llm=active_llm,
            enabled=active_llm is not None,
        )
        new_query = rw.rewritten_query
        if not rw.was_rewritten:
            q_lang = state.get("query_language") or detect_text_language(state["question"])
            if q_lang == "ur" or _detect_urdu_script(state["question"]):
                new_query = f"{state['question']} سلطان باہو تعلیمات مرشد کامل فقر"
            else:
                new_query = f"{state['question']} Sultan Bahoo teachings"
        traces.append(f"[{step}] Retrieval retry #{retries} with rewritten query '{new_query[:60]}'")
        return {
            "effective_query": new_query,
            "retry_count": retries,
            "iteration": step,
            "trace_steps": traces,
        }

    def generate_node(state: AgentState) -> dict[str, Any]:
        step = state.get("iteration", 0) + 1
        traces = list(state.get("trace_steps", []))
        chat_model = llm or get_chat_model()
        passages = [RetrievedPassage(**p) for p in state.get("passages", [])]
        prompt = build_rag_prompt(
            question=state["question"],
            passages=passages,
            detail_level=state.get("detail_level", "concise"),
            response_language=state.get("response_language", "auto"),
            chat_history=state.get("chat_history"),
        )
        draft = _invoke_chat_with_retry(
            chat_model,
            [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)],
        )
        traces.append(f"[{step}] Tool `question_answering` drafted grounded response")
        return {
            "draft_answer": draft,
            "tool_used": "question_answering",
            "iteration": step,
            "trace_steps": traces,
        }

    def verify_groundedness_node(state: AgentState) -> dict[str, Any]:
        step = state.get("iteration", 0) + 1
        traces = list(state.get("trace_steps", []))
        passages = [RetrievedPassage(**p) for p in state.get("passages", [])]
        ok, reason = check_answer_groundedness(
            answer=state.get("draft_answer", ""),
            passages=passages,
            question=state["question"],
            llm=llm if enable_llm_ground else None,
            use_llm_check=enable_llm_ground,
        )
        traces.append(f"[{step}] Groundedness check: {'PASS' if ok else 'FAIL'} ({reason})")
        updates: dict[str, Any] = {
            "groundedness_ok": ok,
            "groundedness_reason": reason,
            "iteration": step,
            "trace_steps": traces,
        }
        if ok:
            updates["final_answer"] = state.get("draft_answer", "")
        return updates

    def unavailable_node(state: AgentState) -> dict[str, Any]:
        step = state.get("iteration", 0) + 1
        traces = list(state.get("trace_steps", []))
        msg = _unavailable_message(state.get("response_language", "auto"), state["question"])
        traces.append(f"[{step}] Returned safe unavailable-information response")
        return {
            "final_answer": msg,
            "passages": state.get("passages", []),
            "groundedness_ok": True,
            "groundedness_reason": "Safely declined unavailable/ungrounded query.",
            "iteration": step,
            "trace_steps": traces,
        }

    # Conditional routers
    def route_after_classify(state: AgentState) -> str:
        cat = state.get("classification", "book_qa")
        if cat == "greeting_or_meta":
            return "meta"
        if cat == "out_of_scope":
            return "unavailable"
        if cat == "book_summary":
            return "summarize"
        return "retrieve"

    def route_after_retrieve(state: AgentState) -> str:
        passages = state.get("passages", [])
        top_score = state.get("retrieval_score", 0.0)
        retries = state.get("retry_count", 0)
        max_r = state.get("max_retries", retry_limit)
        iteration = state.get("iteration", 0)
        max_i = state.get("max_iterations", iter_limit)

        needs_retry = (not passages) or (
            top_score < state.get("min_relevance_score", config.AGENT_MIN_RELEVANCE_SCORE)
        )
        if needs_retry and retries < max_r and iteration + 1 < max_i:
            return "retry"
        if not passages:
            return "unavailable"
        if state.get("classification") == "book_search":
            return "format_search"
        return "generate"

    def route_after_groundedness(state: AgentState) -> str:
        if state.get("groundedness_ok"):
            return "done"
        retries = state.get("retry_count", 0)
        max_r = state.get("max_retries", retry_limit)
        iteration = state.get("iteration", 0)
        max_i = state.get("max_iterations", iter_limit)
        if retries < max_r and iteration + 1 < max_i:
            return "retry"
        return "unavailable"

    builder = StateGraph(AgentState)
    builder.add_node("classify", classify_node)
    builder.add_node("meta", meta_node)
    builder.add_node("summarize", summarize_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("format_search", format_search_node)
    builder.add_node("rewrite_retry", rewrite_and_retry_node)
    builder.add_node("generate", generate_node)
    builder.add_node("verify_groundedness", verify_groundedness_node)
    builder.add_node("unavailable", unavailable_node)

    builder.set_entry_point("classify")
    builder.add_conditional_edges(
        "classify",
        route_after_classify,
        {
            "meta": "meta",
            "unavailable": "unavailable",
            "summarize": "summarize",
            "retrieve": "retrieve",
        },
    )
    builder.add_edge("meta", END)
    builder.add_edge("summarize", END)
    builder.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {
            "retry": "rewrite_retry",
            "unavailable": "unavailable",
            "format_search": "format_search",
            "generate": "generate",
        },
    )
    builder.add_edge("format_search", END)
    builder.add_edge("rewrite_retry", "retrieve")
    builder.add_edge("generate", "verify_groundedness")
    builder.add_conditional_edges(
        "verify_groundedness",
        route_after_groundedness,
        {
            "done": END,
            "retry": "rewrite_retry",
            "unavailable": "unavailable",
        },
    )
    builder.add_edge("unavailable", END)

    checkpointer = get_langgraph_checkpointer(conversations_db_path)
    graph = builder.compile(checkpointer=checkpointer)

    initial_state: AgentState = {
        "question": question,
        "effective_query": question,
        "book_filter": book_filter,
        "detail_level": detail_level,
        "response_language": response_language,
        "k": top_k,
        "use_hybrid": use_hybrid,
        "use_reranker": use_reranker,
        "use_query_rewrite": enable_rewrite,
        "use_llm_groundedness": enable_llm_ground,
        "min_relevance_score": min_rel,
        "query_rewritten": False,
        "chat_history": prior_history,
        "passages": [],
        "retry_count": 0,
        "max_retries": retry_limit,
        "iteration": 0,
        "max_iterations": iter_limit,
        "trace_steps": [],
    }

    final_state: AgentState = graph.invoke(
        initial_state,
        config={
            "configurable": {"thread_id": thread_id},
            "recursion_limit": max(10, iter_limit * 3),
        },
    )

    final_answer = final_state.get("final_answer") or _unavailable_message(
        response_language, question
    )
    final_passages = [
        p if isinstance(p, RetrievedPassage) else RetrievedPassage(**p)
        for p in final_state.get("passages", [])
    ]

    if save_to_memory:
        memory.append_message(thread_id=thread_id, role="user", content=question)
        memory.append_message(
            thread_id=thread_id,
            role="assistant",
            content=final_answer,
            passages=final_passages,
            metadata={
                "classification": final_state.get("classification", "book_qa"),
                "tool_used": final_state.get("tool_used", "question_answering"),
                "groundedness_ok": final_state.get("groundedness_ok", True),
                "trace_steps": final_state.get("trace_steps", []),
                "effective_query": final_state.get("effective_query", question),
            },
        )

    return AgenticRAGResponse(
        question=question,
        answer=final_answer,
        passages=final_passages,
        classification=str(final_state.get("classification", "book_qa")),
        tool_used=str(final_state.get("tool_used", "question_answering")),
        groundedness_ok=bool(final_state.get("groundedness_ok", True)),
        groundedness_reason=str(final_state.get("groundedness_reason", "")),
        retry_count=int(final_state.get("retry_count", 0)),
        iteration=int(final_state.get("iteration", 0)),
        effective_query=str(final_state.get("effective_query", question)),
        trace_steps=list(final_state.get("trace_steps", [])),
        coverage_note=final_state.get("coverage_note"),
        thread_id=thread_id,
        model_name=getattr(llm, "model", config.GEMINI_CHAT_MODEL) if llm else config.GEMINI_CHAT_MODEL,
        query_language=str(final_state.get("query_language", "en")),
        detected_book=final_state.get("detected_book"),
    )
