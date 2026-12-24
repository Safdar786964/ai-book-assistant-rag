"""Books Assistant RAG System – Stage 2 (Advanced) & Stage 5 (Agentic) Streamlit UI."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# Ensure project root is importable when launched via `streamlit run app/ui/streamlit_app.py`.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app import config
from app.services.agentic_rag import AgenticRAGResponse, run_agentic_rag
from app.services.embeddings import MissingAPIKeyError
from app.services.evaluator import EvalSampleInput, EvaluationSummary, evaluate_with_ragas
from app.services.memory import SQLiteConversationMemory
from app.services.ocr_service import detect_ocr_capabilities
from app.services.pdf_loader import load_books_library
from app.services.rag_pipeline import RAGResponse, ask_books, ask_books_advanced, summarize_book
from app.services.retriever import EmptyVectorStoreError, RetrievedPassage
from app.services.text_splitter import split_book_documents
from app.services.vector_store import SyncResult, get_library_stats, sync_library
from app.utils.helpers import format_file_size, mask_secrets, sanitize_filename

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon=":material/menu_book:",
    layout="wide",
    initial_sidebar_state="expanded",
)

SUGGESTED_QUESTIONS: dict[str, str] = {
    ":material/translate: مرشدِ کامل کی پہچان (نور الہدیٰ)": "نور الہدیٰ کے مطابق مرشدِ کامل کی کیا پہچان ہے؟",
    ":material/auto_stories: Teachings on Faqr (EN)": "What does Sultan Bahoo say about Faqr and a Faqeer?",
    ":material/translate: فقر اور فقیر (اردو)": "سلطان باہو کے نزدیک فقر اور فقیر کی کیا اہمیت ہے؟",
    ":material/search: Find Tawajjah passages": "Find passages mentioning Tawajjah and Arif",
    ":material/translate: ذکر اور فکر (اردو)": "سلطان باہو کے ابیات میں ذکر اور فکر کا کیا کردار بیان کیا گیا ہے؟",
}


@st.cache_resource(show_spinner=False)
def _get_memory(db_path_str: str) -> SQLiteConversationMemory:
    return SQLiteConversationMemory(Path(db_path_str))


@st.cache_resource(show_spinner=False)
def _cached_ocr_capabilities() -> dict[str, bool]:
    return detect_ocr_capabilities()


@st.cache_data(ttl=15, show_spinner=False)
def _cached_library_stats(books_dir_str: str, chroma_dir_str: str):
    return get_library_stats(books_dir=Path(books_dir_str), chroma_db_dir=Path(chroma_dir_str))


def _init_session_state(memory: SQLiteConversationMemory) -> None:
    threads = memory.list_threads()
    if not threads:
        default_tid = memory.create_thread(title="Default Session", thread_id="default")
    else:
        default_tid = threads[0]["thread_id"]

    st.session_state.setdefault("active_thread_id", default_tid)
    st.session_state.setdefault("last_sync", None)
    st.session_state.setdefault("offline_inspection", None)
    st.session_state.setdefault("detail_followup_prompt", None)
    st.session_state.setdefault("summary_result", None)
    st.session_state.setdefault("eval_result", None)


def _render_sources(passages: list[RetrievedPassage], expanded: bool = False) -> None:
    if not passages:
        return
    with st.expander(
        f"Source references ({len(passages)} passage(s))",
        expanded=expanded,
        icon=":material/format_quote:",
    ):
        for idx, passage in enumerate(passages, start=1):
            with st.container(border=True):
                header_row = st.container(horizontal=True, horizontal_alignment="distribute")
                with header_row:
                    st.markdown(f"**[{idx}] {passage.book_name}**")
                    methods = passage.metadata.get("retrieval_methods") or (
                        [passage.metadata["retrieval_method"]]
                        if passage.metadata.get("retrieval_method")
                        else []
                    )
                    method_label = "+".join(methods) if methods else "vector"
                    lang_code = passage.metadata.get("book_language") or passage.metadata.get("page_language") or "en"
                    lang_label = {"ur": "Urdu", "en": "English", "mixed": "Mixed"}.get(str(lang_code), str(lang_code))
                    st.markdown(
                        f":blue-badge[Page {passage.page_number}] "
                        f":green-badge[Score {passage.score:.2f}] "
                        f":orange-badge[{lang_label}] "
                        f":gray-badge[{method_label}]"
                    )
                score_parts: list[str] = []
                if passage.metadata.get("vector_score") is not None:
                    score_parts.append(f"Vector: {float(passage.metadata['vector_score']):.3f}")
                if passage.metadata.get("raw_bm25_score") is not None:
                    score_parts.append(f"BM25: {float(passage.metadata['raw_bm25_score']):.3f}")
                if passage.metadata.get("rrf_score") is not None:
                    score_parts.append(f"RRF: {float(passage.metadata['rrf_score']):.4f}")
                if passage.metadata.get("rerank_score") is not None:
                    score_parts.append(f"Rerank: {float(passage.metadata['rerank_score']):.3f}")
                excerpt = passage.content.strip()
                if len(excerpt) > 650:
                    excerpt = excerpt[:650].rstrip() + "..."
                st.write(excerpt)
                caption_extra = f" | {' | '.join(score_parts)}" if score_parts else ""
                st.caption(f"Source file: `{passage.source or passage.file_name}`{caption_extra}")


def _render_agent_trace(msg: dict[str, Any]) -> None:
    trace_steps = msg.get("trace_steps") or []
    effective_query = msg.get("effective_query")
    classification = msg.get("classification")
    tool_used = msg.get("tool_used")
    groundedness_ok = msg.get("groundedness_ok")

    if not trace_steps and not effective_query:
        return

    with st.expander(
        "Agent reasoning & retrieval trace",
        expanded=False,
        icon=":material/account_tree:",
    ):
        badges: list[str] = []
        if classification:
            badges.append(f":blue-badge[Intent: {classification}]")
        if tool_used:
            badges.append(f":green-badge[Tool: {tool_used}]")
        if groundedness_ok is not None:
            color = "green" if groundedness_ok else "orange"
            label = "Grounded" if groundedness_ok else "Needs review"
            badges.append(f":{color}-badge[{label}]")
        if badges:
            st.markdown(" ".join(badges))
        if effective_query and effective_query != msg.get("question"):
            st.caption(f"Rewritten search query: `{effective_query}`")
        for line in trace_steps:
            st.caption(line)


def _handle_question(
    prompt: str,
    memory: SQLiteConversationMemory,
    thread_id: str,
    rag_mode: str,
    k: int,
    book_filter: str,
    detail_level: str,
    response_language: str,
    use_hybrid: bool,
    use_reranker: bool,
    use_query_rewrite: bool,
    max_iterations: int,
    max_retries: int = config.AGENT_MAX_RETRIES,
    min_relevance_score: float = config.AGENT_MIN_RELEVANCE_SCORE,
    use_llm_groundedness: bool = config.AGENT_USE_LLM_GROUNDEDNESS,
) -> None:
    with st.chat_message("user"):
        st.write(prompt)

    lang_key = response_language.lower()
    if lang_key not in ("auto", "english", "urdu"):
        lang_key = "auto"

    detail_key = "detailed" if detail_level == "Detailed" else "concise"
    scope = None if book_filter == "All Books" else book_filter
    prior_history = memory.get_messages(thread_id)

    with st.chat_message("assistant", avatar=":material/menu_book:"):
        try:
            with st.spinner("Retrieving context and crafting grounded response..."):
                if rag_mode == "Agentic":
                    agent_res: AgenticRAGResponse = run_agentic_rag(
                        question=prompt,
                        thread_id=thread_id,
                        k=k,
                        book_filter=scope,
                        detail_level=detail_key,  # type: ignore[arg-type]
                        response_language=lang_key,  # type: ignore[arg-type]
                        use_hybrid=use_hybrid,
                        use_reranker=use_reranker,
                        use_query_rewrite=use_query_rewrite,
                        use_llm_groundedness=use_llm_groundedness,
                        min_relevance_score=min_relevance_score,
                        max_iterations=max_iterations,
                        max_retries=max_retries,
                        conversations_db_path=config.CONVERSATIONS_DB_PATH,
                        save_to_memory=True,
                    )
                    answer_text = agent_res.answer
                    passages = agent_res.passages
                    meta: dict[str, Any] = {
                        "question": prompt,
                        "detail_level": detail_level,
                        "classification": agent_res.classification,
                        "tool_used": agent_res.tool_used,
                        "groundedness_ok": agent_res.groundedness_ok,
                        "trace_steps": agent_res.trace_steps,
                        "effective_query": agent_res.effective_query,
                    }
                else:
                    if rag_mode == "Advanced":
                        rag_res: RAGResponse = ask_books_advanced(
                            question=prompt,
                            k=k,
                            book_filter=scope,
                            detail_level=detail_key,  # type: ignore[arg-type]
                            response_language=lang_key,  # type: ignore[arg-type]
                            use_hybrid=use_hybrid,
                            use_reranker=use_reranker,
                            use_query_rewrite=use_query_rewrite,
                            chat_history=prior_history,
                        )
                        traces = [
                            f"[1] Query rewrite: {'applied' if rag_res.query_rewritten else 'kept original'}",
                            f"[2] Hybrid BM25+Vector RRF: {'yes' if rag_res.used_hybrid else 'no'}",
                            f"[3] CrossEncoder reranker: {rag_res.reranker_note}",
                        ]
                    else:
                        rag_res = ask_books(
                            question=prompt,
                            k=k,
                            book_filter=scope,
                            detail_level=detail_key,  # type: ignore[arg-type]
                            response_language=lang_key,  # type: ignore[arg-type]
                            chat_history=prior_history,
                        )
                        traces = []

                    answer_text = rag_res.answer
                    passages = rag_res.passages
                    meta = {
                        "question": prompt,
                        "detail_level": detail_level,
                        "effective_query": rag_res.effective_query,
                        "trace_steps": traces,
                    }
                    memory.append_message(thread_id=thread_id, role="user", content=prompt)
                    memory.append_message(
                        thread_id=thread_id,
                        role="assistant",
                        content=answer_text,
                        passages=passages,
                        metadata=meta,
                    )

            st.write(answer_text)
            _render_agent_trace(meta)
            _render_sources(passages, expanded=False)
        except MissingAPIKeyError as exc:
            msg = str(exc)
            st.warning(msg, icon=":material/key:")
            memory.append_message(thread_id=thread_id, role="user", content=prompt)
            memory.append_message(thread_id=thread_id, role="assistant", content=msg)
        except EmptyVectorStoreError as exc:
            msg = str(exc)
            st.info(msg, icon=":material/database:")
            memory.append_message(thread_id=thread_id, role="user", content=prompt)
            memory.append_message(thread_id=thread_id, role="assistant", content=msg)
        except Exception as exc:
            msg = f"Unable to generate answer: {mask_secrets(str(exc))}"
            st.error(msg, icon=":material/error:")
            memory.append_message(thread_id=thread_id, role="user", content=prompt)
            memory.append_message(thread_id=thread_id, role="assistant", content=msg)


def _run_sync(rebuild: bool = False, chunk_size: int | None = None, chunk_overlap: int | None = None) -> None:
    label = "Rebuilding vector database..." if rebuild else "Syncing book library with ChromaDB..."
    with st.status(label, expanded=True) as status_box:
        sync_res: SyncResult = sync_library(
            rebuild=rebuild,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        st.session_state.last_sync = sync_res
        _cached_library_stats.clear()
        if sync_res.api_key_missing:
            status_box.update(label="API key required to embed pending books", state="error")
            st.warning(sync_res.status_message, icon=":material/key:")
        elif sync_res.failed_books:
            status_box.update(label="Sync completed with quota or file warnings", state="complete")
            st.write(sync_res.status_message)
        else:
            status_box.update(label="Library sync complete", state="complete")
            st.write(sync_res.status_message)


def main() -> None:
    memory = _get_memory(str(config.CONVERSATIONS_DB_PATH))
    _init_session_state(memory)

    stats = _cached_library_stats(str(config.BOOKS_DIR), str(config.CHROMA_DB_DIR))
    indexed_book_names = sorted(
        {
            row["book_name"]
            for row in stats.books
            if row["status"] in {"Indexed", "Partial OCR", "Partial Index"}
        }
    )
    book_options = ["All Books", *indexed_book_names]

    # -----------------------------------------------------------------------
    # Sidebar
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.markdown(f"### :material/menu_book: {config.APP_TITLE}")
        st.caption(config.APP_SUBTITLE)

        with st.container(border=True):
            sb_col1, sb_col2 = st.columns(2)
            sb_col1.metric("Indexed books", stats.indexed_book_count)
            sb_col2.metric("Vector chunks", stats.total_chunks)

            if stats.api_key_configured:
                st.badge("Gemini API connected", icon=":material/check_circle:", color="green")
            else:
                st.badge("Gemini API key missing", icon=":material/key:", color="orange")

            mode_label = (
                "Cloud lightweight (BM25 + RRF + Gemini)"
                if (config.IS_CLOUD_ENV or not config.local_embeddings_available())
                else f"{stats.embed_backend} (`{stats.embed_model}`)"
            )
            st.caption(f"Retrieval: {mode_label}")
            ocr_caps = _cached_ocr_capabilities()
            ocr_ready = [k for k in ("pymupdf", "easyocr", "tesseract") if ocr_caps.get(k)]
            st.caption(f"OCR tools: {', '.join(ocr_ready) if ocr_ready else 'none (cloud mode)'}")

            if stats.embedding_model_changed:
                st.warning("Embedding model changed — click Rebuild database.", icon=":material/sync_problem:")
            elif stats.has_unindexed_changes:
                st.caption(f"{stats.pending_book_count} book(s) pending index sync")
            elif stats.indexed_book_count > 0:
                st.caption("Library index is up to date")
            else:
                st.caption("Sync books to build your searchable index")

        # Conversation Memory (SQLite)
        st.subheader("Conversations (SQLite)")
        if "pending_thread_id" in st.session_state:
            st.session_state.active_thread_id = st.session_state.pop("pending_thread_id")

        threads = memory.list_threads()
        thread_labels = {
            t["thread_id"]: f"{t['title']} ({t['message_count']} msgs)"
            for t in threads
        }
        thread_ids = list(thread_labels.keys())
        if st.session_state.active_thread_id not in thread_ids and thread_ids:
            st.session_state.active_thread_id = thread_ids[0]

        conv_cols = st.columns([3, 2])
        with conv_cols[0]:
            selected_tid = st.selectbox(
                "Active thread",
                options=thread_ids,
                format_func=lambda tid: thread_labels.get(tid, tid),
                key="active_thread_id",
                label_visibility="collapsed",
            )
        with conv_cols[1]:
            if st.button("New", icon=":material/add_comment:", width="stretch"):
                new_tid = memory.create_thread(title="New Chat")
                st.session_state["pending_thread_id"] = new_tid
                st.rerun()

        st.subheader("Search & answer settings")
        rag_mode = st.segmented_control(
            "RAG pipeline mode",
            options=["Agentic", "Advanced", "Standard"],
            default="Agentic",
            key="rag_pipeline_mode",
            help="Agentic (LangGraph router + tools + memory), Advanced (BM25+Vector RRF + rerank), Standard (vector only).",
        )
        if not rag_mode:
            rag_mode = "Agentic"

        selected_book = st.selectbox(
            "Search scope",
            options=book_options,
            key="selected_book_scope",
        )
        detail_mode = st.segmented_control(
            "Answer style",
            options=["Concise", "Detailed"],
            default="Concise",
            key="detail_style",
        )
        if not detail_mode:
            detail_mode = "Concise"

        answer_language = st.segmented_control(
            "Answer language",
            options=["Auto", "English", "Urdu"],
            default="Auto",
            key="answer_language",
            help="Auto replies in English or Urdu matching your question.",
        )
        if not answer_language:
            answer_language = "Auto"

        top_k = st.slider(
            "Retrieved passages (top-k)",
            min_value=2,
            max_value=12,
            value=config.DEFAULT_TOP_K,
            key="top_k_slider",
        )

        with st.expander("Advanced & agent settings", icon=":material/psychology:"):
            use_hybrid = st.toggle(
                "Hybrid search (BM25 + Vector RRF)",
                value=config.ENABLE_HYBRID_SEARCH,
            )
            use_reranker = st.toggle(
                "Local CrossEncoder reranking",
                value=config.ENABLE_RERANKER,
            )
            use_query_rewrite = st.toggle(
                "LLM query rewriting",
                value=config.ENABLE_QUERY_REWRITE,
                help="Uses a Gemini call to rewrite follow-ups and ambiguous queries cleanly.",
            )
            use_llm_groundedness = st.toggle(
                "LLM groundedness verification",
                value=config.AGENT_USE_LLM_GROUNDEDNESS,
                help="Runs an extra Gemini faithfulness check in addition to citation/lexical verification.",
            )
            max_retries = st.slider(
                "Max retrieval retries",
                min_value=0,
                max_value=3,
                value=config.AGENT_MAX_RETRIES,
            )
            min_relevance_score = st.slider(
                "Min relevance threshold",
                min_value=0.0,
                max_value=0.8,
                value=float(config.AGENT_MIN_RELEVANCE_SCORE),
                step=0.05,
            )
            max_iterations = st.slider(
                "Max agent iterations",
                min_value=4,
                max_value=15,
                value=config.AGENT_MAX_ITERATIONS,
            )

        with st.expander("Chunking settings", icon=":material/tune:"):
            chunk_size = st.number_input(
                "Chunk size",
                min_value=300,
                max_value=3000,
                value=config.CHUNK_SIZE,
                step=100,
            )
            chunk_overlap = st.number_input(
                "Chunk overlap",
                min_value=0,
                max_value=500,
                value=config.CHUNK_OVERLAP,
                step=50,
            )

        with st.expander("Laptop CPU & OCR limits", icon=":material/memory:"):
            cpu_threads = st.slider(
                "Max CPU threads",
                min_value=1,
                max_value=8,
                value=min(config.CPU_THREADS, 8),
                help="Caps Torch/BLAS threads so your laptop stays responsive.",
            )
            embed_batch_sz = st.slider(
                "Embedding batch size",
                min_value=2,
                max_value=32,
                value=min(max(config.EMBED_BATCH_SIZE, 2), 32),
                step=2,
            )
            ocr_pages_cap = st.number_input(
                "New OCR pages per book sync (0 = cache only)",
                min_value=0,
                max_value=50,
                value=max(0, min(config.OCR_MAX_NEW_PAGES, 50)),
                step=5,
            )
            if int(cpu_threads) != config.CPU_THREADS:
                config.CPU_THREADS = int(cpu_threads)
                config.apply_cpu_resource_limits(threads=config.CPU_THREADS, apply_torch=False)
            config.EMBED_BATCH_SIZE = int(embed_batch_sz)
            config.OCR_MAX_NEW_PAGES = int(ocr_pages_cap)

        st.subheader("Library sync")
        if config.IS_CLOUD_ENV and stats.discovered_pdf_count == 0:
            st.caption("Pre-indexed cloud database loaded. Upload digital PDFs to add more.")
        if st.button("Sync / index books", icon=":material/sync:", width="stretch", type="primary"):
            _run_sync(rebuild=False, chunk_size=int(chunk_size), chunk_overlap=int(chunk_overlap))
            st.rerun()

        rebuild_disabled = config.IS_CLOUD_ENV and stats.discovered_pdf_count == 0
        if st.button(
            "Rebuild database",
            icon=":material/refresh:",
            width="stretch",
            disabled=rebuild_disabled,
            help="Disabled in cloud mode when local PDFs are excluded." if rebuild_disabled else None,
        ):
            _run_sync(rebuild=True, chunk_size=int(chunk_size), chunk_overlap=int(chunk_overlap))
            st.rerun()

    # -----------------------------------------------------------------------
    # Hero Header & KPI Dashboard
    # -----------------------------------------------------------------------
    with st.container(border=True):
        hero_top = st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center")
        with hero_top:
            st.title(config.APP_TITLE)
            st.markdown(
                f":blue-badge[:material/auto_awesome: {config.GEMINI_CHAT_MODEL}] "
                ":green-badge[:material/translate: English & Urdu] "
                f":orange-badge[:material/account_tree: {rag_mode} RAG]"
            )
        st.caption(config.APP_SUBTITLE)

    if not stats.api_key_configured:
        st.info(
            "To enable Gemini embeddings (`gemini-embedding-001`) and answers "
            f"(`{config.GEMINI_CHAT_MODEL}`), open `.env` in the project root, replace "
            "`PASTE_YOUR_GEMINI_API_KEY_HERE` with your Google Gemini API key, and click "
            "**Sync / index books** in the sidebar.",
            icon=":material/key:",
        )

    kpi_cols = st.columns(4)
    with kpi_cols[0].container(border=True):
        st.metric("PDF books in library", stats.discovered_pdf_count)
        st.caption("Located in `books/`")
    with kpi_cols[1].container(border=True):
        st.metric("Books indexed", stats.indexed_book_count)
        st.caption(f"{stats.pending_book_count} pending sync")
    with kpi_cols[2].container(border=True):
        st.metric("Indexed pages", stats.total_pages)
        st.caption("Text-extracted pages")
    with kpi_cols[3].container(border=True):
        st.metric("Vector chunks", stats.total_chunks)
        st.caption("Stored in ChromaDB")

    if st.session_state.last_sync is not None:
        last_sync: SyncResult = st.session_state.last_sync
        if last_sync.ocr_required_books:
            st.warning(
                "OCR required for scanned/image-only PDF(s): "
                + ", ".join(last_sync.ocr_required_books),
                icon=":material/document_scanner:",
            )
        if last_sync.failed_books:
            details = "; ".join(f"{name}: {err}" for name, err in last_sync.failed_books)
            st.error(f"Sync notices: {details}", icon=":material/error:")

    # -----------------------------------------------------------------------
    # Main Tabs
    # -----------------------------------------------------------------------
    tab_chat, tab_library, tab_summary, tab_eval = st.tabs(
        [
            ":material/chat: Chat with books",
            ":material/library_books: Book library & upload",
            ":material/summarize: Book summarizer",
            ":material/analytics: Evaluation (RAGAS)",
        ]
    )

    active_messages = memory.get_messages(selected_tid)

    with tab_chat:
        with st.container(border=True):
            header_row = st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center")
            with header_row:
                st.markdown(
                    f":blue-badge[:material/book: {selected_book}] "
                    f":green-badge[:material/translate: {answer_language}] "
                    f":orange-badge[:material/short_text: {detail_mode}] "
                    f":gray-badge[{rag_mode} | Top-{top_k}]"
                )
                if st.button("Clear chat", icon=":material/delete_sweep:"):
                    memory.clear_thread_messages(selected_tid)
                    st.session_state.detail_followup_prompt = None
                    st.rerun()

        if not active_messages:
            with st.container(border=True):
                st.subheader("Ask your books in English or Urdu")
                st.caption(
                    "Powered by Hybrid BM25 + ChromaDB RRF search, local CrossEncoder reranking, "
                    "LangGraph agentic routing, and persistent SQLite conversation memory."
                )
                selected_pill = st.pills(
                    "Suggested questions",
                    options=list(SUGGESTED_QUESTIONS.keys()),
                    label_visibility="collapsed",
                )
                if selected_pill:
                    _handle_question(
                        SUGGESTED_QUESTIONS[selected_pill],
                        memory=memory,
                        thread_id=selected_tid,
                        rag_mode=rag_mode,
                        k=top_k,
                        book_filter=selected_book,
                        detail_level=detail_mode,
                        response_language=answer_language,
                        use_hybrid=use_hybrid,
                        use_reranker=use_reranker,
                        use_query_rewrite=use_query_rewrite,
                        max_iterations=max_iterations,
                        max_retries=max_retries,
                        min_relevance_score=min_relevance_score,
                        use_llm_groundedness=use_llm_groundedness,
                    )
                    st.rerun()

        for idx, msg in enumerate(active_messages):
            avatar = ":material/menu_book:" if msg["role"] == "assistant" else None
            with st.chat_message(msg["role"], avatar=avatar):
                st.write(msg["content"])
                if msg["role"] == "assistant":
                    _render_agent_trace(msg)
                passages = msg.get("passages") or []
                if passages:
                    _render_sources(passages, expanded=False)
                if (
                    msg["role"] == "assistant"
                    and msg.get("detail_level") == "Concise"
                    and msg.get("question")
                ):
                    if st.button(
                        "Explain in more detail",
                        key=f"detail_btn_{selected_tid}_{idx}",
                        icon=":material/unfold_more:",
                    ):
                        st.session_state.detail_followup_prompt = msg["question"]
                        st.rerun()

        if st.session_state.detail_followup_prompt:
            followup = st.session_state.detail_followup_prompt
            st.session_state.detail_followup_prompt = None
            _handle_question(
                followup,
                memory=memory,
                thread_id=selected_tid,
                rag_mode=rag_mode,
                k=max(top_k, 8),
                book_filter=selected_book,
                detail_level="Detailed",
                response_language=answer_language,
                use_hybrid=use_hybrid,
                use_reranker=use_reranker,
                use_query_rewrite=use_query_rewrite,
                max_iterations=max_iterations,
                max_retries=max_retries,
                min_relevance_score=min_relevance_score,
                use_llm_groundedness=use_llm_groundedness,
            )
            st.rerun()

        user_prompt = st.chat_input(
            "Ask a question in English or Urdu (اردو میں سوال پوچھیں)...",
            submit_mode="disable",
        )
        if user_prompt:
            _handle_question(
                user_prompt,
                memory=memory,
                thread_id=selected_tid,
                rag_mode=rag_mode,
                k=top_k,
                book_filter=selected_book,
                detail_level=detail_mode,
                response_language=answer_language,
                use_hybrid=use_hybrid,
                use_reranker=use_reranker,
                use_query_rewrite=use_query_rewrite,
                max_iterations=max_iterations,
                max_retries=max_retries,
                min_relevance_score=min_relevance_score,
                use_llm_groundedness=use_llm_groundedness,
            )

    with tab_library:
        with st.container(border=True):
            st.subheader("Upload PDF books")
            st.caption("Uploaded files are saved securely inside `books/` and synced incrementally.")
            uploaded_files = st.file_uploader(
                "Upload one or more PDF books into your library",
                type=["pdf"],
                accept_multiple_files=True,
            )
            if uploaded_files and st.button(
                "Save uploaded PDF(s) & sync index",
                icon=":material/upload_file:",
                type="primary",
            ):
                config.BOOKS_DIR.mkdir(parents=True, exist_ok=True)
                saved_names: list[str] = []
                for up_file in uploaded_files:
                    safe_name = sanitize_filename(up_file.name)
                    dest = config.BOOKS_DIR / safe_name
                    dest.write_bytes(up_file.getbuffer())
                    saved_names.append(safe_name)
                st.success(f"Saved {len(saved_names)} PDF(s) to `books/`: {', '.join(saved_names)}")
                _run_sync(rebuild=False, chunk_size=int(chunk_size), chunk_overlap=int(chunk_overlap))
                st.rerun()

        lib_header = st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center")
        with lib_header:
            st.subheader("Library inventory")
            if st.button("Run offline PDF & chunk check", icon=":material/fact_check:"):
                with st.spinner("Scanning and extracting PDFs locally (no API key needed)..."):
                    report = load_books_library(config.BOOKS_DIR, ocr_max_pages=0)
                    split_preview = split_book_documents(
                        report.all_documents,
                        chunk_size=int(chunk_size),
                        chunk_overlap=int(chunk_overlap),
                    )
                    st.session_state.offline_inspection = (report, split_preview)

        if st.session_state.offline_inspection is not None:
            report, split_preview = st.session_state.offline_inspection
            with st.container(border=True):
                st.markdown("**Offline PDF & chunking summary**")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Extractable books", report.succeeded_count)
                c2.metric("OCR required", report.ocr_required_count)
                c3.metric("Duplicates skipped", report.duplicate_count)
                c4.metric("Generated chunks", split_preview.total_chunks)
                if report.failed_count > 0:
                    st.warning(f"{report.failed_count} book(s) failed extraction.")

        if stats.books:
            st.space("small")
            table_rows = [
                {
                    "Book title": b["book_name"],
                    "Language": {"ur": "Urdu", "en": "English", "mixed": "Mixed"}.get(
                        str(b.get("book_language", "en")), str(b.get("book_language", "en"))
                    ),
                    "Quality": round(float(b.get("quality_score", 0.0)), 2),
                    "Extraction": b.get("extraction_method", "-"),
                    "Pages": b["pages"],
                    "Chunks": b["chunks"],
                    "Size": format_file_size(b["size_bytes"]) if b["size_bytes"] else "-",
                    "Status": b["status"],
                }
                for b in stats.books
            ]
            st.dataframe(
                pd.DataFrame(table_rows),
                width="stretch",
                hide_index=True,
                column_config={
                    "Book title": st.column_config.TextColumn("Book title", width=190),
                    "Language": st.column_config.TextColumn("Language", width=80),
                    "Quality": st.column_config.NumberColumn("Quality", format="%.2f", width=70),
                    "Extraction": st.column_config.TextColumn("Extraction", width=120),
                    "Pages": st.column_config.NumberColumn("Pages", width=65),
                    "Chunks": st.column_config.NumberColumn("Chunks", width=70),
                    "Size": st.column_config.TextColumn("Size", width=75),
                    "Status": st.column_config.TextColumn("Status", width=130),
                },
            )
        else:
            st.info("No PDF books found in `books/`. Upload a PDF above to get started.")

    with tab_summary:
        with st.container(border=True):
            st.subheader("Summarize a book")
            if not indexed_book_names:
                st.caption(
                    "Index at least one book first (via **Sync / index books** in the sidebar) to generate a summary."
                )
            else:
                summary_book = st.selectbox(
                    "Choose a book to summarize",
                    options=indexed_book_names,
                    key="summary_book_select",
                )
                summary_cols = st.columns(2)
                summary_samples = summary_cols[0].slider(
                    "Sampled sections across the book",
                    min_value=6,
                    max_value=20,
                    value=12,
                )
                summary_detail = summary_cols[1].segmented_control(
                    "Summary depth",
                    options=["Concise", "Detailed"],
                    default="Detailed",
                    key="summary_depth",
                )
                if st.button("Generate book summary", icon=":material/summarize:", type="primary"):
                    try:
                        with st.spinner(f"Sampling sections from '{summary_book}' and summarizing..."):
                            lang_key = answer_language.lower()
                            if lang_key not in ("auto", "english", "urdu"):
                                lang_key = "auto"
                            st.session_state.summary_result = summarize_book(
                                book_name=summary_book,
                                max_chunks=summary_samples,
                                detail_level="detailed" if summary_detail == "Detailed" else "concise",
                                response_language=lang_key,  # type: ignore[arg-type]
                            )
                    except MissingAPIKeyError as exc:
                        st.warning(str(exc), icon=":material/key:")
                    except Exception as exc:
                        st.error(f"Failed to summarize book: {mask_secrets(str(exc))}")

        if st.session_state.summary_result is not None:
            res: RAGResponse = st.session_state.summary_result
            if res.coverage_note:
                st.caption(res.coverage_note)
            with st.container(border=True):
                st.markdown(res.answer)
            _render_sources(res.passages, expanded=False)

    with tab_eval:
        with st.container(border=True):
            st.subheader("RAG quality evaluation (RAGAS & offline checks)")
            st.caption(
                "Evaluate retrieval precision, citation presence, and answer faithfulness. "
                "Offline checks use zero API calls; enabling RAGAS runs LLM-based Faithfulness, "
                "Answer Relevancy, and Context Precision."
            )
            eval_preset = st.selectbox(
                "Preset multilingual evaluation queries",
                options=[
                    "نور الہدیٰ کے مطابق مرشدِ کامل کی کیا پہچان ہے؟",
                    "What does Sultan Bahoo say about Faqr?",
                    "What does Noor ul Huda say about the perfect spiritual guide (Murshid-e-Kamil)?",
                    "سلطان باہو کے نزدیک ذکرِ الٰہی اور تصورِ اسمِ اللہ ذات کی کیا فضیلت ہے؟",
                ],
                key="eval_preset_select",
            )
            eval_question = st.text_input(
                "Test question",
                value=eval_preset,
            )
            eval_reference = st.text_input(
                "Optional expected reference answer",
                value="Faqr embodies sincerity, love (Ishq), and spiritual devotion.",
            )
            eval_use_ragas = st.toggle(
                "Run RAGAS LLM metrics (uses Gemini API calls)",
                value=False,
            )
            if st.button("Run evaluation", icon=":material/analytics:", type="primary"):
                try:
                    with st.spinner("Running RAG pipeline and computing evaluation metrics..."):
                        if rag_mode == "Agentic":
                            run_res = run_agentic_rag(
                                question=eval_question,
                                k=top_k,
                                book_filter=None if selected_book == "All Books" else selected_book,
                                use_hybrid=use_hybrid,
                                use_reranker=use_reranker,
                                use_query_rewrite=use_query_rewrite,
                                use_llm_groundedness=use_llm_groundedness,
                                min_relevance_score=min_relevance_score,
                                max_iterations=max_iterations,
                                max_retries=max_retries,
                                save_to_memory=False,
                            )
                        elif rag_mode == "Advanced":
                            run_res = ask_books_advanced(
                                question=eval_question,
                                k=top_k,
                                book_filter=None if selected_book == "All Books" else selected_book,
                                use_hybrid=use_hybrid,
                                use_reranker=use_reranker,
                                use_query_rewrite=use_query_rewrite,
                            )
                        else:
                            run_res = ask_books(
                                question=eval_question,
                                k=top_k,
                                book_filter=None if selected_book == "All Books" else selected_book,
                            )

                        sample = EvalSampleInput(
                            question=eval_question,
                            answer=run_res.answer,
                            contexts=[p.content for p in run_res.passages],
                            reference=eval_reference,
                        )
                        eval_summary: EvaluationSummary = evaluate_with_ragas(
                            [sample],
                            run_ragas=eval_use_ragas,
                        )
                        st.session_state.eval_result = (run_res, eval_summary)
                except MissingAPIKeyError as exc:
                    st.warning(str(exc), icon=":material/key:")
                except Exception as exc:
                    st.error(f"Evaluation failed: {mask_secrets(str(exc))}")

        if st.session_state.eval_result is not None:
            run_res, eval_summary = st.session_state.eval_result
            st.caption(eval_summary.note)
            if eval_summary.local_scores:
                cols = st.columns(len(eval_summary.local_scores))
                for col, (metric_name, val) in zip(cols, eval_summary.local_scores.items()):
                    col.metric(metric_name.replace("_", " ").title(), f"{val:.2f}")
            if eval_summary.ragas_scores:
                rcols = st.columns(len(eval_summary.ragas_scores))
                for col, (metric_name, val) in zip(rcols, eval_summary.ragas_scores.items()):
                    col.metric(f"RAGAS: {metric_name}", f"{val:.2f}")
            with st.container(border=True):
                st.markdown("**Generated Answer Evaluated**")
                st.write(run_res.answer)
            if run_res.passages:
                st.markdown("**Retrieval & Reranking Diagnostics**")
                diag_rows = [
                    {
                        "Rank": i,
                        "Book": p.book_name,
                        "Lang": p.metadata.get("book_language", p.metadata.get("page_language", "?")),
                        "Page": p.page_number,
                        "Score": round(float(p.score), 3),
                        "Vector": round(float(p.metadata["vector_score"]), 3) if p.metadata.get("vector_score") is not None else None,
                        "BM25": round(float(p.metadata["raw_bm25_score"]), 3) if p.metadata.get("raw_bm25_score") is not None else None,
                        "RRF": round(float(p.metadata["rrf_score"]), 4) if p.metadata.get("rrf_score") is not None else None,
                        "Rerank": round(float(p.metadata["rerank_score"]), 3) if p.metadata.get("rerank_score") is not None else None,
                        "Methods": "+".join(p.metadata.get("retrieval_methods") or []),
                        "Snippet": p.content.strip().replace("\n", " ")[:120],
                    }
                    for i, p in enumerate(run_res.passages, start=1)
                ]
                st.dataframe(pd.DataFrame(diag_rows), width="stretch", hide_index=True)
            _render_sources(run_res.passages, expanded=False)


if __name__ == "__main__":
    main()
