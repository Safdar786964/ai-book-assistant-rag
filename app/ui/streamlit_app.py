"""Sultan Bahoo Books Assistant – Bilingual RAG Web Interface (Streamlit)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure project root is importable when launched via `streamlit run app/ui/streamlit_app.py`.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app import config
from app.services.embeddings import MissingAPIKeyError
from app.services.pdf_loader import load_books_library
from app.services.rag_pipeline import RAGResponse, ask_books, summarize_book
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
    ":material/auto_stories: Teachings on Faqr (EN)": "What does Sultan Bahoo say about Faqr and a Faqeer?",
    ":material/translate: فقر اور فقیر (اردو)": "سلطان باہو کے نزدیک فقر اور فقیر کی کیا اہمیت ہے؟",
    ":material/school: Murshid & Mureed (EN)": "What is the relationship between a Murshid and a Mureed or Talib?",
    ":material/translate: ذکر اور فکر (اردو)": "سلطان باہو کے ابیات میں ذکر اور فکر کا کیا کردار بیان کیا گیا ہے؟",
    ":material/translate: عشق اور ایمان (اردو)": "عشق اور ایمان کے بارے میں سلطان باہو نے اپنے ابیات میں کیا فرمایا ہے؟",
}


def _init_session_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_sync", None)
    st.session_state.setdefault("offline_inspection", None)
    st.session_state.setdefault("detail_followup_prompt", None)
    st.session_state.setdefault("summary_result", None)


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
                    st.markdown(
                        f":blue-badge[Page {passage.page_number}] "
                        f":green-badge[Score {passage.score:.2f}]"
                    )
                excerpt = passage.content.strip()
                if len(excerpt) > 650:
                    excerpt = excerpt[:650].rstrip() + "..."
                st.write(excerpt)
                st.caption(f"Source file: `{passage.source or passage.file_name}`")


def _handle_question(
    prompt: str,
    k: int,
    book_filter: str,
    detail_level: str,
    response_language: str = "Auto",
) -> None:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    lang_key = response_language.lower()
    if lang_key not in ("auto", "english", "urdu"):
        lang_key = "auto"

    with st.chat_message("assistant", avatar=":material/menu_book:"):
        try:
            with st.spinner("Searching your books and crafting a grounded response..."):
                response: RAGResponse = ask_books(
                    question=prompt,
                    k=k,
                    book_filter=None if book_filter == "All Books" else book_filter,
                    detail_level="detailed" if detail_level == "Detailed" else "concise",
                    response_language=lang_key,  # type: ignore[arg-type]
                )
            st.write(response.answer)
            _render_sources(response.passages, expanded=False)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": response.answer,
                    "passages": response.passages,
                    "question": prompt,
                    "detail_level": detail_level,
                }
            )
        except MissingAPIKeyError as exc:
            msg = str(exc)
            st.warning(msg, icon=":material/key:")
            st.session_state.messages.append({"role": "assistant", "content": msg, "passages": []})
        except EmptyVectorStoreError as exc:
            msg = str(exc)
            st.info(msg, icon=":material/database:")
            st.session_state.messages.append({"role": "assistant", "content": msg, "passages": []})
        except Exception as exc:
            msg = f"Unable to generate answer: {mask_secrets(str(exc))}"
            st.error(msg, icon=":material/error:")
            st.session_state.messages.append({"role": "assistant", "content": msg, "passages": []})


def _run_sync(rebuild: bool = False, chunk_size: int | None = None, chunk_overlap: int | None = None) -> None:
    label = "Rebuilding vector database..." if rebuild else "Syncing book library with ChromaDB..."
    with st.status(label, expanded=True) as status_box:
        sync_res: SyncResult = sync_library(
            rebuild=rebuild,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        st.session_state.last_sync = sync_res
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
    _init_session_state()

    stats = get_library_stats()
    indexed_book_names = sorted(
        {
            row["book_name"]
            for row in stats.books
            if row["status"] in {"Indexed", "Partial OCR"}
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

            if stats.has_unindexed_changes:
                st.caption(f"{stats.pending_book_count} book(s) pending index sync")
            elif stats.indexed_book_count > 0:
                st.caption("Library index is up to date")
            else:
                st.caption("Sync books to build your searchable index")

        st.subheader("Search & answer settings")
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

        st.subheader("Library sync")
        if st.button("Sync / index books", icon=":material/sync:", width="stretch", type="primary"):
            _run_sync(rebuild=False, chunk_size=int(chunk_size), chunk_overlap=int(chunk_overlap))
            st.rerun()

        if st.button("Rebuild database", icon=":material/refresh:", width="stretch"):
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
                ":green-badge[:material/translate: English & Urdu]"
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
    tab_chat, tab_library, tab_summary = st.tabs(
        [
            ":material/chat: Chat with books",
            ":material/library_books: Book library & upload",
            ":material/summarize: Book summarizer",
        ]
    )

    with tab_chat:
        with st.container(border=True):
            header_row = st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center")
            with header_row:
                st.markdown(
                    f":blue-badge[:material/book: {selected_book}] "
                    f":green-badge[:material/translate: {answer_language}] "
                    f":orange-badge[:material/short_text: {detail_mode}] "
                    f":gray-badge[Top-{top_k}]"
                )
                if st.button("Clear chat", icon=":material/delete_sweep:"):
                    st.session_state.messages = []
                    st.session_state.detail_followup_prompt = None
                    st.rerun()

        if not st.session_state.messages:
            with st.container(border=True):
                st.subheader("Ask your books in English or Urdu")
                st.caption(
                    "Answers are strictly grounded in retrieved passages with page numbers and expandable quotes. "
                    "Select a starter prompt below or type your own question:"
                )
                selected_pill = st.pills(
                    "Suggested questions",
                    options=list(SUGGESTED_QUESTIONS.keys()),
                    label_visibility="collapsed",
                )
                if selected_pill:
                    _handle_question(
                        SUGGESTED_QUESTIONS[selected_pill],
                        k=top_k,
                        book_filter=selected_book,
                        detail_level=detail_mode,
                        response_language=answer_language,
                    )
                    st.rerun()

        for idx, msg in enumerate(st.session_state.messages):
            avatar = ":material/menu_book:" if msg["role"] == "assistant" else None
            with st.chat_message(msg["role"], avatar=avatar):
                st.write(msg["content"])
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
                        key=f"detail_btn_{idx}",
                        icon=":material/unfold_more:",
                    ):
                        st.session_state.detail_followup_prompt = msg["question"]
                        st.rerun()

        if st.session_state.detail_followup_prompt:
            followup = st.session_state.detail_followup_prompt
            st.session_state.detail_followup_prompt = None
            _handle_question(
                followup,
                k=max(top_k, 8),
                book_filter=selected_book,
                detail_level="Detailed",
                response_language=answer_language,
            )
            st.rerun()

        user_prompt = st.chat_input(
            "Ask a question in English or Urdu (اردو میں سوال پوچھیں)...",
            submit_mode="disable",
        )
        if user_prompt:
            _handle_question(
                user_prompt,
                k=top_k,
                book_filter=selected_book,
                detail_level=detail_mode,
                response_language=answer_language,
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
                    report = load_books_library(config.BOOKS_DIR)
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
                    "File name": b["file_name"],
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
                    "Book title": st.column_config.TextColumn("Book title", width=200),
                    "File name": st.column_config.TextColumn("File name", width=200),
                    "Pages": st.column_config.NumberColumn("Pages", width=65),
                    "Chunks": st.column_config.NumberColumn("Chunks", width=70),
                    "Size": st.column_config.TextColumn("Size", width=80),
                    "Status": st.column_config.TextColumn("Status", width=135),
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


if __name__ == "__main__":
    main()
