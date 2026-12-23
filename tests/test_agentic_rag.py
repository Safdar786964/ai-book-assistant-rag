"""Unit and integration tests for Stage 5 Agentic RAG (LangGraph, SQLite memory, routing, retries)."""

from __future__ import annotations

from pathlib import Path
import zlib

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.services.agentic_rag import (
    check_answer_groundedness,
    classify_question,
    run_agentic_rag,
)
from app.services.bm25_retriever import invalidate_bm25_cache
from app.services.memory import SQLiteConversationMemory
from app.services.retriever import RetrievedPassage
from app.services.vector_store import sync_library


class _MockEmbeddings(Embeddings):
    def _vec(self, text: str) -> list[float]:
        t = text.lower()
        return [
            float(t.count("faqr") + 0.1),
            float(t.count("murshid") + 0.1),
            float(t.count("ishq") + 0.1),
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def _write_text_pdf(path: Path, text: str) -> None:
    stream_data = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    compressed = zlib.compress(stream_data)
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        (
            f"4 0 obj\n<< /Length {len(compressed)} /Filter /FlateDecode >>\nstream\n".encode("latin-1")
            + compressed
            + b"\nendstream\nendobj\n"
        ),
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    path.write_bytes(bytes(pdf))


def test_question_classification_categories():
    assert classify_question("Hello") == "greeting_or_meta"
    assert classify_question("Summarize Heart Deeper Than Ocean") == "book_summary"
    assert classify_question("Find passages mentioning Tawajjah") == "book_search"
    assert classify_question("What is the weather and bitcoin price today?") == "out_of_scope"
    assert classify_question("What does Sultan Bahoo say about Faqr?") == "book_qa"
    assert classify_question("سلطان باہو کے نزدیک فقر کیا ہے؟") == "book_qa"


def test_sqlite_conversation_memory_persists_across_instances(tmp_path: Path):
    db_path = tmp_path / "conversations.db"
    mem1 = SQLiteConversationMemory(db_path=db_path)
    tid = mem1.create_thread(title="New Chat")

    passage = RetrievedPassage("Book A", "a.pdf", 4, "books/a.pdf", "c1", "Faqr excerpt", 0.85)
    mem1.append_message(tid, "user", "What is Faqr?")
    mem1.append_message(tid, "assistant", "Faqr is detachment [Book A, Page 4].", passages=[passage])

    # Re-open from a fresh instance to verify SQLite persistence.
    mem2 = SQLiteConversationMemory(db_path=db_path)
    threads = mem2.list_threads()
    assert len(threads) == 1
    assert threads[0]["title"].startswith("What is Faqr?")
    assert threads[0]["message_count"] == 2

    loaded_msgs = mem2.get_messages(tid)
    assert len(loaded_msgs) == 2
    assert loaded_msgs[1]["passages"][0].book_name == "Book A"
    assert loaded_msgs[1]["passages"][0].page_number == 4


def test_groundedness_checker_validates_citations_and_rejects_ungrounded():
    passages = [
        RetrievedPassage("Book A", "a.pdf", 12, "books/a.pdf", "c1", "Faqr is spiritual detachment and love.", 0.9)
    ]
    ok, _ = check_answer_groundedness("Faqr is spiritual detachment [Book A, Page 12].", passages, "What is Faqr?")
    assert ok is True

    bad_ok, _ = check_answer_groundedness(
        "Mars rovers explore craters using nuclear batteries.",
        passages,
        "What is Faqr?",
    )
    assert bad_ok is False


def test_agentic_rag_routing_memory_out_of_scope_and_iteration_limit(tmp_path: Path):
    invalidate_bm25_cache()
    books_dir = tmp_path / "books"
    chroma_dir = tmp_path / "chroma_db"
    conv_db = tmp_path / "conversations.db"
    books_dir.mkdir()

    _write_text_pdf(
        books_dir / "sultan_guide.pdf",
        "Faqr is complete detachment from worldly greed and Murshid guides the Talib with Ishq.",
    )
    emb = _MockEmbeddings()
    sync_library(books_dir=books_dir, chroma_db_dir=chroma_dir, embeddings=emb)

    # 1. Greeting / meta route (zero LLM calls).
    greet_res = run_agentic_rag(
        "Hello",
        thread_id="t1",
        embeddings=emb,
        books_dir=books_dir,
        chroma_db_dir=chroma_dir,
        conversations_db_path=conv_db,
    )
    assert greet_res.classification == "greeting_or_meta"
    assert greet_res.tool_used == "library_metadata"

    # 2. Out-of-scope question in English and Urdu.
    oos_en = run_agentic_rag(
        "What is the latest stock market and bitcoin price?",
        thread_id="t1",
        embeddings=emb,
        books_dir=books_dir,
        chroma_db_dir=chroma_dir,
        conversations_db_path=conv_db,
    )
    assert oos_en.classification == "out_of_scope"
    assert "do not provide enough information" in oos_en.answer

    oos_ur = run_agentic_rag(
        "اسٹاک مارکیٹ اور کرکٹ سکور بتائیں",
        thread_id="t1",
        embeddings=emb,
        books_dir=books_dir,
        chroma_db_dir=chroma_dir,
        conversations_db_path=conv_db,
    )
    assert oos_ur.classification == "out_of_scope"
    assert "معلومات موجود نہیں" in oos_ur.answer

    # 3. Book search tool route.
    search_res = run_agentic_rag(
        "Find passages mentioning Murshid",
        thread_id="t1",
        embeddings=emb,
        use_reranker=False,
        books_dir=books_dir,
        chroma_db_dir=chroma_dir,
        conversations_db_path=conv_db,
    )
    assert search_res.classification == "book_search"
    assert search_res.tool_used == "book_search"
    assert "Sultan Guide" in search_res.answer

    # 4. Book QA + groundedness check + SQLite memory persistence.
    qa_llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="Faqr is detachment from greed and Murshid guides with Ishq [Sultan Guide, Page 1]."),
            ]
        )
    )
    qa_res = run_agentic_rag(
        "What is Faqr?",
        thread_id="t1",
        embeddings=emb,
        llm=qa_llm,
        use_reranker=False,
        books_dir=books_dir,
        chroma_db_dir=chroma_dir,
        conversations_db_path=conv_db,
    )
    assert qa_res.classification == "book_qa"
    assert qa_res.tool_used == "question_answering"
    assert qa_res.groundedness_ok is True
    assert qa_res.iteration <= 6

    # 5. Summary tool route.
    sum_llm = GenericFakeChatModel(
        messages=iter([AIMessage(content="Summary of Sultan Guide [Sultan Guide, Page 1].")])
    )
    sum_res = run_agentic_rag(
        "Summarize Sultan Guide",
        thread_id="t1",
        embeddings=emb,
        llm=sum_llm,
        books_dir=books_dir,
        chroma_db_dir=chroma_dir,
        conversations_db_path=conv_db,
    )
    assert sum_res.classification == "book_summary"
    assert sum_res.tool_used == "book_summarization"

    # 6. Verify retry + bounded iterations when draft answer is ungrounded.
    ungrounded_llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="Totally unrelated hallucination about spaceships."),
                AIMessage(content="Sultan Bahoo Faqr"),  # rewrite query
                AIMessage(content="Another hallucination about submarines."),
            ]
        )
    )
    retry_res = run_agentic_rag(
        "Explain Faqr",
        thread_id="t_retry",
        embeddings=emb,
        llm=ungrounded_llm,
        use_reranker=False,
        max_retries=1,
        max_iterations=10,
        books_dir=books_dir,
        chroma_db_dir=chroma_dir,
        conversations_db_path=conv_db,
    )
    assert retry_res.retry_count == 1
    assert "do not provide enough information" in retry_res.answer
    assert retry_res.iteration <= 10
