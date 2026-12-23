"""Tests for API key safety, prompt construction, RAG pipeline, book summary, and Streamlit UI."""

from __future__ import annotations

from pathlib import Path
import zlib

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from app import config
from app.services.embeddings import MissingAPIKeyError, get_embeddings_model
from app.services.rag_pipeline import ask_books, build_rag_prompt, get_chat_model, summarize_book
from app.services.retriever import RetrievedPassage
from app.services.vector_store import sync_library


class _FakeEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.5, 0.2, 0.3] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.5, 0.2, 0.3]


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


def test_missing_or_placeholder_api_key_handled_gracefully(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("GOOGLE_API_KEY", config.API_KEY_PLACEHOLDER)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(config, "EMBEDDING_BACKEND", "gemini")

    assert config.is_api_key_configured() is False
    with pytest.raises(MissingAPIKeyError):
        get_embeddings_model(backend="gemini")
    with pytest.raises(MissingAPIKeyError):
        get_chat_model()

    books_dir = tmp_path / "books"
    books_dir.mkdir()
    _write_text_pdf(books_dir / "sample.pdf", "Test content.")

    sync_res = sync_library(books_dir=books_dir, chroma_db_dir=tmp_path / "chroma")
    assert sync_res.api_key_missing is True
    assert sync_res.pending_books == ["sample.pdf"]


def test_build_rag_prompt_includes_book_and_page_citations():
    passages = [
        RetrievedPassage(
            book_name="Noor Ul Huda",
            file_name="noor-ul-huda.pdf",
            page_number=42,
            source="books/noor-ul-huda.pdf",
            chunk_id="books/noor-ul-huda.pdf:42:0",
            content="Divine guidance illuminates the seeker's heart.",
            score=0.88,
        )
    ]
    concise_prompt = build_rag_prompt("What is divine guidance?", passages, detail_level="concise")
    detailed_prompt = build_rag_prompt("What is divine guidance?", passages, detail_level="detailed")
    urdu_prompt = build_rag_prompt(
        "What is divine guidance?",
        passages,
        detail_level="concise",
        response_language="urdu",
    )

    assert "Book: Noor Ul Huda | Page: 42" in concise_prompt
    assert "concise answer" in concise_prompt
    assert "detailed explanation" in detailed_prompt
    assert "Reply strictly in English when the User Question is written in English" in concise_prompt
    assert "clear, natural Urdu" in urdu_prompt


def test_ask_books_and_summarize_book_with_mocked_llm(tmp_path: Path):
    books_dir = tmp_path / "books"
    chroma_dir = tmp_path / "chroma_db"
    books_dir.mkdir()
    _write_text_pdf(books_dir / "asrar_ul_qadri.pdf", "Asrar Ul Qadri teaches purification of the soul.")

    fake_emb = _FakeEmbeddings()
    sync_library(books_dir=books_dir, chroma_db_dir=chroma_dir, embeddings=fake_emb)

    fake_llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="Purification of the soul is central [Asrar Ul Qadri, Page 1]."),
                AIMessage(content="Summary: The book emphasizes soul purification [Asrar Ul Qadri, Page 1]."),
            ]
        )
    )

    qa_res = ask_books(
        "What does Asrar Ul Qadri teach?",
        k=3,
        embeddings=fake_emb,
        llm=fake_llm,
        chroma_db_dir=chroma_dir,
    )
    assert "Asrar Ul Qadri, Page 1" in qa_res.answer
    assert len(qa_res.passages) == 1
    assert qa_res.passages[0].book_name == "Asrar Ul Qadri"
    assert qa_res.passages[0].page_number == 1

    sum_res = summarize_book(
        "Asrar Ul Qadri",
        llm=fake_llm,
        chroma_db_dir=chroma_dir,
    )
    assert "Summary:" in sum_res.answer
    assert sum_res.coverage_note is not None
    assert "sampled section" in sum_res.coverage_note


def test_streamlit_app_renders_cleanly_without_api_key(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(config, "CONVERSATIONS_DB_PATH", tmp_path / "test_conv.db")
    app_path = Path(__file__).resolve().parent.parent / "app" / "ui" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()

    assert not at.exception
    titles = [t.value for t in at.title]
    assert config.APP_TITLE in titles
