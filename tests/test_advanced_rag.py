"""Unit and integration tests for Stage 2 Advanced RAG (BM25, RRF, Reranker, Query Rewrite, RAGAS)."""

from __future__ import annotations

from pathlib import Path
import zlib

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.services.bm25_retriever import bm25_search, invalidate_bm25_cache, tokenize_multilingual
from app.services.evaluator import EvalSampleInput, evaluate_locally, evaluate_with_ragas
from app.services.query_rewriter import rewrite_query
from app.services.rag_pipeline import ask_books_advanced
from app.services.reranker import rerank_passages
from app.services.retriever import RetrievedPassage, reciprocal_rank_fusion, retrieve_advanced_passages
from app.services.vector_store import sync_library


class _MockEmbeddings(Embeddings):
    def _vec(self, text: str) -> list[float]:
        t = text.lower()
        return [
            float(t.count("faqr") + 0.1),
            float(t.count("tawajjah") + 0.1),
            float(t.count("rumi") + 0.1),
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


def test_tokenize_multilingual_handles_english_and_urdu():
    tokens = tokenize_multilingual("Sultan Bahoo teaches فقر and عشق in Abyat.")
    assert "sultan" in tokens
    assert "bahoo" in tokens
    assert "فقر" in tokens
    assert "عشق" in tokens


def test_reciprocal_rank_fusion_merges_and_boosts_shared_chunks():
    p1 = RetrievedPassage("Book A", "a.pdf", 1, "books/a.pdf", "c1", "Faqr teachings", 0.9, {"retrieval_method": "vector"})
    p2 = RetrievedPassage("Book A", "a.pdf", 2, "books/a.pdf", "c2", "Murshid guidance", 0.8, {"retrieval_method": "vector"})
    p3 = RetrievedPassage("Book B", "b.pdf", 3, "books/b.pdf", "c3", "Tawajjah essence", 0.7, {"retrieval_method": "bm25"})
    p2_bm25 = RetrievedPassage("Book A", "a.pdf", 2, "books/a.pdf", "c2", "Murshid guidance", 1.0, {"retrieval_method": "bm25"})

    fused = reciprocal_rank_fusion([[p1, p2], [p2_bm25, p3]], rrf_k=60)
    assert fused[0].chunk_id == "c2"  # Ranked #2 in vector and #1 in BM25 -> highest RRF
    assert fused[0].metadata["retrieval_methods"] == ["bm25", "vector"]
    assert len(fused) == 3


def test_rerank_passages_sorts_by_cross_encoder_score_and_falls_back_cleanly():
    p1 = RetrievedPassage("Book A", "a.pdf", 1, "books/a.pdf", "c1", "General intro", 0.9)
    p2 = RetrievedPassage("Book A", "a.pdf", 5, "books/a.pdf", "c2", "Exact Faqr definition", 0.5)

    reranked = rerank_passages(
        "What is Faqr?",
        [p1, p2],
        top_k=2,
        scorer=lambda pairs: [-1.0, 2.5],
    )
    assert reranked.applied is True
    assert reranked.passages[0].chunk_id == "c2"
    assert reranked.passages[0].score > reranked.passages[1].score

    def _broken_scorer(_pairs):
        raise RuntimeError("offline")

    fallback = rerank_passages("What is Faqr?", [p1, p2], top_k=1, scorer=_broken_scorer)
    assert fallback.applied is False
    assert fallback.passages[0].chunk_id == "c1"


def test_query_rewriter_uses_llm_and_handles_missing_key(monkeypatch):
    fake_llm = GenericFakeChatModel(
        messages=iter([AIMessage(content="Sultan Bahoo Faqr spiritual station Murshid")])
    )
    res = rewrite_query("Explain that more", chat_history=[{"role": "user", "content": "What is Faqr?"}], llm=fake_llm)
    assert res.was_rewritten is True
    assert "Faqr" in res.rewritten_query

    monkeypatch.setenv("GOOGLE_API_KEY", "PASTE_YOUR_GEMINI_API_KEY_HERE")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    fallback = rewrite_query("What is Faqr?", llm=None, enabled=True)
    assert fallback.was_rewritten is False
    assert fallback.rewritten_query == "What is Faqr?"


def test_hybrid_bm25_vector_rerank_and_advanced_rag_end_to_end(tmp_path: Path):
    invalidate_bm25_cache()
    books_dir = tmp_path / "books"
    chroma_dir = tmp_path / "chroma_db"
    books_dir.mkdir()

    _write_text_pdf(books_dir / "book_one.pdf", "Faqr is complete detachment from greed and devotion to Allah.")
    _write_text_pdf(books_dir / "book_two.pdf", "Tawajjah is spiritual attention from the Murshid to the Talib.")

    emb = _MockEmbeddings()
    sync_library(books_dir=books_dir, chroma_db_dir=chroma_dir, embeddings=emb)

    bm25_hits = bm25_search("Tawajjah Murshid", k=2, chroma_db_dir=chroma_dir)
    assert len(bm25_hits) == 1
    assert bm25_hits[0].book_name == "Book Two"

    outcome = retrieve_advanced_passages(
        query="Tawajjah spiritual attention",
        k=2,
        use_hybrid=True,
        use_reranker=True,
        use_query_rewrite=False,
        embeddings=emb,
        rerank_scorer=lambda pairs: [2.0 if "Tawajjah" in txt else -1.0 for _, txt in pairs],
        chroma_db_dir=chroma_dir,
    )
    assert outcome.used_hybrid is True
    assert outcome.used_reranker is True
    assert outcome.passages[0].book_name == "Book Two"

    fake_llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="Tawajjah Sultan Bahoo Murshid Talib"),
                AIMessage(content="Tawajjah is spiritual attention given by the Murshid [Book Two, Page 1]."),
            ]
        )
    )
    adv_res = ask_books_advanced(
        "What is Tawajjah?",
        k=2,
        embeddings=emb,
        llm=fake_llm,
        rerank_scorer=lambda pairs: [2.0 if "Tawajjah" in txt else -1.0 for _, txt in pairs],
        chroma_db_dir=chroma_dir,
    )
    assert adv_res.query_rewritten is True
    assert adv_res.used_hybrid is True
    assert "[Book Two, Page 1]" in adv_res.answer


def test_offline_and_ragas_evaluator_graceful_behavior():
    samples = [
        EvalSampleInput(
            question="What is Faqr?",
            answer="Faqr is sincerity and devotion [Heart Deeper Than Ocean, Page 30].",
            contexts=["Faqr embodies sincerity, loyalty, and spiritual devotion."],
            reference="Faqr is sincerity and spiritual devotion.",
        )
    ]
    offline = evaluate_locally(samples)
    assert offline.local_scores["citation_presence"] == 1.0
    assert offline.local_scores["context_lexical_grounding"] > 0.3

    # Without API key, evaluate_with_ragas falls back cleanly to offline scores.
    res = evaluate_with_ragas(samples, run_ragas=False)
    assert res.ragas_used is False
    assert res.local_scores["reference_term_recall"] > 0.5
