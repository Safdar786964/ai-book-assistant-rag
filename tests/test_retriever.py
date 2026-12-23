"""Tests for persistent ChromaDB storage, incremental sync, duplicate detection, and retrieval."""

from __future__ import annotations

from pathlib import Path
import zlib

from langchain_core.embeddings import Embeddings

from app.services.retriever import retrieve_relevant_passages
from app.services.vector_store import get_library_stats, sync_library


class _KeywordFakeEmbeddings(Embeddings):
    """Deterministic 4-D embeddings for offline ChromaDB unit tests (no API calls)."""

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        return [
            float(lowered.count("faqr") + 0.1),
            float(lowered.count("rumi") + 0.1),
            float(lowered.count("agriculture") + 0.1),
            float((len(lowered) % 10) * 0.05 + 0.1),
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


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


def test_sync_library_incremental_duplicate_modify_and_delete(tmp_path: Path):
    books_dir = tmp_path / "books"
    chroma_dir = tmp_path / "chroma_db"
    books_dir.mkdir()

    _write_text_pdf(books_dir / "book_a.pdf", "Faqr faqr spiritual station of Sultan Bahoo.")
    _write_text_pdf(books_dir / "book_a_dup.pdf", "Faqr faqr spiritual station of Sultan Bahoo.")
    _write_text_pdf(books_dir / "book_b.pdf", "Rumi rumi poetry and divine love.")

    fake_emb = _KeywordFakeEmbeddings()

    # Initial sync: indexes 2 unique books, skips 1 duplicate.
    sync1 = sync_library(books_dir=books_dir, chroma_db_dir=chroma_dir, embeddings=fake_emb)
    assert sorted(sync1.added_books) == ["book_a.pdf", "book_b.pdf"]
    assert len(sync1.duplicate_books) == 1
    assert sync1.total_chunks == 2

    # Second sync with no changes: skips unchanged books cleanly.
    sync2 = sync_library(books_dir=books_dir, chroma_db_dir=chroma_dir, embeddings=fake_emb)
    assert sync2.added_books == []
    assert sync2.updated_books == []
    assert sorted(sync2.skipped_unchanged) == ["book_a.pdf", "book_b.pdf"]
    assert sync2.total_chunks == 2

    # Retrieve across all books and filtered to Book A.
    all_hits = retrieve_relevant_passages(
        "faqr",
        k=2,
        embeddings=fake_emb,
        chroma_db_dir=chroma_dir,
    )
    assert len(all_hits) == 2
    assert all_hits[0].book_name == "Book A"
    assert all_hits[0].page_number == 1

    filtered_hits = retrieve_relevant_passages(
        "divine love",
        k=5,
        book_filter="Book B",
        embeddings=fake_emb,
        chroma_db_dir=chroma_dir,
    )
    assert len(filtered_hits) == 1
    assert filtered_hits[0].book_name == "Book B"

    # Modify Book A and delete Book B (also remove duplicate copy so total chunks becomes 1).
    _write_text_pdf(books_dir / "book_a.pdf", "Updated faqr teachings in Book A.")
    (books_dir / "book_a_dup.pdf").unlink()
    (books_dir / "book_b.pdf").unlink()

    sync3 = sync_library(books_dir=books_dir, chroma_db_dir=chroma_dir, embeddings=fake_emb)
    assert sync3.updated_books == ["book_a.pdf"]
    assert sync3.removed_books == ["book_b.pdf"]
    assert sync3.total_chunks == 1

    stats = get_library_stats(books_dir=books_dir, chroma_db_dir=chroma_dir)
    assert stats.indexed_book_count == 1
    assert stats.total_chunks == 1
