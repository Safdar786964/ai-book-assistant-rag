"""Tests for PDF discovery, extraction, OCR detection, and error handling."""

from __future__ import annotations

from pathlib import Path
import zlib

from pypdf import PdfWriter

from app import config
from app.services.pdf_loader import discover_pdf_files, load_books_library, load_single_pdf


def _write_text_pdf(path: Path, text: str) -> None:
    """Write a minimal valid single-page PDF containing extractable text."""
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


def _write_blank_pdf(path: Path) -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with path.open("wb") as f:
        writer.write(f)


def _write_encrypted_pdf(path: Path) -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.encrypt("secret123")
    with path.open("wb") as f:
        writer.write(f)


def test_discover_pdf_files_recursively(tmp_path: Path):
    sub = tmp_path / "nested"
    sub.mkdir()
    _write_text_pdf(tmp_path / "book_one.pdf", "Hello world")
    _write_text_pdf(sub / "book_two.pdf", "Nested book")
    (tmp_path / "ignore.txt").write_text("not a pdf", encoding="utf-8")

    found = discover_pdf_files(tmp_path)
    assert [p.name for p in found] == ["book_one.pdf", "book_two.pdf"]


def test_load_single_pdf_extracts_text_and_metadata(tmp_path: Path):
    pdf_path = tmp_path / "sultan_bahoo_guide.pdf"
    _write_text_pdf(pdf_path, "Faqr is spiritual detachment.")

    res = load_single_pdf(pdf_path, books_dir=tmp_path)
    assert res.status == "success"
    assert res.total_pages == 1
    assert res.extracted_pages == 1
    assert len(res.documents) == 1

    meta = res.documents[0].metadata
    assert "Faqr is spiritual detachment." in res.documents[0].page_content
    assert meta["file_name"] == "sultan_bahoo_guide.pdf"
    assert meta["book_name"] == "Sultan Bahoo Guide"
    assert meta["page_number"] == 1
    assert meta["source"].endswith("sultan_bahoo_guide.pdf")


def test_load_single_pdf_handles_scanned_encrypted_and_corrupted(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(config, "OCR_CACHE_DIR", tmp_path / "ocr_cache")
    blank_pdf = tmp_path / "scanned.pdf"
    encrypted_pdf = tmp_path / "locked.pdf"
    broken_pdf = tmp_path / "corrupt.pdf"

    _write_blank_pdf(blank_pdf)
    _write_encrypted_pdf(encrypted_pdf)
    broken_pdf.write_bytes(b"not-a-valid-pdf-stream")

    blank_res = load_single_pdf(blank_pdf, books_dir=tmp_path)
    assert blank_res.status == "ocr_required"
    assert "OCR" in blank_res.message

    enc_res = load_single_pdf(encrypted_pdf, books_dir=tmp_path)
    assert enc_res.status == "failed"
    assert "encrypted" in enc_res.message.lower()

    bad_res = load_single_pdf(broken_pdf, books_dir=tmp_path)
    assert bad_res.status == "failed"


def test_load_books_library_reports_counts_and_skips_duplicates(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(config, "OCR_CACHE_DIR", tmp_path / "ocr_cache")
    _write_text_pdf(tmp_path / "alpha.pdf", "Alpha content")
    _write_text_pdf(tmp_path / "alpha_copy.pdf", "Alpha content")
    _write_blank_pdf(tmp_path / "scanned_only.pdf")

    report = load_books_library(tmp_path)
    assert report.discovered_count == 3
    assert report.succeeded_count == 1
    assert report.duplicate_count == 1
    assert report.ocr_required_count == 1


def test_workspace_books_folder_has_existing_pdfs():
    pdfs = discover_pdf_files(config.BOOKS_DIR)
    assert len(pdfs) == 10
