"""PDF discovery, extraction, RTL normalization, OCR fallback, and quality checks.

Supports:
  - Digital PDFs (via PyMuPDF + PyPDFLoader quality comparison)
  - Scanned / image-only PDFs (via cached local Tesseract `urd+eng` or EasyOCR `ur+en`)
  - Mixed-language PDFs (English + Urdu)
  - Right-to-left Urdu normalization & presentation-form repair
  - Quality validation to filter out corrupted or empty pages
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError

from app import config
from app.services.ocr_service import ocr_pdf_pages
from app.services.urdu_text import (
    LanguageCode,
    assess_text_quality,
    logical_urdu_word_hits,
    normalize_urdu_text,
)
from app.utils.helpers import normalize_book_title, relative_posix, sha256_file

LoadStatus = Literal["success", "partial_ocr", "ocr_required", "duplicate", "failed"]
PdfType = Literal["digital", "scanned", "mixed", "unknown"]


@dataclass
class BookLoadResult:
    """Extraction result for a single PDF book."""

    file_path: Path
    source: str
    file_name: str
    book_name: str
    file_hash: str
    file_size_bytes: int
    total_pages: int = 0
    extracted_pages: int = 0
    scanned_pages: list[int] = field(default_factory=list)
    ocr_pages: list[int] = field(default_factory=list)
    pdf_type: PdfType = "digital"
    book_language: LanguageCode = "unknown"
    avg_quality_score: float = 0.0
    extraction_method: str = "pypdf"
    status: LoadStatus = "success"
    message: str = ""
    documents: list[Document] = field(default_factory=list)


@dataclass
class LibraryLoadReport:
    """Aggregated summary across all PDFs discovered in the library."""

    books_dir: Path
    discovered_count: int = 0
    succeeded_count: int = 0
    partial_ocr_count: int = 0
    ocr_required_count: int = 0
    duplicate_count: int = 0
    failed_count: int = 0
    total_pages: int = 0
    total_extracted_pages: int = 0
    results: list[BookLoadResult] = field(default_factory=list)

    @property
    def all_documents(self) -> list[Document]:
        docs: list[Document] = []
        for item in self.results:
            docs.extend(item.documents)
        return docs


def discover_pdf_files(books_dir: Path | None = None) -> list[Path]:
    """Recursively locate all `.pdf` files under `books_dir`."""
    root = Path(books_dir or config.BOOKS_DIR)
    if not root.exists():
        return []
    return sorted(
        path for path in root.rglob("*") if path.is_file() and path.suffix.lower() == ".pdf"
    )


def _extract_pages_pymupdf(file_path: Path) -> dict[int, str]:
    """Extract per-page text with PyMuPDF (`fitz`) when installed."""
    try:
        import fitz
    except ImportError:
        return {}

    pages: dict[int, str] = {}
    doc = fitz.open(str(file_path))
    try:
        for idx in range(len(doc)):
            raw = doc[idx].get_text("text", sort=True) or ""
            pages[idx + 1] = raw
    finally:
        doc.close()
    return pages


def _dominant_book_language(lang_counts: dict[str, int]) -> LanguageCode:
    ur = lang_counts.get("ur", 0)
    en = lang_counts.get("en", 0)
    mixed = lang_counts.get("mixed", 0)
    total = ur + en + mixed
    if total == 0:
        return "unknown"
    if mixed > 0 and (ur > 0 or en > 0):
        return "mixed"
    if ur / total >= 0.65:
        return "ur"
    if en / total >= 0.65:
        return "en"
    return "mixed"


def load_single_pdf(
    file_path: Path,
    books_dir: Path | None = None,
    file_hash: str | None = None,
    enable_ocr: bool | None = None,
    ocr_max_pages: int | None = None,
    ocr_cache_dir: Path | None = None,
    ocr_progress_callback: Any | None = None,
    retry_failed_ocr: bool = False,
) -> BookLoadResult:
    """Extract, normalize, OCR-recover if needed, and quality-check one PDF book."""
    root = Path(books_dir or config.BOOKS_DIR)
    source = relative_posix(
        file_path,
        config.BASE_DIR if file_path.is_relative_to(config.BASE_DIR) else root,
    )
    computed_hash = file_hash or sha256_file(file_path)
    size_bytes = file_path.stat().st_size if file_path.exists() else 0
    fallback_title = normalize_book_title(file_path)
    run_ocr = (
        False
        if (enable_ocr is None and config.IS_CLOUD_ENV)
        else (config.ENABLE_LOCAL_OCR if enable_ocr is None else enable_ocr)
    )

    # 1. Inspect structural integrity, encryption, and page count via PdfReader.
    try:
        reader = PdfReader(str(file_path))
        if reader.is_encrypted:
            if reader.decrypt("") == 0:
                return BookLoadResult(
                    file_path=file_path,
                    source=source,
                    file_name=file_path.name,
                    book_name=fallback_title,
                    file_hash=computed_hash,
                    file_size_bytes=size_bytes,
                    status="failed",
                    message="PDF is password-protected/encrypted and cannot be read without a password.",
                )
        total_pages = len(reader.pages)
        raw_pdf_title = reader.metadata.title if reader.metadata else None
        book_name = normalize_book_title(file_path, raw_pdf_title)
    except FileNotDecryptedError:
        return BookLoadResult(
            file_path=file_path,
            source=source,
            file_name=file_path.name,
            book_name=fallback_title,
            file_hash=computed_hash,
            file_size_bytes=size_bytes,
            status="failed",
            message="PDF is password-protected/encrypted.",
        )
    except (PdfReadError, OSError, ValueError) as exc:
        return BookLoadResult(
            file_path=file_path,
            source=source,
            file_name=file_path.name,
            book_name=fallback_title,
            file_hash=computed_hash,
            file_size_bytes=size_bytes,
            status="failed",
            message=f"Corrupted or unreadable PDF: {exc}",
        )
    except Exception as exc:  # pragma: no cover - defensive guard
        return BookLoadResult(
            file_path=file_path,
            source=source,
            file_name=file_path.name,
            book_name=fallback_title,
            file_hash=computed_hash,
            file_size_bytes=size_bytes,
            status="failed",
            message=f"Unexpected PDF read error: {exc}",
        )

    if total_pages == 0:
        return BookLoadResult(
            file_path=file_path,
            source=source,
            file_name=file_path.name,
            book_name=book_name,
            file_hash=computed_hash,
            file_size_bytes=size_bytes,
            total_pages=0,
            status="failed",
            message="PDF contains 0 pages.",
        )

    # 2. Extract digital text via PyPDFLoader + PyMuPDF and choose higher-quality page text.
    pypdf_pages: dict[int, str] = {}
    try:
        loader = PyPDFLoader(str(file_path), mode="page")
        raw_docs = loader.load()
        for idx, doc in enumerate(raw_docs, start=1):
            raw_page = doc.metadata.get("page")
            pg_num = int(raw_page) + 1 if isinstance(raw_page, int) else idx
            pypdf_pages[pg_num] = doc.page_content or ""
    except Exception as exc:
        return BookLoadResult(
            file_path=file_path,
            source=source,
            file_name=file_path.name,
            book_name=book_name,
            file_hash=computed_hash,
            file_size_bytes=size_bytes,
            total_pages=total_pages,
            status="failed",
            message=f"PyPDFLoader failed: {exc}",
        )

    fitz_pages = _extract_pages_pymupdf(file_path)

    digital_valid: dict[int, tuple[str, float, LanguageCode, str]] = {}
    needs_ocr_pages: list[int] = []

    for pg_num in range(1, total_pages + 1):
        cand_pypdf = normalize_urdu_text(pypdf_pages.get(pg_num, ""))
        q_pypdf = assess_text_quality(cand_pypdf)

        cand_fitz = normalize_urdu_text(fitz_pages.get(pg_num, "")) if fitz_pages else ""
        q_fitz = assess_text_quality(cand_fitz) if cand_fitz else None

        # Prefer whichever extractor produces cleaner, less-fragmented, logical-order text.
        fitz_rank = (
            q_fitz.quality_score if q_fitz else -1.0,
            logical_urdu_word_hits(cand_fitz),
            q_fitz.word_count if q_fitz else 0,
        )
        pypdf_rank = (
            q_pypdf.quality_score,
            logical_urdu_word_hits(cand_pypdf),
            q_pypdf.word_count,
        )
        if q_fitz is not None and q_fitz.is_valid and (not q_pypdf.is_valid or fitz_rank > pypdf_rank):
            digital_valid[pg_num] = (cand_fitz, q_fitz.quality_score, q_fitz.language, "pymupdf")
        elif q_pypdf.is_valid:
            digital_valid[pg_num] = (cand_pypdf, q_pypdf.quality_score, q_pypdf.language, "pypdf")
        else:
            needs_ocr_pages.append(pg_num)

    # 3. Run cached local OCR on scanned / image-only / corrupted pages when enabled.
    ocr_valid: dict[int, tuple[str, float, LanguageCode, str]] = {}
    ocr_note = ""
    effective_ocr_cap = ocr_max_pages
    if effective_ocr_cap is None:
        effective_ocr_cap = None if config.OCR_MAX_NEW_PAGES < 0 else config.OCR_MAX_NEW_PAGES
    elif effective_ocr_cap < 0:
        effective_ocr_cap = None

    if needs_ocr_pages and run_ocr:
        ocr_results, ocr_note = ocr_pdf_pages(
            pdf_path=file_path,
            page_numbers=needs_ocr_pages,
            file_hash=computed_hash,
            cache_dir=ocr_cache_dir,
            max_pages=effective_ocr_cap,
            progress_callback=ocr_progress_callback,
            retry_failed=retry_failed_ocr,
        )
        for pg_num, ocr_res in ocr_results.items():
            if ocr_res.quality.is_valid:
                ocr_valid[pg_num] = (
                    ocr_res.text,
                    ocr_res.quality.quality_score,
                    ocr_res.quality.language,
                    ocr_res.engine,
                )

    # 4. Assemble final page documents with enriched metadata.
    valid_entries: dict[int, tuple[str, float, LanguageCode, str]] = {}
    remaining_scanned: list[int] = []
    ocr_page_nums: list[int] = []
    lang_counts: dict[str, int] = {}
    methods_used: set[str] = set()
    quality_scores: list[float] = []

    for pg_num in range(1, total_pages + 1):
        entry = digital_valid.get(pg_num) or ocr_valid.get(pg_num)
        if entry is None:
            remaining_scanned.append(pg_num)
            continue
        text, q_score, pg_lang, method = entry
        valid_entries[pg_num] = entry
        quality_scores.append(q_score)
        lang_counts[pg_lang] = lang_counts.get(pg_lang, 0) + 1
        methods_used.add(method)
        if pg_num in ocr_valid:
            ocr_page_nums.append(pg_num)

    book_lang = _dominant_book_language(lang_counts)
    avg_quality = round(sum(quality_scores) / len(quality_scores), 3) if quality_scores else 0.0

    if not digital_valid and (ocr_valid or remaining_scanned):
        pdf_type: PdfType = "scanned"
    elif digital_valid and (ocr_valid or remaining_scanned):
        pdf_type = "mixed"
    else:
        pdf_type = "digital"

    if len(methods_used) == 1:
        extraction_method = next(iter(methods_used))
    elif methods_used:
        extraction_method = "+".join(sorted(methods_used))
    else:
        extraction_method = "none"

    valid_docs: list[Document] = []
    for pg_num in sorted(valid_entries.keys()):
        text, q_score, pg_lang, method = valid_entries[pg_num]
        valid_docs.append(
            Document(
                page_content=text,
                metadata={
                    "book_name": book_name,
                    "file_name": file_path.name,
                    "page_number": pg_num,
                    "page": pg_num,
                    "total_pages": total_pages,
                    "source": source,
                    "file_hash": computed_hash,
                    "book_language": book_lang,
                    "page_language": pg_lang,
                    "text_quality": q_score,
                    "extraction_method": method,
                    "pdf_type": pdf_type,
                },
            )
        )

    if not valid_docs:
        extra = f" ({ocr_note})" if ocr_note else ""
        return BookLoadResult(
            file_path=file_path,
            source=source,
            file_name=file_path.name,
            book_name=book_name,
            file_hash=computed_hash,
            file_size_bytes=size_bytes,
            total_pages=total_pages,
            extracted_pages=0,
            scanned_pages=remaining_scanned or list(range(1, total_pages + 1)),
            pdf_type="scanned",
            book_language="unknown",
            avg_quality_score=0.0,
            extraction_method=extraction_method,
            status="ocr_required",
            message=(
                f"No extractable text found across {total_pages} page(s). "
                f"This appears to be a scanned/image-only PDF; OCR is required.{extra}"
            ),
        )

    if remaining_scanned:
        return BookLoadResult(
            file_path=file_path,
            source=source,
            file_name=file_path.name,
            book_name=book_name,
            file_hash=computed_hash,
            file_size_bytes=size_bytes,
            total_pages=total_pages,
            extracted_pages=len(valid_docs),
            scanned_pages=remaining_scanned,
            ocr_pages=ocr_page_nums,
            pdf_type=pdf_type,
            book_language=book_lang,
            avg_quality_score=avg_quality,
            extraction_method=extraction_method,
            status="partial_ocr",
            message=(
                f"Extracted {len(valid_docs)}/{total_pages} pages (lang={book_lang}, "
                f"quality={avg_quality:.2f}); {len(remaining_scanned)} page(s) still need OCR."
            ),
            documents=valid_docs,
        )

    ocr_suffix = f" ({len(ocr_page_nums)} via OCR)" if ocr_page_nums else ""
    return BookLoadResult(
        file_path=file_path,
        source=source,
        file_name=file_path.name,
        book_name=book_name,
        file_hash=computed_hash,
        file_size_bytes=size_bytes,
        total_pages=total_pages,
        extracted_pages=len(valid_docs),
        scanned_pages=[],
        ocr_pages=ocr_page_nums,
        pdf_type=pdf_type,
        book_language=book_lang,
        avg_quality_score=avg_quality,
        extraction_method=extraction_method,
        status="success",
        message=(
            f"Extracted {len(valid_docs)} page(s){ocr_suffix} "
            f"(lang={book_lang}, quality={avg_quality:.2f})."
        ),
        documents=valid_docs,
    )


def load_books_library(
    books_dir: Path | None = None,
    skip_duplicates: bool = True,
    enable_ocr: bool | None = None,
    ocr_max_pages: int | None = None,
) -> LibraryLoadReport:
    """Scan `books_dir` recursively and extract all valid PDF books."""
    root = Path(books_dir or config.BOOKS_DIR)
    pdf_files = discover_pdf_files(root)
    report = LibraryLoadReport(books_dir=root, discovered_count=len(pdf_files))

    seen_hashes: dict[str, str] = {}

    for pdf_path in pdf_files:
        try:
            file_hash = sha256_file(pdf_path)
        except OSError as exc:
            report.failed_count += 1
            report.results.append(
                BookLoadResult(
                    file_path=pdf_path,
                    source=pdf_path.name,
                    file_name=pdf_path.name,
                    book_name=normalize_book_title(pdf_path),
                    file_hash="",
                    file_size_bytes=0,
                    status="failed",
                    message=f"Could not read file: {exc}",
                )
            )
            continue

        if skip_duplicates and file_hash in seen_hashes:
            report.duplicate_count += 1
            report.results.append(
                BookLoadResult(
                    file_path=pdf_path,
                    source=relative_posix(
                        pdf_path,
                        config.BASE_DIR if pdf_path.is_relative_to(config.BASE_DIR) else root,
                    ),
                    file_name=pdf_path.name,
                    book_name=normalize_book_title(pdf_path),
                    file_hash=file_hash,
                    file_size_bytes=pdf_path.stat().st_size,
                    status="duplicate",
                    message=f"Skipped exact duplicate of '{seen_hashes[file_hash]}'.",
                )
            )
            continue

        result = load_single_pdf(
            pdf_path,
            books_dir=root,
            file_hash=file_hash,
            enable_ocr=enable_ocr,
            ocr_max_pages=ocr_max_pages,
        )
        report.results.append(result)
        report.total_pages += result.total_pages
        report.total_extracted_pages += result.extracted_pages

        if result.status == "success":
            seen_hashes[file_hash] = result.file_name
            report.succeeded_count += 1
        elif result.status == "partial_ocr":
            seen_hashes[file_hash] = result.file_name
            report.partial_ocr_count += 1
            report.succeeded_count += 1
        elif result.status == "ocr_required":
            seen_hashes[file_hash] = result.file_name
            report.ocr_required_count += 1
        else:
            report.failed_count += 1

    return report
