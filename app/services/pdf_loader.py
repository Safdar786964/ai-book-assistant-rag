"""PDF discovery and extraction service using LangChain `PyPDFLoader` and `pypdf`.

Handles:
  - Recursive scanning of `books/` for PDF files
  - Preserving book name, file name, 1-based page number, and source metadata
  - Graceful detection of scanned/image-only pages (reports OCR required)
  - Graceful handling of corrupted or password-protected PDFs
  - Exact-duplicate file detection via SHA-256 hash
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError

from app import config
from app.utils.helpers import normalize_book_title, relative_posix, sha256_file

LoadStatus = Literal["success", "partial_ocr", "ocr_required", "duplicate", "failed"]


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


def load_single_pdf(
    file_path: Path,
    books_dir: Path | None = None,
    file_hash: str | None = None,
) -> BookLoadResult:
    """Extract text and metadata from one PDF, detecting scanned or broken files."""
    root = Path(books_dir or config.BOOKS_DIR)
    source = relative_posix(file_path, config.BASE_DIR if file_path.is_relative_to(config.BASE_DIR) else root)
    computed_hash = file_hash or sha256_file(file_path)
    size_bytes = file_path.stat().st_size if file_path.exists() else 0
    fallback_title = normalize_book_title(file_path)

    # First inspect structural integrity, encryption, and page count via PdfReader.
    try:
        reader = PdfReader(str(file_path))
        if reader.is_encrypted:
            # Many published PDFs use an empty user password purely for print/copy flags.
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

    # Extract page documents via LangChain PyPDFLoader.
    try:
        loader = PyPDFLoader(str(file_path), mode="page")
        raw_docs = loader.load()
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

    valid_docs: list[Document] = []
    scanned_pages: list[int] = []

    for idx, doc in enumerate(raw_docs, start=1):
        raw_page = doc.metadata.get("page")
        page_number = int(raw_page) + 1 if isinstance(raw_page, int) else idx
        text = (doc.page_content or "").strip()

        if not text:
            scanned_pages.append(page_number)
            continue

        valid_docs.append(
            Document(
                page_content=text,
                metadata={
                    "book_name": book_name,
                    "file_name": file_path.name,
                    "page_number": page_number,
                    "page": page_number,
                    "total_pages": total_pages,
                    "source": source,
                    "file_hash": computed_hash,
                },
            )
        )

    if not valid_docs:
        return BookLoadResult(
            file_path=file_path,
            source=source,
            file_name=file_path.name,
            book_name=book_name,
            file_hash=computed_hash,
            file_size_bytes=size_bytes,
            total_pages=total_pages,
            extracted_pages=0,
            scanned_pages=scanned_pages or list(range(1, total_pages + 1)),
            status="ocr_required",
            message=(
                f"No extractable text found across {total_pages} page(s). "
                "This appears to be a scanned/image-only PDF; OCR is required."
            ),
        )

    if scanned_pages:
        return BookLoadResult(
            file_path=file_path,
            source=source,
            file_name=file_path.name,
            book_name=book_name,
            file_hash=computed_hash,
            file_size_bytes=size_bytes,
            total_pages=total_pages,
            extracted_pages=len(valid_docs),
            scanned_pages=scanned_pages,
            status="partial_ocr",
            message=(
                f"Extracted {len(valid_docs)}/{total_pages} pages; "
                f"{len(scanned_pages)} page(s) have no text (OCR may be needed)."
            ),
            documents=valid_docs,
        )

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
        status="success",
        message=f"Successfully extracted {len(valid_docs)} page(s).",
        documents=valid_docs,
    )


def load_books_library(
    books_dir: Path | None = None,
    skip_duplicates: bool = True,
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
                    source=relative_posix(pdf_path, config.BASE_DIR if pdf_path.is_relative_to(config.BASE_DIR) else root),
                    file_name=pdf_path.name,
                    book_name=normalize_book_title(pdf_path),
                    file_hash=file_hash,
                    file_size_bytes=pdf_path.stat().st_size,
                    status="duplicate",
                    message=f"Skipped exact duplicate of '{seen_hashes[file_hash]}'.",
                )
            )
            continue

        result = load_single_pdf(pdf_path, books_dir=root, file_hash=file_hash)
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
