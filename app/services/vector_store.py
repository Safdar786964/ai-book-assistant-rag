"""Persistent ChromaDB vector store and incremental book index manager.

Stores vectors inside `data/chroma_db/` using `langchain_chroma.Chroma` and tracks
indexed book hashes in `data/chroma_db/index_manifest.json` so:
  - Unchanged PDFs are never re-embedded on restart.
  - Newly added, modified, and removed PDFs are detected automatically.
  - Exact duplicate PDFs (identical SHA-256) are skipped to avoid duplicate chunks.
  - Missing Gemini API keys surface cleanly without crashing the app.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app import config
from app.services.embeddings import MissingAPIKeyError, get_embeddings_model
from app.services.pdf_loader import BookLoadResult, discover_pdf_files, load_single_pdf
from app.services.text_splitter import split_book_documents
from app.utils.helpers import mask_secrets, normalize_book_title, relative_posix, sha256_file


@dataclass
class SyncResult:
    """Summary returned by `sync_library`."""

    discovered_books: int = 0
    indexed_books: int = 0
    added_books: list[str] = field(default_factory=list)
    updated_books: list[str] = field(default_factory=list)
    removed_books: list[str] = field(default_factory=list)
    skipped_unchanged: list[str] = field(default_factory=list)
    duplicate_books: list[str] = field(default_factory=list)
    ocr_required_books: list[str] = field(default_factory=list)
    failed_books: list[tuple[str, str]] = field(default_factory=list)
    pending_books: list[str] = field(default_factory=list)
    total_chunks: int = 0
    total_pages: int = 0
    api_key_missing: bool = False
    status_message: str = ""


@dataclass
class LibraryStats:
    """Read-only snapshot of library and ChromaDB state for the UI."""

    books_dir: Path
    chroma_db_dir: Path
    discovered_pdf_count: int
    indexed_book_count: int
    pending_book_count: int
    total_pages: int
    total_chunks: int
    books: list[dict[str, Any]]
    api_key_configured: bool
    has_unindexed_changes: bool


def load_manifest(manifest_path: Path | None = None) -> dict[str, Any]:
    """Load `index_manifest.json` if present, else return an empty manifest structure."""
    path = Path(manifest_path or config.INDEX_MANIFEST_PATH)
    if not path.exists():
        return {"version": 1, "embed_model": config.GEMINI_EMBED_MODEL, "books": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("books"), dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"version": 1, "embed_model": config.GEMINI_EMBED_MODEL, "books": {}}


def save_manifest(manifest: dict[str, Any], manifest_path: Path | None = None) -> None:
    """Persist `index_manifest.json` safely."""
    path = Path(manifest_path or config.INDEX_MANIFEST_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def get_chroma_vector_store(
    embeddings: Embeddings | None = None,
    chroma_db_dir: Path | None = None,
    collection_name: str | None = None,
) -> Chroma:
    """Open or initialize the persistent LangChain `Chroma` store."""
    target_dir = Path(chroma_db_dir or config.CHROMA_DB_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_embeddings = embeddings or get_embeddings_model()

    return Chroma(
        collection_name=collection_name or config.CHROMA_COLLECTION_NAME,
        embedding_function=resolved_embeddings,
        persist_directory=str(target_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )


def _delete_ids_from_chroma(
    chunk_ids: list[str],
    chroma_db_dir: Path,
    collection_name: str,
) -> None:
    """Delete chunk IDs directly via ChromaDB client without requiring an API key."""
    if not chunk_ids or not chroma_db_dir.exists():
        return
    client = chromadb.PersistentClient(path=str(chroma_db_dir))
    try:
        collection = client.get_collection(name=collection_name)
    except Exception:
        return
    for start in range(0, len(chunk_ids), 500):
        collection.delete(ids=chunk_ids[start : start + 500])


def _get_existing_chroma_ids(chroma_db_dir: Path, collection_name: str) -> set[str]:
    if not chroma_db_dir.exists():
        return set()
    try:
        client = chromadb.PersistentClient(path=str(chroma_db_dir))
        collection = client.get_collection(name=collection_name)
        return set(collection.get(include=[]).get("ids", []))
    except Exception:
        return set()


def _add_batch_with_retry(
    vector_store: Chroma,
    docs: list[Document],
    ids: list[str],
    max_retries: int = 2,
) -> None:
    """Add a chunk batch to ChromaDB, retrying across 60s rolling rate-limit windows."""
    delays = (30, 62)
    for attempt in range(max_retries + 1):
        try:
            vector_store.add_documents(documents=docs, ids=ids)
            return
        except Exception as exc:
            msg = str(exc).lower()
            is_rate_limit = "429" in msg or "resource_exhausted" in msg or "quota" in msg
            if is_rate_limit and attempt < max_retries:
                wait_sec = delays[attempt] if attempt < len(delays) else 62
                time.sleep(wait_sec)
                continue
            raise


def _count_chroma_chunks(chroma_db_dir: Path, collection_name: str) -> int:
    if not chroma_db_dir.exists():
        return 0
    try:
        client = chromadb.PersistentClient(path=str(chroma_db_dir))
        collection = client.get_collection(name=collection_name)
        return int(collection.count())
    except Exception:
        return 0


def clear_vector_store(
    chroma_db_dir: Path | None = None,
    manifest_path: Path | None = None,
) -> None:
    """Remove persisted ChromaDB files and manifest for a clean rebuild."""
    target_dir = Path(chroma_db_dir or config.CHROMA_DB_DIR)
    target_manifest = Path(manifest_path or config.INDEX_MANIFEST_PATH)
    if target_manifest.exists():
        target_manifest.unlink()
    if target_dir.exists():
        shutil.rmtree(target_dir)


def _scan_disk_files(books_dir: Path) -> tuple[dict[str, dict[str, Any]], list[tuple[str, str]]]:
    """Scan PDFs on disk, separating canonical unique files from exact SHA-256 duplicates."""
    pdf_files = discover_pdf_files(books_dir)
    canonical: dict[str, dict[str, Any]] = {}
    duplicates: list[tuple[str, str]] = []
    seen_hashes: dict[str, str] = {}

    for pdf_path in pdf_files:
        source = relative_posix(
            pdf_path,
            config.BASE_DIR if pdf_path.is_relative_to(config.BASE_DIR) else books_dir,
        )
        file_hash = sha256_file(pdf_path)
        if file_hash in seen_hashes:
            duplicates.append((source, seen_hashes[file_hash]))
            continue
        seen_hashes[file_hash] = pdf_path.name
        canonical[source] = {
            "path": pdf_path,
            "source": source,
            "file_name": pdf_path.name,
            "file_hash": file_hash,
            "size_bytes": pdf_path.stat().st_size,
        }
    return canonical, duplicates


def get_library_stats(
    books_dir: Path | None = None,
    chroma_db_dir: Path | None = None,
    collection_name: str | None = None,
    manifest_path: Path | None = None,
) -> LibraryStats:
    """Return library metrics and per-book status without making any Gemini API calls."""
    target_books = Path(books_dir or config.BOOKS_DIR)
    target_chroma = Path(chroma_db_dir or config.CHROMA_DB_DIR)
    target_collection = collection_name or config.CHROMA_COLLECTION_NAME
    target_manifest = Path(manifest_path or (target_chroma / "index_manifest.json"))

    manifest = load_manifest(target_manifest)
    manifest_books: dict[str, dict[str, Any]] = manifest.get("books", {})

    canonical_disk, duplicates = _scan_disk_files(target_books)
    dup_sources = {src: orig for src, orig in duplicates}

    rows: list[dict[str, Any]] = []
    indexed_count = 0
    pending_count = 0
    total_pages = 0

    for source, info in canonical_disk.items():
        entry = manifest_books.get(source)
        if entry and entry.get("file_hash") == info["file_hash"] and entry.get("status") in {"indexed", "partial_ocr"}:
            indexed_count += 1
            pages = int(entry.get("total_pages", 0))
            total_pages += pages
            rows.append(
                {
                    "book_name": entry.get("book_name", normalize_book_title(info["path"])),
                    "file_name": info["file_name"],
                    "source": source,
                    "pages": pages,
                    "chunks": int(entry.get("chunk_count", 0)),
                    "status": "Partial OCR" if entry.get("status") == "partial_ocr" else "Indexed",
                    "warning": entry.get("warning", ""),
                    "size_bytes": info["size_bytes"],
                    "indexed_at": entry.get("indexed_at", ""),
                }
            )
        elif entry and entry.get("file_hash") == info["file_hash"] and entry.get("status") == "partial_index":
            indexed_count += 1
            pending_count += 1
            pages = int(entry.get("total_pages", 0))
            total_pages += pages
            rows.append(
                {
                    "book_name": entry.get("book_name", normalize_book_title(info["path"])),
                    "file_name": info["file_name"],
                    "source": source,
                    "pages": pages,
                    "chunks": int(entry.get("chunk_count", 0)),
                    "status": "Partial Index",
                    "warning": entry.get("warning", "Sync paused due to rate limit; click Sync to resume."),
                    "size_bytes": info["size_bytes"],
                    "indexed_at": entry.get("indexed_at", ""),
                }
            )
        elif entry and entry.get("file_hash") == info["file_hash"] and entry.get("status") in {"ocr_required", "failed"}:
            rows.append(
                {
                    "book_name": entry.get("book_name", normalize_book_title(info["path"])),
                    "file_name": info["file_name"],
                    "source": source,
                    "pages": int(entry.get("total_pages", 0)),
                    "chunks": 0,
                    "status": "OCR Required" if entry.get("status") == "ocr_required" else "Failed",
                    "warning": entry.get("warning", ""),
                    "size_bytes": info["size_bytes"],
                    "indexed_at": entry.get("indexed_at", ""),
                }
            )
        else:
            pending_count += 1
            rows.append(
                {
                    "book_name": normalize_book_title(info["path"]),
                    "file_name": info["file_name"],
                    "source": source,
                    "pages": 0,
                    "chunks": 0,
                    "status": "Modified (Pending)" if entry else "Pending Index",
                    "warning": "",
                    "size_bytes": info["size_bytes"],
                    "indexed_at": "",
                }
            )

    for source, orig_name in dup_sources.items():
        rows.append(
            {
                "book_name": normalize_book_title(Path(source)),
                "file_name": Path(source).name,
                "source": source,
                "pages": 0,
                "chunks": 0,
                "status": "Duplicate (Skipped)",
                "warning": f"Identical content to {orig_name}",
                "size_bytes": 0,
                "indexed_at": "",
            }
        )

    removed_count = sum(1 for src in manifest_books if src not in canonical_disk)
    total_chunks = _count_chroma_chunks(target_chroma, target_collection)
    if total_chunks == 0:
        total_chunks = sum(
            int(b.get("chunk_count", 0))
            for b in manifest_books.values()
            if b.get("status") in {"indexed", "partial_ocr"}
        )

    return LibraryStats(
        books_dir=target_books,
        chroma_db_dir=target_chroma,
        discovered_pdf_count=len(canonical_disk) + len(duplicates),
        indexed_book_count=indexed_count,
        pending_book_count=pending_count,
        total_pages=total_pages,
        total_chunks=total_chunks,
        books=rows,
        api_key_configured=config.is_api_key_configured(),
        has_unindexed_changes=(pending_count > 0 or removed_count > 0),
    )


def sync_library(
    books_dir: Path | None = None,
    chroma_db_dir: Path | None = None,
    collection_name: str | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    rebuild: bool = False,
    embeddings: Embeddings | None = None,
    batch_size: int = 50,
) -> SyncResult:
    """Synchronize `books/` with persistent ChromaDB (`data/chroma_db/`).

    Detects newly added, modified, removed, and duplicate PDFs. Never re-embeds
    unchanged books unless `rebuild=True`.
    """
    target_books = Path(books_dir or config.BOOKS_DIR)
    target_chroma = Path(chroma_db_dir or config.CHROMA_DB_DIR)
    target_collection = collection_name or config.CHROMA_COLLECTION_NAME
    manifest_path = target_chroma / "index_manifest.json"

    if rebuild:
        clear_vector_store(target_chroma, manifest_path)

    manifest = load_manifest(manifest_path)
    manifest_books: dict[str, dict[str, Any]] = manifest.setdefault("books", {})

    canonical_disk, duplicates = _scan_disk_files(target_books)
    result = SyncResult(
        discovered_books=len(canonical_disk) + len(duplicates),
        duplicate_books=[f"{Path(src).name} (duplicate of {orig})" for src, orig in duplicates],
    )

    # 1. Remove deleted books from ChromaDB and manifest (works offline without API key).
    removed_sources = [src for src in list(manifest_books.keys()) if src not in canonical_disk]
    for src in removed_sources:
        entry = manifest_books.pop(src)
        old_ids = entry.get("chunk_ids") or []
        _delete_ids_from_chroma(old_ids, target_chroma, target_collection)
        result.removed_books.append(entry.get("file_name", src))
    if removed_sources:
        save_manifest(manifest, manifest_path)

    # 2. Determine which canonical books are unchanged vs newly added/modified.
    to_process: list[tuple[str, dict[str, Any], bool]] = []
    for source, info in canonical_disk.items():
        existing = manifest_books.get(source)
        if (
            not rebuild
            and existing
            and existing.get("file_hash") == info["file_hash"]
            and existing.get("status") in {"indexed", "partial_ocr", "ocr_required"}
        ):
            if existing.get("status") == "ocr_required":
                result.ocr_required_books.append(info["file_name"])
            else:
                result.skipped_unchanged.append(info["file_name"])
            continue
        is_update = existing is not None
        to_process.append((source, info, is_update))

    if not to_process:
        result.indexed_books = sum(
            1 for b in manifest_books.values() if b.get("status") in {"indexed", "partial_ocr"}
        )
        result.total_chunks = _count_chroma_chunks(target_chroma, target_collection)
        result.total_pages = sum(int(b.get("total_pages", 0)) for b in manifest_books.values())
        result.status_message = "Vector database is already up to date."
        return result

    # 3. Verify embedding provider before embedding any new/modified PDFs.
    try:
        resolved_embeddings = embeddings or get_embeddings_model()
        vector_store = get_chroma_vector_store(
            embeddings=resolved_embeddings,
            chroma_db_dir=target_chroma,
            collection_name=target_collection,
        )
    except MissingAPIKeyError as exc:
        result.api_key_missing = True
        result.pending_books = [info["file_name"] for _, info, _ in to_process]
        result.indexed_books = sum(
            1 for b in manifest_books.values() if b.get("status") in {"indexed", "partial_ocr"}
        )
        result.total_chunks = _count_chroma_chunks(target_chroma, target_collection)
        result.total_pages = sum(int(b.get("total_pages", 0)) for b in manifest_books.values())
        result.status_message = str(exc)
        return result

    # 4. Extract, chunk, and embed each new or modified book.
    for source, info, is_update in to_process:
        load_res: BookLoadResult = load_single_pdf(
            info["path"],
            books_dir=target_books,
            file_hash=info["file_hash"],
        )

        if is_update:
            old_ids = manifest_books[source].get("chunk_ids") or []
            _delete_ids_from_chroma(old_ids, target_chroma, target_collection)

        now_iso = datetime.now(timezone.utc).isoformat()

        if load_res.status == "ocr_required":
            result.ocr_required_books.append(load_res.file_name)
            manifest_books[source] = {
                "book_name": load_res.book_name,
                "file_name": load_res.file_name,
                "file_hash": load_res.file_hash,
                "total_pages": load_res.total_pages,
                "scanned_pages": load_res.scanned_pages,
                "chunk_count": 0,
                "chunk_ids": [],
                "status": "ocr_required",
                "warning": load_res.message,
                "indexed_at": now_iso,
            }
            save_manifest(manifest, manifest_path)
            continue

        if load_res.status == "failed":
            result.failed_books.append((load_res.file_name, load_res.message))
            manifest_books[source] = {
                "book_name": load_res.book_name,
                "file_name": load_res.file_name,
                "file_hash": load_res.file_hash,
                "total_pages": load_res.total_pages,
                "scanned_pages": [],
                "chunk_count": 0,
                "chunk_ids": [],
                "status": "failed",
                "warning": load_res.message,
                "indexed_at": now_iso,
            }
            save_manifest(manifest, manifest_path)
            continue

        split_res = split_book_documents(
            load_res.documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        chunks: list[Document] = split_res.chunks
        chunk_ids = [str(c.metadata["chunk_id"]) for c in chunks]

        # Skip chunks already stored in ChromaDB so interrupted syncs resume cleanly.
        existing_ids = _get_existing_chroma_ids(target_chroma, target_collection)
        pending_pairs = [
            (doc, cid) for doc, cid in zip(chunks, chunk_ids) if cid not in existing_ids
        ]
        embedded_so_far = len(chunks) - len(pending_pairs)

        try:
            for start in range(0, len(pending_pairs), batch_size):
                batch = pending_pairs[start : start + batch_size]
                batch_docs = [pair[0] for pair in batch]
                batch_ids = [pair[1] for pair in batch]
                _add_batch_with_retry(vector_store, batch_docs, batch_ids)
                embedded_so_far += len(batch)
        except Exception as exc:
            err_msg = mask_secrets(str(exc))
            if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                err_msg = (
                    "Gemini embedding quota/rate limit reached (429 RESOURCE_EXHAUSTED). "
                    "Already-embedded batches are saved; wait briefly or check your "
                    "Google AI Studio quota, then click Sync again to resume."
                )
            if embedded_so_far > 0:
                saved_ids = [cid for cid in chunk_ids if cid in _get_existing_chroma_ids(target_chroma, target_collection)]
                manifest_books[source] = {
                    "book_name": load_res.book_name,
                    "file_name": load_res.file_name,
                    "file_hash": load_res.file_hash,
                    "total_pages": load_res.total_pages,
                    "extracted_pages": load_res.extracted_pages,
                    "scanned_pages": load_res.scanned_pages,
                    "chunk_count": len(saved_ids),
                    "chunk_ids": saved_ids,
                    "status": "partial_index",
                    "warning": f"Indexed {len(saved_ids)}/{len(chunks)} chunks; click Sync to resume.",
                    "indexed_at": now_iso,
                }
                save_manifest(manifest, manifest_path)
            result.failed_books.append((load_res.file_name, err_msg))
            continue

        manifest_books[source] = {
            "book_name": load_res.book_name,
            "file_name": load_res.file_name,
            "file_hash": load_res.file_hash,
            "total_pages": load_res.total_pages,
            "extracted_pages": load_res.extracted_pages,
            "scanned_pages": load_res.scanned_pages,
            "chunk_count": len(chunks),
            "chunk_ids": chunk_ids,
            "status": "partial_ocr" if load_res.status == "partial_ocr" else "indexed",
            "warning": load_res.message if load_res.status == "partial_ocr" else "",
            "indexed_at": now_iso,
        }
        save_manifest(manifest, manifest_path)

        if is_update:
            result.updated_books.append(load_res.file_name)
        else:
            result.added_books.append(load_res.file_name)

    result.indexed_books = sum(
        1
        for b in manifest_books.values()
        if b.get("status") in {"indexed", "partial_ocr", "partial_index"}
    )
    result.total_chunks = _count_chroma_chunks(target_chroma, target_collection)
    result.total_pages = sum(int(b.get("total_pages", 0)) for b in manifest_books.values())
    result.status_message = (
        f"Sync complete: {len(result.added_books)} added, {len(result.updated_books)} updated, "
        f"{len(result.removed_books)} removed, {len(result.skipped_unchanged)} unchanged."
    )
    return result
