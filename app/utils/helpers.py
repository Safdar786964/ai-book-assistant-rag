"""Helper utilities for file hashing, naming, formatting, and secret masking."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

_API_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{10,}")


def sha256_file(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_book_title(file_path: Path, pdf_title: str | None = None) -> str:
    """Derive a clean, human-readable book title from PDF metadata or filename."""
    cleaned_meta = (pdf_title or "").strip()
    if cleaned_meta and len(cleaned_meta) >= 3 and not cleaned_meta.lower().startswith("microsoft word"):
        return cleaned_meta

    stem = file_path.stem
    stem = re.sub(r"\s*\(\d+\)\s*$", "", stem)
    stem = re.sub(r"[_\-]+", " ", stem)
    stem = re.sub(r"\s+", " ", stem).strip()
    return stem.title() if stem else file_path.name


def relative_posix(file_path: Path, base_dir: Path) -> str:
    """Return a stable forward-slash path relative to `base_dir` when possible."""
    try:
        return file_path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return file_path.as_posix()


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from uploaded filenames."""
    base_name = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._\-() ]+", "_", base_name).strip()
    if not cleaned:
        cleaned = "uploaded_book.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned


def format_file_size(num_bytes: int) -> str:
    """Format byte size into KB/MB for UI display."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def mask_secrets(text: str) -> str:
    """Redact any Google API key pattern from logs or UI error messages."""
    return _API_KEY_PATTERN.sub("[REDACTED_API_KEY]", text or "")
