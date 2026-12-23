"""Centralized configuration for AI Book Assistant.

Loads settings from `.env` using `python-dotenv`. Never hardcodes API keys.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

BASE_DIR: Path = Path(__file__).resolve().parent.parent
ENV_FILE: Path = BASE_DIR / ".env"

API_KEY_PLACEHOLDER: str = "PASTE_YOUR_GEMINI_API_KEY_HERE"


def _load_env_without_placeholder() -> None:
    if not ENV_FILE.exists():
        return
    for key, val in dotenv_values(ENV_FILE).items():
        if val is None:
            continue
        if key in ("GOOGLE_API_KEY", "GEMINI_API_KEY") and val.strip() == API_KEY_PLACEHOLDER:
            continue
        os.environ.setdefault(key, val)


_load_env_without_placeholder()


def _resolve_dir(env_name: str, default_relative: str) -> Path:
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return (BASE_DIR / default_relative).resolve()
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else (BASE_DIR / candidate).resolve()


# ---------------------------------------------------------------------------
# Directories & Persistence
# ---------------------------------------------------------------------------
BOOKS_DIR: Path = _resolve_dir("BOOKS_DIR", "books")
DATA_DIR: Path = _resolve_dir("APP_DATA_DIR", "data")
CHROMA_DB_DIR: Path = _resolve_dir("CHROMA_DB_DIR", "data/chroma_db")
CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "ai_book_assistant")
INDEX_MANIFEST_PATH: Path = CHROMA_DB_DIR / "index_manifest.json"

# ---------------------------------------------------------------------------
# Chunking & Retrieval Defaults (Phase 4 & Phase 7)
# ---------------------------------------------------------------------------
CHUNK_SIZE: int = int(os.getenv("APP_CHUNK_SIZE", "1000"))
CHUNK_OVERLAP: int = int(os.getenv("APP_CHUNK_OVERLAP", "200"))
DEFAULT_TOP_K: int = int(os.getenv("TOP_K", "5"))
DEFAULT_RESPONSE_LANGUAGE: str = os.getenv("RESPONSE_LANGUAGE", "auto").strip().lower()

# ---------------------------------------------------------------------------
# Google Gemini Models (Phase 5)
# ---------------------------------------------------------------------------
GEMINI_EMBED_MODEL: str = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
GEMINI_CHAT_MODEL: str = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
GEMINI_TEMPERATURE: float = float(os.getenv("GEMINI_TEMPERATURE", "0.2"))

# ---------------------------------------------------------------------------
# App Branding
# ---------------------------------------------------------------------------
APP_TITLE: str = "Sultan Bahoo Books Assistant"
APP_SUBTITLE: str = "Your Personal Bilingual Knowledge Library (English & Urdu)"


@dataclass(frozen=True)
class AppSettings:
    """Snapshot of active application settings."""

    books_dir: Path = BOOKS_DIR
    chroma_db_dir: Path = CHROMA_DB_DIR
    collection_name: str = CHROMA_COLLECTION_NAME
    chunk_size: int = CHUNK_SIZE
    chunk_overlap: int = CHUNK_OVERLAP
    top_k: int = DEFAULT_TOP_K
    embed_model: str = GEMINI_EMBED_MODEL
    chat_model: str = GEMINI_CHAT_MODEL


def get_google_api_key() -> str:
    """Return the configured Gemini API key, or empty string if missing/placeholder.

    Checks process environment variables first (respecting test overrides), then
    reads `.env` dynamically so editing `.env` works without restarting Streamlit.
    """
    for var_name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        if var_name in os.environ:
            env_val = os.environ[var_name].strip()
            if env_val == API_KEY_PLACEHOLDER:
                return ""
            if env_val:
                return env_val

    if ENV_FILE.exists():
        values = dotenv_values(ENV_FILE)
        for var_name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
            file_val = (values.get(var_name) or "").strip()
            if file_val and file_val != API_KEY_PLACEHOLDER:
                return file_val
    return ""


def is_api_key_configured() -> bool:
    """Return True when a non-placeholder Gemini API key is present."""
    return bool(get_google_api_key())
