"""Centralized configuration for AI Book Assistant.

Loads settings from `.env` using `python-dotenv`. Never hardcodes API keys.
"""

from __future__ import annotations

import importlib.util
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


def _sync_streamlit_secrets_to_env() -> None:
    """Propagate top-level Streamlit Cloud secrets into `os.environ` at startup."""
    try:
        from streamlit.runtime import exists as st_runtime_exists

        if not st_runtime_exists():
            return
        import streamlit as st

        for key, val in st.secrets.items():
            if not isinstance(val, (str, int, float, bool)):
                continue
            cleaned = str(val).strip()
            if key in ("GOOGLE_API_KEY", "GEMINI_API_KEY") and cleaned == API_KEY_PLACEHOLDER:
                continue
            if cleaned:
                os.environ.setdefault(str(key), cleaned)
    except Exception:
        pass


_load_env_without_placeholder()
_sync_streamlit_secrets_to_env()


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
# Stage 2 — Advanced RAG Defaults (Hybrid BM25 + RRF + Reranker + Query Rewrite)
# ---------------------------------------------------------------------------
RETRIEVAL_CANDIDATE_K: int = int(os.getenv("RETRIEVAL_CANDIDATE_K", "30"))
RRF_K: int = int(os.getenv("RRF_K", "60"))
HYBRID_VECTOR_WEIGHT: float = float(os.getenv("HYBRID_VECTOR_WEIGHT", "1.0"))
HYBRID_BM25_WEIGHT: float = float(os.getenv("HYBRID_BM25_WEIGHT", "1.0"))
RERANKER_MODEL: str = os.getenv("RERANKER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
ENABLE_HYBRID_SEARCH: bool = os.getenv("ENABLE_HYBRID_SEARCH", "true").strip().lower() in {
    "1",
    "true",
    "yes",
}
ENABLE_RERANKER: bool = os.getenv("ENABLE_RERANKER", "true").strip().lower() in {
    "1",
    "true",
    "yes",
}
ENABLE_QUERY_REWRITE: bool = os.getenv("ENABLE_QUERY_REWRITE", "true").strip().lower() in {
    "1",
    "true",
    "yes",
}

# ---------------------------------------------------------------------------
# Stage 5 — Agentic RAG & SQLite Memory Defaults
# ---------------------------------------------------------------------------
CONVERSATIONS_DB_PATH: Path = _resolve_dir("CONVERSATIONS_DB_PATH", "data/conversations.db")
AGENT_MAX_ITERATIONS: int = int(os.getenv("AGENT_MAX_ITERATIONS", "10"))
AGENT_MAX_RETRIES: int = int(os.getenv("AGENT_MAX_RETRIES", "1"))
AGENT_MIN_RELEVANCE_SCORE: float = float(os.getenv("AGENT_MIN_RELEVANCE_SCORE", "0.20"))
AGENT_USE_LLM_CLASSIFIER: bool = os.getenv("AGENT_USE_LLM_CLASSIFIER", "false").strip().lower() in {
    "1",
    "true",
    "yes",
}
AGENT_USE_LLM_GROUNDEDNESS: bool = os.getenv("AGENT_USE_LLM_GROUNDEDNESS", "false").strip().lower() in {
    "1",
    "true",
    "yes",
}

# ---------------------------------------------------------------------------
# Embedding & Local OCR Settings (Multilingual Urdu + English)
# ---------------------------------------------------------------------------
EMBEDDING_BACKEND: str = os.getenv("EMBEDDING_BACKEND", "local").strip().lower()
LOCAL_EMBED_MODEL: str = os.getenv("LOCAL_EMBED_MODEL", "intfloat/multilingual-e5-small")

GEMINI_EMBED_MODEL: str = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
GEMINI_CHAT_MODEL: str = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
GEMINI_TEMPERATURE: float = float(os.getenv("GEMINI_TEMPERATURE", "0.2"))

OCR_CACHE_DIR: Path = _resolve_dir("OCR_CACHE_DIR", "data/ocr_cache")
IS_CLOUD_ENV: bool = (
    os.getenv("CLOUD_MODE", "").strip().lower() in {"1", "true", "yes"}
    or bool(os.getenv("STREAMLIT_SHARING_MODE"))
    or Path("/mount/src").exists()
)
ENABLE_LOCAL_OCR: bool = (
    False
    if IS_CLOUD_ENV
    else os.getenv("ENABLE_LOCAL_OCR", "true").strip().lower() in {"1", "true", "yes"}
)
OCR_DPI: int = int(os.getenv("OCR_DPI", "150"))
OCR_MAX_NEW_PAGES: int = (
    0 if IS_CLOUD_ENV else int(os.getenv("OCR_MAX_NEW_PAGES", "15"))  # 0=cache-only, <0=unlimited
)


def local_embeddings_available() -> bool:
    """Return True when PyTorch/SentenceTransformers is installed for local embeddings."""
    return importlib.util.find_spec("sentence_transformers") is not None
OCR_CACHE_FLUSH_EVERY: int = max(1, int(os.getenv("OCR_CACHE_FLUSH_EVERY", "1")))
OCR_MAX_IMAGE_SIDE: int = max(400, int(os.getenv("OCR_MAX_IMAGE_SIDE", "1100")))
OCR_PAUSE_SECONDS: float = max(0.0, float(os.getenv("OCR_PAUSE_SECONDS", "0.0")))
OCR_RETRY_FAILED_PAGES: bool = os.getenv("OCR_RETRY_FAILED_PAGES", "true").strip().lower() in {
    "1",
    "true",
    "yes",
}

# ---------------------------------------------------------------------------
# Laptop CPU-Only Resource Limits (Thread & Batch Controls)
# ---------------------------------------------------------------------------
CPU_THREADS: int = max(1, int(os.getenv("CPU_THREADS", "2")))
EMBED_BATCH_SIZE: int = max(1, int(os.getenv("EMBED_BATCH_SIZE", "8")))
CHROMA_ADD_BATCH_SIZE: int = max(1, int(os.getenv("CHROMA_ADD_BATCH_SIZE", "16")))
RERANK_BATCH_SIZE: int = max(1, int(os.getenv("RERANK_BATCH_SIZE", "8")))


def apply_cpu_resource_limits(
    threads: int | None = None,
    apply_torch: bool = False,
) -> int:
    """Enforce bounded CPU thread counts and disable noisy tokenizer parallelism."""
    detected = os.cpu_count() or 2
    effective = min(max(1, threads if threads is not None else CPU_THREADS), detected)

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = str(effective)

    if apply_torch:
        try:
            import torch

            torch.set_num_threads(effective)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
        except Exception:
            pass
    return effective


apply_cpu_resource_limits(apply_torch=False)

# ---------------------------------------------------------------------------
# App Branding
# ---------------------------------------------------------------------------
APP_TITLE: str = "Books Assistant RAG System"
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


def _read_streamlit_secret(var_name: str) -> str:
    """Safely read a secret when running inside a live Streamlit runtime."""
    try:
        from streamlit.runtime import exists as st_runtime_exists

        if not st_runtime_exists():
            return ""
        import streamlit as st

        val = st.secrets.get(var_name, "")
        return str(val).strip() if val else ""
    except Exception:
        return ""


def get_google_api_key() -> str:
    """Return the configured Gemini API key, or empty string if missing/placeholder.

    Checks process environment variables first (respecting test overrides), then
    reads `.env` dynamically, and finally checks `st.secrets` for Streamlit Cloud.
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

    for var_name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        sec_val = _read_streamlit_secret(var_name)
        if sec_val and sec_val != API_KEY_PLACEHOLDER:
            return sec_val
    return ""


def is_api_key_configured() -> bool:
    """Return True when a non-placeholder Gemini API key is present."""
    return bool(get_google_api_key())
