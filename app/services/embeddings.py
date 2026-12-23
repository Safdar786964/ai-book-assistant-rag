"""Multilingual embeddings integration (Local E5/BGE-M3 + optional Google Gemini).

Defaults to a free, local, CPU-friendly multilingual model
(`intfloat/multilingual-e5-small`) so Urdu and English books can be indexed
with zero API rate limits or paid quotas.
"""

from __future__ import annotations

from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app import config


class MissingAPIKeyError(RuntimeError):
    """Raised when GOOGLE_API_KEY is missing or still set to the placeholder."""

    def __init__(self, message: str | None = None) -> None:
        super().__init__(
            message
            or (
                "Google Gemini API key is not configured. Open `.env` in the project root "
                "and replace `PASTE_YOUR_GEMINI_API_KEY_HERE` with your real `GOOGLE_API_KEY`."
            )
        )


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device="cpu")


class MultilingualLocalEmbeddings(Embeddings):
    """LangChain-compatible wrapper around local SentenceTransformer multilingual models."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or config.LOCAL_EMBED_MODEL
        self._is_e5 = "e5" in self.model_name.lower()

    def _format_docs(self, texts: list[str]) -> list[str]:
        if self._is_e5:
            return [f"passage: {t}" for t in texts]
        return texts

    def _format_query(self, text: str) -> str:
        if self._is_e5:
            return f"query: {text}"
        return text

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = _load_sentence_transformer(self.model_name)
        vectors = model.encode(
            self._format_docs(texts),
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        model = _load_sentence_transformer(self.model_name)
        vec = model.encode(
            self._format_query(text),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vec.tolist()


def get_active_embedding_spec(
    backend: str | None = None,
    model: str | None = None,
) -> tuple[str, str]:
    """Return `(backend_name, model_name)` for manifest & collection compatibility."""
    selected = (backend or config.EMBEDDING_BACKEND or "local").strip().lower()
    if selected == "gemini":
        return ("gemini", model or config.GEMINI_EMBED_MODEL)
    return ("local", model or config.LOCAL_EMBED_MODEL)


def get_embeddings_model(
    model: str | None = None,
    api_key: str | None = None,
    backend: str | None = None,
) -> Embeddings:
    """Return the configured multilingual embedding model (`local` E5 by default, or `gemini`)."""
    selected_backend, target_model = get_active_embedding_spec(backend=backend, model=model)

    if selected_backend == "local":
        return MultilingualLocalEmbeddings(model_name=target_model)

    if selected_backend == "gemini":
        resolved_key = (api_key if api_key is not None else config.get_google_api_key()).strip()
        if not resolved_key or resolved_key == config.API_KEY_PLACEHOLDER:
            raise MissingAPIKeyError()
        return GoogleGenerativeAIEmbeddings(
            model=target_model,
            api_key=resolved_key,
        )

    raise ValueError(
        f"Unsupported EMBEDDING_BACKEND '{selected_backend}'. Expected 'local' or 'gemini'."
    )
