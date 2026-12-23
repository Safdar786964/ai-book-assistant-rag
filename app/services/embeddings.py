"""Google Gemini embeddings integration via LangChain."""

from __future__ import annotations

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


def get_embeddings_model(
    model: str | None = None,
    api_key: str | None = None,
) -> Embeddings:
    """Return a configured `GoogleGenerativeAIEmbeddings` instance (`gemini-embedding-001`)."""
    resolved_key = (api_key if api_key is not None else config.get_google_api_key()).strip()
    if not resolved_key or resolved_key == config.API_KEY_PLACEHOLDER:
        raise MissingAPIKeyError()

    target_model = model or config.GEMINI_EMBED_MODEL
    return GoogleGenerativeAIEmbeddings(
        model=target_model,
        api_key=resolved_key,
    )
