"""Pluggable embedding providers for Hermes.

Defines protocols for embedding providers and implementations using
sentence-transformers (local) or OpenAI (API). The active provider is
selected via env vars:

    EMBEDDING_PROVIDER        (default: auto-detect — "openai" if API key present,
                               else "sentence-transformers")
    EMBEDDING_MODEL           (default depends on provider)
    EMBEDDING_PROVIDER_VISUAL (comma-separated list of visual providers to load,
                               e.g. "jepa,clip")
"""

from __future__ import annotations

import asyncio
from importlib.util import find_spec
import logging
import threading
from typing import Any, Protocol, runtime_checkable

import httpx
from logos_config import get_env_value

logger = logging.getLogger(__name__)


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Base protocol for all embedding providers."""

    @property
    def dimension(self) -> int: ...

    @property
    def model_name(self) -> str: ...


@runtime_checkable
class TextEmbeddingProvider(EmbeddingProvider, Protocol):
    """Protocol for text embedding providers."""

    async def embed(self, text: str) -> list[float]: ...

    async def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


@runtime_checkable
class VisualEmbeddingProvider(EmbeddingProvider, Protocol):
    """Protocol for visual (image/video) embedding providers."""

    async def embed(self, media: bytes, media_type: str) -> list[float]: ...

    async def embed_batch(
        self, media_list: list[bytes], media_type: str
    ) -> list[list[float]]: ...


class SentenceTransformerProvider:
    """Local provider using sentence-transformers."""

    def __init__(self, model: str = "all-MiniLM-L6-v2") -> None:
        self._model_name = model
        self._model: Any = None
        self._model_lock = threading.RLock()

    def _load(self) -> Any:
        with self._model_lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading sentence-transformers model: %s", self._model_name)
                self._model = SentenceTransformer(self._model_name)
                logger.info("Embedding model loaded (dim=%d)", self.dimension)
            return self._model

    def _encode(self, texts: str | list[str]) -> Any:
        with self._model_lock:
            return self._load().encode(texts)

    @property
    def dimension(self) -> int:
        model = self._load()
        dim: int = model.get_sentence_embedding_dimension()
        return dim

    @property
    def model_name(self) -> str:
        return self._model_name

    async def embed(self, text: str) -> list[float]:
        vec = await asyncio.to_thread(self._encode, text)
        result: list[float] = vec.tolist()
        return result

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        vecs = await asyncio.to_thread(self._encode, texts)
        return [v.tolist() for v in vecs]


class OpenAIEmbeddingProvider:
    """OpenAI Embeddings API provider."""

    # Default dimensions per model. text-embedding-3-small/large support the
    # `dimensions` param; ada-002 is fixed at 1536.
    _MODEL_DEFAULTS: dict[str, int] = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        dimensions: int | None = None,
    ) -> None:
        self._api_key = api_key
        self._model_name = model
        self._base_url = base_url.rstrip("/")
        # If caller specifies dimensions, use it; otherwise use native default.
        self._dimension = dimensions or self._MODEL_DEFAULTS.get(model, 1536)
        self._timeout = httpx.Timeout(30.0)
        logger.info(
            "OpenAI embedding provider: model=%s, dim=%d", model, self._dimension
        )

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    async def embed(self, text: str) -> list[float]:
        payload: dict[str, Any] = {
            "model": self._model_name,
            "input": text,
        }
        # Only pass dimensions for models that support it (3-small, 3-large).
        if self._model_name != "text-embedding-ada-002":
            payload["dimensions"] = self._dimension

        url = f"{self._base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()

        data = response.json()
        result: list[float] = data["data"][0]["embedding"]
        return result

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts in a single API call."""
        if not texts:
            return []

        payload: dict[str, Any] = {
            "model": self._model_name,
            "input": texts,
        }
        if self._model_name != "text-embedding-ada-002":
            payload["dimensions"] = self._dimension

        url = f"{self._base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()

        data = response.json()
        # OpenAI returns embeddings sorted by index
        sorted_items = sorted(data["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in sorted_items]


# ---------------------------------------------------------------------------
# Singleton accessors
# ---------------------------------------------------------------------------
_provider: TextEmbeddingProvider | None = None
_visual_providers: dict[str, VisualEmbeddingProvider] | None = None


def _detect_backend() -> str:
    """Auto-detect the best available backend."""
    explicit = get_env_value("EMBEDDING_PROVIDER")
    if explicit:
        return str(explicit).strip().lower()
    # Prefer OpenAI if an API key is available.
    has_key = get_env_value("HERMES_LLM_API_KEY") or get_env_value("OPENAI_API_KEY")
    if has_key:
        return "openai"
    return "sentence-transformers"


def text_embeddings_configured() -> bool:
    """An explicit model must be tried even if its installation is broken."""
    return bool(
        get_env_value("EMBEDDING_PROVIDER")
        or get_env_value("EMBEDDING_MODEL")
        or _detect_backend() != "sentence-transformers"
        or find_spec("sentence_transformers") is not None
    )


def get_embedding_provider() -> TextEmbeddingProvider:
    """Return the configured text embedding provider (lazy singleton)."""
    global _provider
    if _provider is not None:
        return _provider

    backend = _detect_backend()

    if backend == "openai":
        api_key = get_env_value("HERMES_LLM_API_KEY") or get_env_value("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OpenAI embedding provider selected but no API key found "
                "in HERMES_LLM_API_KEY or OPENAI_API_KEY."
            )
        model = (
            get_env_value("EMBEDDING_MODEL", default="text-embedding-3-small")
            or "text-embedding-3-small"
        )
        base_url = (
            get_env_value("HERMES_LLM_BASE_URL", default="https://api.openai.com/v1")
            or "https://api.openai.com/v1"
        )
        dim_str = get_env_value("LOGOS_EMBEDDING_DIM")
        dimensions = int(dim_str) if dim_str else None
        _provider = OpenAIEmbeddingProvider(
            api_key=api_key,
            model=model,
            base_url=base_url,
            dimensions=dimensions,
        )
    elif backend == "sentence-transformers":
        model = (
            get_env_value("EMBEDDING_MODEL", default="all-MiniLM-L6-v2")
            or "all-MiniLM-L6-v2"
        )
        _provider = SentenceTransformerProvider(model=model)
    else:
        raise ValueError(f"Unknown EMBEDDING_PROVIDER: {backend!r}")

    return _provider


def get_visual_embedding_providers() -> dict[str, VisualEmbeddingProvider]:
    """Return configured visual embedding providers (lazy singleton).

    Reads ``EMBEDDING_PROVIDER_VISUAL`` (comma-separated provider names).
    Supported names: ``jepa``, ``clip``.  Missing optional dependencies are
    logged as warnings rather than raising.
    """
    global _visual_providers
    if _visual_providers is not None:
        return _visual_providers

    result: dict[str, VisualEmbeddingProvider] = {}

    raw = get_env_value("EMBEDDING_PROVIDER_VISUAL") or ""
    names = [n.strip().lower() for n in raw.split(",") if n.strip()]

    for name in names:
        if name == "jepa":
            try:
                from hermes.visual_providers.jepa_provider import JEPAVisualProvider

                result["jepa"] = JEPAVisualProvider()
                logger.info("Loaded visual provider: jepa")
            except Exception as exc:
                logger.warning("jepa visual provider unavailable: %s", exc)
        elif name == "clip":
            try:
                from hermes.visual_providers.clip_provider import CLIPVisualProvider

                result["clip"] = CLIPVisualProvider()
                logger.info("Loaded visual provider: clip")
            except Exception as exc:
                logger.warning("clip visual provider unavailable: %s", exc)
        else:
            logger.warning("Unknown visual provider name: %r — skipping", name)

    _visual_providers = result
    return _visual_providers
