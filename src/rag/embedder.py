"""
src/rag/embedder.py
──────────────────────────────────────────────────────────────────────────────
Generates dense vector embeddings via Ollama's /api/embeddings endpoint.

Design notes:
  • Uses a dedicated embedding model (default: nomic-embed-text) that is
    separate from the chat model, so inference quality is not degraded.
  • Embeddings are L2-normalised before being returned so that
    dot-product similarity equals cosine similarity.
  • A simple in-process LRU cache avoids re-embedding identical strings
    during the same session, reducing latency on repeated queries.
"""

import hashlib
import logging
import math
from functools import lru_cache
from typing import List

import requests

from src.agent.ollama_client import OllamaConnectionError, OllamaResponseError

logger = logging.getLogger(__name__)

# Default embedding model — pull with: ollama pull nomic-embed-text
DEFAULT_EMBED_MODEL = "nomic-embed-text"


def _l2_normalize(vec: List[float]) -> List[float]:
    """Returns a unit-length copy of *vec* (L2 norm = 1)."""
    magnitude = math.sqrt(sum(x * x for x in vec))
    if magnitude == 0.0:
        return vec
    return [x / magnitude for x in vec]


class Embedder:
    """
    Thin wrapper around Ollama's /api/embeddings endpoint.

    Attributes:
        host:         Full URL of the local Ollama daemon.
        model:        Embedding model tag (must be pulled locally).
        timeout:      HTTP request timeout in seconds.
        cache_size:   Maximum number of embeddings held in the LRU cache.
    """

    def __init__(
        self,
        host: str = "http://localhost:11434",
        model: str = DEFAULT_EMBED_MODEL,
        timeout: int = 30,
        cache_size: int = 256,
    ):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        # Build per-instance cache wrapper at construction time
        self._embed_cached = lru_cache(maxsize=cache_size)(self._embed_uncached)

    # ──────────────────────── Internal helpers ────────────────────────────────

    def _embed_uncached(self, text: str) -> tuple:
        """
        Actual HTTP call — returns a tuple (hashable) so lru_cache works.
        Normalises the returned vector before returning.
        """
        try:
            resp = requests.post(
                f"{self.host}/api/embeddings",
                json={"model": self.model, "prompt": text},
                timeout=self.timeout,
            )
        except requests.ConnectionError as exc:
            raise OllamaConnectionError(
                f"Cannot reach Ollama at {self.host}. Is `ollama serve` running?"
            ) from exc
        except requests.Timeout as exc:
            raise OllamaConnectionError(
                f"Embedding request timed out after {self.timeout}s."
            ) from exc

        if resp.status_code != 200:
            raise OllamaResponseError(
                f"Embeddings API returned HTTP {resp.status_code}: {resp.text[:200]}"
            )

        raw_vec: List[float] = resp.json().get("embedding", [])
        if not raw_vec:
            raise OllamaResponseError("Ollama returned an empty embedding vector.")

        normalised = _l2_normalize(raw_vec)
        return tuple(normalised)   # tuple is hashable → lru_cache-compatible

    # ──────────────────────── Public API ─────────────────────────────────────

    def embed(self, text: str) -> List[float]:
        """
        Returns the L2-normalised embedding vector for *text*.

        Identical strings are served from the LRU cache on subsequent calls.
        """
        logger.debug("Embedding text (model=%s, len=%d chars).", self.model, len(text))
        return list(self._embed_cached(text.strip()))

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embeds a list of strings, leveraging the cache for duplicates."""
        return [self.embed(t) for t in texts]

    def dimension(self) -> int:
        """
        Returns the embedding dimensionality by embedding a probe string.
        Useful for initialising vector stores with the correct dimension.
        """
        probe = self.embed("dimension probe")
        return len(probe)
