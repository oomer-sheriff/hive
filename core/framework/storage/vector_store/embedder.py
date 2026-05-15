"""Embedding model wrapper for the vector store.

Uses sentence-transformers locally (no API key required). The model is
loaded lazily and cached as a module-level singleton so multiple
MilvusVectorStore instances in the same process share one loaded model.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_EMBEDDING_DIM = 384

# Module-level cache — loaded once per process.
_model = None


def _get_model():
    """Return the cached SentenceTransformer, loading it on first call."""
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for the vector store. "
                "Install it with: uv pip install 'framework[vector]'"
            ) from exc
        logger.info("Loading sentence-transformers model '%s' …", _MODEL_NAME)
        _model = SentenceTransformer(_MODEL_NAME)
        logger.info("Embedding model loaded (dim=%d)", _EMBEDDING_DIM)
    return _model


def embed(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts. Returns a list of 384-dim float vectors.

    Runs synchronously — call from a thread if you need async (the
    MilvusVectorStore uses asyncio.to_thread for this).
    """
    model = _get_model()
    vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    return [v.tolist() for v in vectors]


def embedding_dim() -> int:
    """Return the dimensionality of the embedding vectors."""
    return _EMBEDDING_DIM
