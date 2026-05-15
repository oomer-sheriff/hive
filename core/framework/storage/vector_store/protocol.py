"""Protocol definition for the VectorStore abstraction.

Defines the interface that any vector store backend (Milvus, pgvector,
Pinecone, etc.) must implement. Keeps the agent loop decoupled from the
concrete storage technology.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass
class SearchResult:
    """A single retrieved chunk from the vector store."""

    chunk_text: str
    tool_name: str
    score: float  # cosine similarity, higher is better
    chunk_index: int
    ref_id: str  # the parent upsert reference ID


@runtime_checkable
class VectorStore(Protocol):
    """Interface for semantic storage and retrieval of tool results."""

    async def upsert(
        self,
        session_id: str,
        tool_name: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Chunk, embed, and store *content*. Returns an opaque reference ID."""
        ...

    async def search(
        self,
        session_id: str,
        query: str,
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Embed *query* and return the top_k most semantically relevant chunks."""
        ...

    async def delete_session(self, session_id: str) -> None:
        """Delete all vectors belonging to *session_id* (called on session teardown)."""
        ...
