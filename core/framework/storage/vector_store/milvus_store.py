"""Milvus-backed implementation of the VectorStore protocol.

Collection schema (auto-created if absent):
    hive_tool_results
        id          VARCHAR(64)   primary key
        session_id  VARCHAR(128)  partition key for scoped deletes
        tool_name   VARCHAR(128)
        ref_id      VARCHAR(64)   groups chunks from one upsert call
        chunk_index INT
        text        VARCHAR(8192) the raw chunk text
        embedding   FLOAT_VECTOR(384)
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any

from .chunker import chunk_text
from .embedder import embed, embedding_dim
from .protocol import SearchResult

logger = logging.getLogger(__name__)

_COLLECTION_NAME = "hive_tool_results"
_TEXT_MAX_LEN = 8192


class MilvusVectorStore:
    """Concrete VectorStore backed by a Milvus standalone instance.

    Args:
        host: Milvus host (default ``localhost``).
        port: Milvus port (default ``19530``).
        chunk_size: Max chars per chunk (default 2000).
        overlap: Overlap chars between chunks (default 50).
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 19530,
        chunk_size: int = 2000,
        overlap: int = 50,
    ) -> None:
        self._host = host
        self._port = port
        self._chunk_size = chunk_size
        self._overlap = overlap
        self._collection = None  # lazy-initialised

    # ------------------------------------------------------------------
    # Public async interface (VectorStore protocol)
    # ------------------------------------------------------------------

    async def upsert(
        self,
        session_id: str,
        tool_name: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Chunk, embed, and insert *content* into Milvus.

        Returns a ``ref_id`` that groups all chunks from this call.
        The agent stores this ID in its context so it can later issue
        a focused ``semantic_search`` query.
        """
        ref_id = uuid.uuid4().hex[:16]
        chunks = chunk_text(content, chunk_size=self._chunk_size, overlap=self._overlap)
        if not chunks:
            return ref_id

        # Embed on a thread — SentenceTransformer is CPU-bound.
        vectors = await asyncio.to_thread(embed, chunks)

        def _insert() -> None:
            col = self._get_collection()
            rows = []
            for i, (chunk, vec) in enumerate(zip(chunks, vectors)):
                rows.append({
                    "id": f"{ref_id}_{i}",
                    "session_id": session_id,
                    "tool_name": tool_name,
                    "ref_id": ref_id,
                    "chunk_index": i,
                    "text": chunk[:_TEXT_MAX_LEN],
                    "embedding": vec,
                })
            col.insert(rows)
            col.flush()

        await asyncio.to_thread(_insert)
        logger.info(
            "Upserted %d chunks for tool=%s session=%s ref=%s",
            len(chunks), tool_name, session_id[:16], ref_id,
        )
        return ref_id

    async def search(
        self,
        session_id: str,
        query: str,
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Return the *top_k* most relevant chunks for *query*.

        Search is scoped to *session_id* so agents never see data from
        other sessions.
        """
        query_vec = await asyncio.to_thread(embed, [query])

        def _search() -> list[SearchResult]:
            col = self._get_collection()
            col.load()
            results = col.search(
                data=query_vec,
                anns_field="embedding",
                param={"metric_type": "IP", "params": {"nprobe": 10}},
                limit=top_k,
                expr=f'session_id == "{session_id}"',
                output_fields=["text", "tool_name", "chunk_index", "ref_id"],
            )
            hits: list[SearchResult] = []
            for hit in results[0]:
                hits.append(SearchResult(
                    chunk_text=hit.entity.get("text", ""),
                    tool_name=hit.entity.get("tool_name", ""),
                    score=float(hit.score),
                    chunk_index=hit.entity.get("chunk_index", 0),
                    ref_id=hit.entity.get("ref_id", ""),
                ))
            return hits

        return await asyncio.to_thread(_search)

    async def delete_session(self, session_id: str) -> None:
        """Delete all vectors for *session_id* (called on session teardown)."""
        def _delete() -> None:
            col = self._get_collection()
            col.delete(expr=f'session_id == "{session_id}"')
            col.flush()
            logger.info("Deleted vectors for session %s", session_id[:16])

        await asyncio.to_thread(_delete)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_collection(self):
        """Return the Milvus Collection, creating it if it doesn't exist."""
        if self._collection is not None:
            return self._collection

        try:
            from pymilvus import (  # type: ignore[import]
                Collection,
                CollectionSchema,
                DataType,
                FieldSchema,
                connections,
                utility,
            )
        except ImportError as exc:
            raise ImportError(
                "pymilvus is required for MilvusVectorStore. "
                "Install it with: uv pip install 'framework[vector]'"
            ) from exc

        connections.connect(host=self._host, port=str(self._port))

        dim = embedding_dim()

        if not utility.has_collection(_COLLECTION_NAME):
            fields = [
                FieldSchema("id", DataType.VARCHAR, max_length=80, is_primary=True),
                FieldSchema("session_id", DataType.VARCHAR, max_length=128),
                FieldSchema("tool_name", DataType.VARCHAR, max_length=128),
                FieldSchema("ref_id", DataType.VARCHAR, max_length=64),
                FieldSchema("chunk_index", DataType.INT32),
                FieldSchema("text", DataType.VARCHAR, max_length=_TEXT_MAX_LEN),
                FieldSchema("embedding", DataType.FLOAT_VECTOR, dim=dim),
            ]
            schema = CollectionSchema(fields, description="Hive agent tool result chunks")
            col = Collection(_COLLECTION_NAME, schema)

            # IVF_FLAT index — fast for local single-node Milvus.
            col.create_index(
                "embedding",
                {"index_type": "IVF_FLAT", "metric_type": "IP", "params": {"nlist": 128}},
            )
            logger.info("Created Milvus collection '%s' (dim=%d)", _COLLECTION_NAME, dim)
        else:
            col = Collection(_COLLECTION_NAME)

        self._collection = col
        return col
