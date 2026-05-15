"""Vector store package for Hive framework.

Provides semantic storage and retrieval of large tool results,
replacing the local-disk file spillover (Pointer Pattern) with
a Milvus-backed vector database.

Usage::

    from framework.storage.vector_store import MilvusVectorStore

    store = MilvusVectorStore(host="localhost", port=19530)
    ref_id = await store.upsert(session_id, "web_search", large_text)
    results = await store.search(session_id, "what were the key findings?")
    await store.delete_session(session_id)  # called on session teardown
"""

from .milvus_store import MilvusVectorStore
from .protocol import SearchResult, VectorStore

__all__ = ["MilvusVectorStore", "SearchResult", "VectorStore"]
