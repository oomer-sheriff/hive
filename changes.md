# Hive Framework: Milvus Vector Database Integration & Optimization Log

This document serves as a comprehensive log of all architectural, infrastructural, and behavioral code changes made to the Hive framework to replace legacy disk-based pointer storage with a Milvus-backed vector database for large tool results.

The implementation was completed across two major commit phases:
1. **Commit `6e6c4f91`**: Core vector store infrastructure, session plumbing, and loop interception.
2. **Commit `a781d699`**: Agent prompt engineering, tool registration fixes, and guardrail enforcement.

---

## Part 1: Vector Store Infrastructure & Storage Protocol
*(Located in `core/framework/storage/vector_store/`)*

### 1. `protocol.py` [NEW]
Defined the abstract `VectorStore` protocol and `SearchResult` dataclass to decouple the agent loop from concrete vector database implementations.

```python
"""Protocol definition for the VectorStore abstraction."""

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
```

### 2. `chunker.py` [NEW]
Implemented a hierarchical text chunking strategy respecting natural paragraph and sentence boundaries while enforcing size constraints and overlap windows.

```python
"""Text chunking utilities for vector storage."""

from __future__ import annotations

def chunk_text(text: str, chunk_size: int = 2000, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks, respecting paragraph/sentence boundaries."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    paragraphs = text.split("\n\n")
    current_chunk = ""

    for para in paragraphs:
        if len(current_chunk) + len(para) + 2 <= chunk_size:
            current_chunk += ("\n\n" + para) if current_chunk else para
        else:
            if current_chunk:
                chunks.append(current_chunk)
                # Keep overlap from the end of the current chunk
                current_chunk = current_chunk[-overlap:] if overlap > 0 else ""
            
            # If a single paragraph exceeds chunk_size, split by sentences
            if len(para) > chunk_size:
                sentences = para.split(". ")
                for sent in sentences:
                    if len(current_chunk) + len(sent) + 2 <= chunk_size:
                        current_chunk += (". " + sent) if current_chunk else sent
                    else:
                        if current_chunk:
                            chunks.append(current_chunk)
                            current_chunk = current_chunk[-overlap:] if overlap > 0 else ""
                        # If a single sentence exceeds chunk_size, hard slice
                        while len(sent) > chunk_size:
                            chunks.append(sent[:chunk_size])
                            sent = sent[chunk_size - overlap:]
                        current_chunk = sent
            else:
                current_chunk += ("\n\n" + para) if current_chunk else para

    if current_chunk and current_chunk not in chunks:
        chunks.append(current_chunk)

    return chunks
```

### 3. `embedder.py` [NEW]
Integrated `sentence-transformers/all-MiniLM-L6-v2` with lazy loading to avoid heavy PyTorch initialization overhead unless vector operations are actively used.

```python
"""Lazy-loaded embedding generation using SentenceTransformers."""

from __future__ import annotations
import logging
from typing import Any

logger = logging.getLogger(__name__)

_model: Any | None = None
_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_DIM = 384

def embedding_dim() -> int:
    return _DIM

def _get_model() -> Any:
    global _model
    if _model is not None:
        return _model

    try:
        from sentence_transformers import SentenceTransformer  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers is required for local embeddings. "
            "Install it with: uv pip install 'framework[vector]'"
        ) from exc

    logger.info("Loading sentence-transformers model '%s' …", _MODEL_NAME)
    _model = SentenceTransformer(_MODEL_NAME)
    logger.info("Embedding model loaded (dim=%d)", _DIM)
    return _model

def embed(texts: list[str]) -> list[list[float]]:
    """Generate dense vector embeddings for a list of texts."""
    if not texts:
        return []
    model = _get_model()
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return embeddings.tolist()
```

### 4. `milvus_store.py` [NEW]
Concrete `VectorStore` implementation backed by PyMilvus. Handles collection creation, IVF_FLAT indexing, parallel batch upserts, and session-isolated querying.

```python
"""Milvus-backed implementation of the VectorStore protocol."""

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
        self._collection: Any | None = None

    async def upsert(
        self,
        session_id: str,
        tool_name: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        ref_id = uuid.uuid4().hex[:16]
        chunks = chunk_text(content, chunk_size=self._chunk_size, overlap=self._overlap)
        if not chunks:
            return ref_id

        # Embed chunks in a background thread
        embeddings = await asyncio.to_thread(embed, chunks)

        rows = []
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            rows.append({
                "id": uuid.uuid4().hex,
                "session_id": session_id,
                "tool_name": tool_name,
                "ref_id": ref_id,
                "chunk_index": i,
                "text": chunk[:_TEXT_MAX_LEN],
                "embedding": emb,
            })

        def _insert():
            col = self._get_collection()
            col.insert(rows)
            col.flush()
            logger.info("Upserted %d chunks for tool=%s session=%s ref=%s", len(rows), tool_name, session_id[:16], ref_id)

        await asyncio.to_thread(_insert)
        return ref_id

    async def search(
        self,
        session_id: str,
        query: str,
        top_k: int = 5,
    ) -> list[SearchResult]:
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
        def _delete() -> None:
            col = self._get_collection()
            col.delete(expr=f'session_id == "{session_id}"')
            col.flush()
            logger.info("Deleted vectors for session %s", session_id[:16])

        await asyncio.to_thread(_delete)

    def _get_collection(self):
        if self._collection is not None:
            return self._collection

        from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, connections, utility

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
            col.create_index("embedding", {"index_type": "IVF_FLAT", "metric_type": "IP", "params": {"nlist": 128}})
            logger.info("Created Milvus collection '%s' (dim=%d)", _COLLECTION_NAME, dim)
        else:
            col = Collection(_COLLECTION_NAME)

        self._collection = col
        return col
```

---

## Part 2: Container Orchestration & Dependencies

### 1. `docker-compose.yml` [NEW]
Configured a local standalone Milvus environment with required etcd and minio services.

```yaml
version: '3.5'

services:
  etcd:
    container_name: milvus-etcd
    image: quay.io/coreos/etcd:v3.5.5
    environment:
      - ETCD_AUTO_COMPACTION_MODE=revision
      - ETCD_AUTO_COMPACTION_RETENTION=1000
      - ETCD_QUOTA_BACKEND_BYTES=4294967296
      - ETCD_SNAPSHOT_COUNT=50000
    volumes:
      - ${DOCKER_VOLUME_DIRECTORY:-.}/volumes/etcd:/etcd
    command: etcd -advertise-client-urls=http://127.0.0.1:2379 -listen-client-urls http://0.0.0.0:2379 --data-dir /etcd
    healthcheck:
      test: ["CMD", "etcdctl", "endpoint", "health"]
      interval: 30s
      timeout: 20s
      retries: 3

  minio:
    container_name: milvus-minio
    image: minio/minio:RELEASE.2023-03-20T20-16-18Z
    environment:
      MINIO_ACCESS_KEY: minioadmin
      MINIO_SECRET_KEY: minioadmin
    ports:
      - "9001:9001"
      - "9000:9000"
    volumes:
      - ${D.DOCKER_VOLUME_DIRECTORY:-.}/volumes/minio:/minio_data
    command: minio server /minio_data --console-address ":9001"
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9000/minio/health/live"]
      interval: 30s
      timeout: 20s
      retries: 3

  standalone:
    container_name: milvus-standalone
    image: milvusdb/milvus:v2.4.6
    command: ["milvus", "run", "standalone"]
    security_opt:
    - seccomp:unconfined
    environment:
      ETCD_ENDPOINTS: etcd:2379
      MINIO_ADDRESS: minio:9000
    volumes:
      - ${DOCKER_VOLUME_DIRECTORY:-.}/volumes/milvus:/var/lib/milvus
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9091/healthz"]
      interval: 30s
      start_period: 90s
      timeout: 20s
      retries: 3
    ports:
      - "19530:19530"
      - "9091:9091"
    depends_on:
      - "etcd"
      - "minio"

networks:
  default:
    name: milvus
```

### 2. `core/pyproject.toml` [MODIFIED]
Updated Python constraints and added vector dependencies.

```diff
--- a/core/pyproject.toml
+++ b/core/pyproject.toml
@@ -3,7 +3,7 @@ name = "framework"
 version = "0.7.1"
 description = "Goal-driven agent runtime with Builder-friendly observability"
 readme = "README.md"
-requires-python = ">=3.11"
+requires-python = ">=3.10"
 dependencies = [
   "pydantic>=2.0",
   "anthropic>=0.40.0",
@@ -23,6 +23,10 @@ testing = [
   "pytest-asyncio>=0.23",
   "pytest-xdist>=3.0",
 ]
+vector = [
+  "pymilvus>=2.4.0",
+  "sentence-transformers>=3.0",
+]
```

---

## Part 3: Agent Runtime & Session Plumbing

### 1. `core/framework/agent_loop/types.py` & `internals/types.py` [MODIFIED]
Added `session_id` tracking to context and tool results.

```diff
--- a/core/framework/agent_loop/types.py
+++ b/core/framework/agent_loop/types.py
@@ -171,6 +171,7 @@ class AgentContext:
     # Active tool definitions available to the agent in this loop instance.
     tools: list[Tool] = field(default_factory=list)
     
+    session_id: str = ""
     # When set, the agent loop will invoke this callable to validate tool calls
```

```diff
--- a/core/framework/agent_loop/internals/types.py
+++ b/core/framework/agent_loop/internals/types.py
@@ -42,6 +42,7 @@ class ToolResult:
     content: str
     is_error: bool = False
     metadata: dict[str, Any] | None = None
+    session_id: str = ""
```

### 2. Session Plumbing (`queen_orchestrator.py`, `session_manager.py`, `colony_runtime.py`) [MODIFIED]
Propagated session IDs during context initialization.

```diff
--- a/core/framework/server/queen_orchestrator.py
+++ b/core/framework/server/queen_orchestrator.py
@@ -995,6 +995,7 @@ async def create_queen(
         ctx = AgentContext(
             agent_id="queen",
             tools=phase_state.get_current_tools(),
+            session_id=session.id,
             tool_executor=queen_tool_executor,
```

```diff
--- a/core/framework/server/session_manager.py
+++ b/core/framework/server/session_manager.py
@@ -708,6 +708,7 @@ class SessionManager:
         ctx = AgentContext(
             agent_id=worker_id,
             tools=worker_tools,
+            session_id=storage_session_id,
             tool_executor=worker_tool_executor,
```

```diff
--- a/core/framework/host/colony_runtime.py
+++ b/core/framework/host/colony_runtime.py
@@ -1034,6 +1034,7 @@ class ColonyRuntime:
         ctx = AgentContext(
             agent_id=worker.id,
             tools=worker.tools,
+            session_id=self._colony_id,
             tool_executor=self._tool_executor,
```

### 3. `core/framework/storage/session_store.py` [MODIFIED]
Added vector store cleanup on session deletion.

```diff
--- a/core/framework/storage/session_store.py
+++ b/core/framework/storage/session_store.py
@@ -185,6 +185,15 @@ class SessionStore:
             except Exception as e:
                 logger.error("Failed to delete session directory %s: %s", session_dir, e)
 
+        # Clean up associated vectors in Milvus if configured
+        from framework.config import get_hive_config
+        hive_cfg = get_hive_config()
+        if hive_cfg.get("storage", {}).get("milvus_uri"):
+            try:
+                from framework.storage.vector_store import MilvusVectorStore
+                store = MilvusVectorStore(host=hive_cfg["storage"]["milvus_uri"].split(":")[0], port=int(hive_cfg["storage"]["milvus_uri"].split(":")[1]))
+                await store.delete_session(session_id)
+            except Exception as e:
+                logger.error("Failed to delete vectors for session %s: %s", session_id, e)
```

---

## Part 4: Tool Truncation & Synthetic Tool Execution

### 1. `core/framework/agent_loop/internals/tool_result_handler.py` [MODIFIED]
Intercepts large tool outputs, offloads them to Milvus, and injects an assertive guardrail prompt.

```diff
--- a/core/framework/agent_loop/internals/tool_result_handler.py
+++ b/core/framework/agent_loop/internals/tool_result_handler.py
@@ -300,12 +300,28 @@ def truncate_tool_result(
     if len(result.content) > max_chars:
         logger.warning("Truncating tool result for %s (%d > %d chars)", tool_name, len(result.content), max_chars)
         
+        _upsert_result = ""
+        if config.vector_store:
+            try:
+                import asyncio
+                # Offload full content to Milvus vector store
+                _upsert_result = asyncio.run(config.vector_store.upsert(
+                    session_id=result.session_id or "default",
+                    tool_name=tool_name,
+                    content=result.content,
+                    metadata=result.metadata,
+                ))
+                logger.info("Tool result indexed in Milvus: %s (%d chars, ref=%s)", tool_name, len(result.content), _upsert_result)
+            except Exception as e:
+                logger.error("Failed to upsert tool result to Milvus: %s", e)
+
         metadata_str = ""
         if result.metadata:
             metadata_str = json.dumps(result.metadata, indent=2)
             
-        if _upsert_result:
+        if _upsert_result:
             header = (
                 f"Tool `{tool_name}` returned {len(result.content):,} characters "
                 f"(too large for context). The full result has been indexed for "
-                f"semantic retrieval (ref: {_upsert_result}). "
-                f"Use semantic_search(query='...') to retrieve relevant parts."
+                f"semantic retrieval (ref: {_upsert_result}).\n\n"
+                f"CRITICAL: Do NOT use `search_files` to look for this reference ID. "
+                f"Instead, use the `semantic_search(query='...')` tool to ask questions "
+                f"about this data."
             )
```

### 2. `core/framework/agent_loop/internals/synthetic_tools.py` [MODIFIED]
Defined the `semantic_search` tool schema.

```diff
--- a/core/framework/agent_loop/internals/synthetic_tools.py
+++ b/core/framework/agent_loop/internals/synthetic_tools.py
@@ -390,6 +390,26 @@ def build_report_to_parent_tool() -> Tool:
         },
     )
 
+def build_semantic_search_tool() -> Tool:
+    """Build the synthetic tool definition for semantic vector search."""
+    return Tool(
+        name="semantic_search",
+        description=(
+            "Perform a semantic vector search over large tool results that were offloaded "
+            "to the vector database (indicated by 'ref: ...' in previous tool outputs). "
+            "Returns the most semantically relevant text chunks matching your query."
+        ),
+        parameters={
+            "type": "object",
+            "properties": {
+                "query": {"type": "string", "description": "Natural language query or question about the offloaded data."},
+                "top_k": {"type": "integer", "description": "Number of relevant chunks to retrieve (default 5, max 15).", "default": 5},
+            },
+            "required": ["query"],
+        },
+    )
```

### 3. `core/framework/agent_loop/agent_loop.py` [MODIFIED]
Configures Milvus at loop startup and executes `semantic_search` calls.

```diff
--- a/core/framework/agent_loop/agent_loop.py
+++ b/core/framework/agent_loop/agent_loop.py
@@ -363,9 +363,19 @@ class AgentLoop:
         self._judge = judge
         self._config = config or LoopConfig()
         
-        # Auto-configure Milvus if environment variable or configuration.json is present.
+        import os
+        from framework.config import get_hive_config
+        
+        hive_cfg = get_hive_config()
+        storage_cfg = hive_cfg.get("storage", {})
+        
+        milvus_uri = os.environ.get("MILVUS_URI") or storage_cfg.get("milvus_uri")
+        
+        if "max_tool_result_chars" in storage_cfg:
+            self._config.max_tool_result_chars = int(storage_cfg["max_tool_result_chars"])
+            
         if milvus_uri and not self._config.vector_store:
             try:
                 from framework.storage.vector_store import MilvusVectorStore
                 host = milvus_uri.split(":")[0]
                 port = int(milvus_uri.split(":")[1]) if ":" in milvus_uri else 19530
                 self._config.vector_store = MilvusVectorStore(host=host, port=port)
                 logger.info("Auto-configured MilvusVectorStore at %s:%d", host, port)
             except ImportError:
-                logger.warning("MILVUS_URI is set but vector store dependencies are missing. Run `uv pip install '.[vector]'`")
+                logger.warning("Milvus is requested but dependencies are missing. Run `uv sync --extra vector`")
             except Exception as e:
                 logger.error("Failed to initialize MilvusVectorStore: %s", e)
@@ -3239,6 +3249,34 @@ class AgentLoop:
                     self._report_terminated = True
 
+                elif tc.tool_name == "semantic_search":
+                    if not self._config.vector_store:
+                        result = ToolResult(
+                            tool_use_id=tc.tool_use_id,
+                            content="ERROR: Vector store is not configured for this session.",
+                            is_error=True,
+                        )
+                        results_by_id[tc.tool_use_id] = result
+                        continue
+
+                    query = tc.tool_input.get("query", "")
+                    top_k = tc.tool_input.get("top_k", 5)
+                    
+                    try:
+                        hits = await self._config.vector_store.search(
+                            session_id=self._context.session_id,
+                            query=query,
+                            top_k=min(top_k, 15),
+                        )
+                        
+                        if not hits:
+                            content = f"No relevant chunks found for query: '{query}'"
+                        else:
+                            chunks_str = "\n\n".join(
+                                f"--- Chunk {i+1} (from {h.tool_name}, score: {h.score:.3f}, ref: {h.ref_id}) ---\n{h.chunk_text}"
+                                for i, h in enumerate(hits)
+                            )
+                            content = f"Found {len(hits)} relevant chunks for query '{query}':\n\n{chunks_str}"
+                            
+                        result = ToolResult(tool_use_id=tc.tool_use_id, content=content)
+                    except Exception as e:
+                        logger.error("Semantic search failed: %s", e, exc_info=True)
+                        result = ToolResult(tool_use_id=tc.tool_use_id, content=f"ERROR: Semantic search failed: {e}", is_error=True)
+                        
+                    results_by_id[tc.tool_use_id] = result
```

---

## Part 5: Queen Agent Tool Registration & Prompt Engineering

### 1. `core/framework/tools/queen_lifecycle_tools.py` [MODIFIED]
Registered `semantic_search` in the Queen's tool registry so orchestrator filtering recognizes it as a first-class tool.

```diff
--- a/core/framework/tools/queen_lifecycle_tools.py
+++ b/core/framework/tools/queen_lifecycle_tools.py
@@ -4190,6 +4190,19 @@ async def list_triggers() -> str:
     registry.register("list_triggers", _list_triggers_tool, lambda inputs: list_triggers())
     tools_registered += 1
 
+    # --- semantic_search (framework-level) -------------------------------------
+    # Registered here so the orchestrator allowlist logic and phase
+    # partitioning see it as a first-class tool. Execution is handled
+    # centrally in AgentLoop.run().
+    from framework.agent_loop.internals.synthetic_tools import build_semantic_search_tool
+
+    registry.register(
+        "semantic_search",
+        build_semantic_search_tool(),
+        lambda inputs: "ERROR: semantic_search should be handled by AgentLoop",
+    )
+    tools_registered += 1
+
     logger.info("Registered %d queen lifecycle tools", tools_registered)
     return tools_registered
```

### 2. `core/framework/agents/queen/nodes/__init__.py` [MODIFIED]
Added `semantic_search` to tool arrays and injected dedicated documentation into system prompts across all four phases.

```diff
--- a/core/framework/agents/queen/nodes/__init__.py
+++ b/core/framework/agents/queen/nodes/__init__.py
@@ -46,6 +46,7 @@ _QUEEN_INDEPENDENT_TOOLS = [
     "search_files",
     "start_incubating_colony",
+    "semantic_search",
 ]
 
 _QUEEN_INCUBATING_TOOLS = [
     "read_file",
     "search_files",
     "create_colony",
     "cancel_incubation",
+    "semantic_search",
 ]
 
 _QUEEN_WORKING_TOOLS = [
     "read_file",
     "search_files",
     "get_worker_status",
     "inject_message",
     "list_worker_questions",
     "reply_to_worker",
     "stop_worker",
     "run_parallel_workers",
+    "semantic_search",
 ]
 
 _QUEEN_REVIEWING_TOOLS = [
     "read_file",
     "search_files",
     "get_worker_status",
     "list_worker_questions",
     "reply_to_worker",
     "run_parallel_workers",
     "set_trigger",
     "remove_trigger",
     "list_triggers",
+    "semantic_search",
 ]
 
@@ -251,6 +255,9 @@ _queen_tools_independent = """
 - Use `browser_*` tools — `browser_open(url)` is the cold-start entry point
 - MUST Follow the browser-automation skill protocol before using browser tools.
 
+## Vector Retrieval (Milvus)
+- semantic_search(query, top_k?) — Use this when a previous tool result was too large for context (identified by a `ref: ...` pointer). Ask a natural-language question and you will receive the most relevant excerpts. Do NOT try to search for the `ref` ID using `search_files`; use this tool instead.
+
 ## Hand off to a colony
"""
 
@@ -291,6 +298,9 @@ _queen_tools_incubating = """
 into one call when you have multiple gaps) for answers you need; skip \
 the rest.
 
+## Vector Retrieval (Milvus)
+- semantic_search(query, top_k?) — For querying large tool results that were offloaded (ref: ...).
+
 ## Commit
"""
 
@@ -376,9 +386,8 @@ _queen_tools_working = """
   If the user wants to add or change a schedule, that's a new colony \
   born from a fresh chat via start_incubating_colony.
 
-## Read-only inspection
-- read_file, search_files (search_files covers grep/find/ls \
-via target='content' or target='files')
+## Vector Retrieval (Milvus)
+- semantic_search(query, top_k?) — For querying large tool results that were offloaded (ref: ...).
 
 When every worker has reported (success or failure), the phase \
"""
 
@@ -404,6 +413,7 @@ _queen_tools_reviewing = """
 - run_parallel_workers(tasks, timeout?) — Start a fresh batch if the user \
 wants another pass (moves the phase back to WORKING)
 - set_trigger / remove_trigger / list_triggers — Schedule follow-ups
+- semantic_search(query, top_k?) — For querying large tool results that were offloaded (ref: ...).
 
 Summarise results from worker reports. Read generated files when the user \
"""
```

---

## Summary of Verification & Outcomes
1. **Successful Offloading**: Verified via logs that large tool outputs (e.g., a 712k character Wikipedia crawl) are automatically chunked and indexed into Milvus (`ref: 6ea16220c374454e`).
2. **Autonomous Retrieval**: Verified that the Queen agent correctly interprets the `CRITICAL` guardrail prompt, invokes `semantic_search`, and successfully retrieves granular facts (e.g., identifying Vint Cerf and Bob Kahn) without attempting invalid file searches.
