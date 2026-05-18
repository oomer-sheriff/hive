"""
Distributed Conversation Store using Redis.
"""

import json
from typing import Any

try:
    import redis.asyncio as redis
except ImportError:
    redis = None  # type: ignore


class RedisConversationStore:
    """Redis-backed conversation store.

    Uses Redis hashes to store conversation parts and partials, providing O(1)
    concurrent access without OS-level file locking.

    Key Structure:
    - hive:conv:{session_id}:parts     (Hash: seq -> JSON string)
    - hive:conv:{session_id}:partials  (Hash: seq -> JSON string)
    - hive:conv:{session_id}:meta      (String: JSON)
    - hive:conv:{session_id}:cursor    (String: JSON)
    """

    def __init__(self, redis_uri: str, session_id: str):
        if redis is None:
            raise ImportError("redis is required. Install it with: uv pip install redis")

        self.session_id = session_id
        self._redis = redis.from_url(redis_uri)

        # Key definitions
        self._k_parts = f"hive:conv:{session_id}:parts"
        self._k_partials = f"hive:conv:{session_id}:partials"
        self._k_meta = f"hive:conv:{session_id}:meta"
        self._k_cursor = f"hive:conv:{session_id}:cursor"

    async def write_part(self, seq: int, data: dict[str, Any]) -> None:
        """Write a final conversation part."""
        await self._redis.hset(self._k_parts, str(seq), json.dumps(data))

    async def read_parts(self) -> list[dict[str, Any]]:
        """Read all parts in sequence order."""
        parts_raw = await self._redis.hgetall(self._k_parts)
        if not parts_raw:
            return []

        # parts_raw is {b'0': b'{"seq":0}', b'1': b'{"seq":1}'} or str depending on decode_responses
        parts = []
        for k, v in parts_raw.items():
            if isinstance(k, bytes):
                k = k.decode("utf-8")
            if isinstance(v, bytes):
                v = v.decode("utf-8")
            parts.append((int(k), json.loads(v)))

        # Sort by sequence number
        parts.sort(key=lambda x: x[0])
        return [p[1] for p in parts]

    async def write_meta(self, data: dict[str, Any]) -> None:
        """Write conversation metadata."""
        await self._redis.set(self._k_meta, json.dumps(data))

    async def read_meta(self) -> dict[str, Any] | None:
        """Read conversation metadata."""
        raw = await self._redis.get(self._k_meta)
        if not raw:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw)

    async def write_cursor(self, data: dict[str, Any]) -> None:
        """Write conversation cursor."""
        await self._redis.set(self._k_cursor, json.dumps(data))

    async def read_cursor(self) -> dict[str, Any] | None:
        """Read conversation cursor."""
        raw = await self._redis.get(self._k_cursor)
        if not raw:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw)

    async def delete_parts_before(self, seq: int, run_id: str | None = None) -> None:
        """Delete all parts strictly before `seq`.

        In Redis, we just get all hash keys and HDEL those < seq.
        (run_id is ignored since we store seqs globally per session).
        """
        keys_raw = await self._redis.hkeys(self._k_parts)
        if not keys_raw:
            return

        to_delete = []
        for k in keys_raw:
            if isinstance(k, bytes):
                k = k.decode("utf-8")
            if int(k) < seq:
                to_delete.append(k)

        if to_delete:
            await self._redis.hdel(self._k_parts, *to_delete)

    async def write_partial(self, seq: int, data: dict[str, Any]) -> None:
        """Write a partial message (e.g. streaming LLM output)."""
        await self._redis.hset(self._k_partials, str(seq), json.dumps(data))

    async def read_partial(self, seq: int) -> dict[str, Any] | None:
        """Read a partial message."""
        raw = await self._redis.hget(self._k_partials, str(seq))
        if not raw:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw)

    async def read_all_partials(self) -> list[dict[str, Any]]:
        """Read all partials."""
        parts_raw = await self._redis.hgetall(self._k_partials)
        if not parts_raw:
            return []

        parts = []
        for k, v in parts_raw.items():
            if isinstance(k, bytes):
                k = k.decode("utf-8")
            if isinstance(v, bytes):
                v = v.decode("utf-8")
            parts.append((int(k), json.loads(v)))

        parts.sort(key=lambda x: x[0])
        return [p[1] for p in parts]

    async def clear_partial(self, seq: int) -> None:
        """Clear a partial message."""
        await self._redis.hdel(self._k_partials, str(seq))

    async def clear(self) -> None:
        """Clear all parts and cursor/meta, keeping the structure."""
        await self._redis.delete(
            self._k_parts,
            self._k_partials,
            self._k_meta,
            self._k_cursor,
        )

    async def close(self) -> None:
        """Close connection."""
        await self._redis.aclose()

    async def destroy(self) -> None:
        """Delete all conversation data for this session."""
        await self._redis.delete(
            self._k_parts,
            self._k_partials,
            self._k_meta,
            self._k_cursor,
        )
