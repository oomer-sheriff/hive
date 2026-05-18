"""Storage backends for runtime data."""

from framework.storage.concurrent import ConcurrentStorage
from framework.storage.conversation_store import FileConversationStore
import os
from pathlib import Path
from framework.config import get_hive_config

def get_conversation_store(session_id: str, local_path: Path):
    """Factory to get the correct conversation store (Redis or File)."""
    hive_cfg = get_hive_config()
    redis_uri = os.environ.get("REDIS_URI") or hive_cfg.get("redis_uri")
    if redis_uri:
        try:
            from framework.storage.redis_conversation_store import RedisConversationStore
            return RedisConversationStore(redis_uri=redis_uri, session_id=session_id)
        except ImportError:
            pass
    return FileConversationStore(local_path)

__all__ = ["ConcurrentStorage", "FileConversationStore", "get_conversation_store"]
