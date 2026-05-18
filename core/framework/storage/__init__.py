"""Storage backends for runtime data."""

import os
from pathlib import Path

from framework.config import get_hive_config
from framework.storage.concurrent import ConcurrentStorage
from framework.storage.conversation_store import FileConversationStore
from framework.storage.session_store import SessionStore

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

def get_session_store(base_path: Path) -> SessionStore:
    """Factory to get the correct session store (S3 or File)."""
    hive_cfg = get_hive_config()
    s3_endpoint = os.environ.get("S3_ENDPOINT") or os.environ.get("MINIO_ADDRESS") or hive_cfg.get("s3_endpoint")
    
    if s3_endpoint:
        # If MINIO_ADDRESS comes from docker-compose it might just be "minio:9000"
        # We need to prepend http:// if it's missing
        if not s3_endpoint.startswith("http"):
            s3_endpoint = f"http://{s3_endpoint}"
            
        try:
            from framework.storage.s3_session_store import S3SessionStore
            return S3SessionStore(base_path=base_path, endpoint_url=s3_endpoint)
        except ImportError:
            import logging
            logging.getLogger(__name__).warning("S3_ENDPOINT configured but boto3 not installed. Falling back to local SessionStore.")
            
    return SessionStore(base_path)

__all__ = ["ConcurrentStorage", "FileConversationStore", "get_conversation_store", "SessionStore", "get_session_store"]
