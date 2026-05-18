"""
S3 Session Store - Unified session storage backed by S3/MinIO.

Handles reading and writing session state to an S3 bucket:
  s3://<bucket>/sessions/session_YYYYMMDD_HHMMSS_{uuid}/state.json
"""

import asyncio
import logging
from pathlib import Path

from framework.schemas.session_state import SessionState
from framework.storage.session_store import SessionStore

try:
    import boto3
    from botocore.config import Config as BotocoreConfig
    from botocore.exceptions import ClientError
except ImportError:
    boto3 = None  # type: ignore
    BotocoreConfig = None  # type: ignore
    ClientError = Exception

logger = logging.getLogger(__name__)


class S3SessionStore(SessionStore):
    """
    S3/MinIO backed session storage.

    Inherits from SessionStore to maintain local path generation for components
    that still require local disk (like tool spillovers or concurrent storage),
    but overrides the core state.json methods to use S3.
    """

    def __init__(self, base_path: Path, endpoint_url: str, bucket_name: str = "hive-state"):
        """
        Initialize S3 session store.

        Args:
            base_path: Base path for local storage fallbacks
            endpoint_url: S3/MinIO endpoint URL
            bucket_name: Name of the bucket to use
        """
        super().__init__(base_path)
        
        if boto3 is None:
            raise ImportError(
                "boto3 is required for S3SessionStore. "
                "Install it with: uv pip install boto3"
            )

        self.endpoint_url = endpoint_url
        self.bucket_name = bucket_name
        
        # Configure boto3 client
        # MinIO defaults if connecting to localhost
        is_local = "localhost" in endpoint_url or "127.0.0.1" in endpoint_url
        
        self.s3_client = boto3.client(
            's3',
            endpoint_url=endpoint_url,
            aws_access_key_id="minioadmin" if is_local else None,
            aws_secret_access_key="minioadmin" if is_local else None,
            region_name="us-east-1",
            config=BotocoreConfig(signature_version='s3v4')
        )
        
        # Ensure bucket exists
        self._ensure_bucket()

    def _ensure_bucket(self) -> None:
        """Create the bucket if it doesn't exist."""
        try:
            self.s3_client.head_bucket(Bucket=self.bucket_name)
        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code")
            if error_code == "404":
                try:
                    self.s3_client.create_bucket(Bucket=self.bucket_name)
                    logger.info("Created S3 bucket: %s", self.bucket_name)
                except Exception as create_e:
                    logger.error("Failed to create bucket %s: %s", self.bucket_name, create_e)
            else:
                logger.error("Error checking bucket %s: %s", self.bucket_name, e)

    def _get_s3_key(self, session_id: str) -> str:
        """Get the S3 key for a session's state.json."""
        return f"sessions/{session_id}/state.json"

    async def write_state(self, session_id: str, state: SessionState) -> None:
        """
        Atomically write state.json to S3.
        """
        def _write():
            key = self._get_s3_key(session_id)
            payload = state.model_dump_json(indent=2)
            self.s3_client.put_object(
                Bucket=self.bucket_name,
                Key=key,
                Body=payload.encode("utf-8"),
                ContentType="application/json"
            )
            
        try:
            await asyncio.to_thread(_write)
            logger.debug(f"Wrote state.json for session {session_id} to S3")
        except Exception as e:
            logger.error(f"Failed to write state.json to S3 for session {session_id}: {e}")

    async def read_state(self, session_id: str) -> SessionState | None:
        """
        Read state.json from S3.
        """
        def _read():
            key = self._get_s3_key(session_id)
            try:
                response = self.s3_client.get_object(Bucket=self.bucket_name, Key=key)
                payload = response['Body'].read().decode('utf-8')
                return SessionState.model_validate_json(payload)
            except ClientError as e:
                error_code = e.response.get("Error", {}).get("Code")
                if error_code == "NoSuchKey":
                    return None
                logger.error(f"Error reading session {session_id} from S3: {e}")
                return None

        return await asyncio.to_thread(_read)

    async def list_sessions(
        self,
        status: str | None = None,
        goal_id: str | None = None,
        limit: int = 100,
    ) -> list[SessionState]:
        """
        List sessions from S3, optionally filtered by status or goal.
        """
        def _scan():
            sessions = []
            try:
                # We list objects with prefix 'sessions/'
                paginator = self.s3_client.get_paginator('list_objects_v2')
                pages = paginator.paginate(Bucket=self.bucket_name, Prefix="sessions/")
                
                for page in pages:
                    if 'Contents' not in page:
                        continue
                        
                    for obj in page['Contents']:
                        key = obj['Key']
                        # Only process state.json files
                        if not key.endswith("/state.json"):
                            continue
                            
                        try:
                            response = self.s3_client.get_object(Bucket=self.bucket_name, Key=key)
                            payload = response['Body'].read().decode('utf-8')
                            state = SessionState.model_validate_json(payload)
                            
                            # Apply filters
                            if status and state.status != status:
                                continue
                            if goal_id and state.goal_id != goal_id:
                                continue
                                
                            sessions.append(state)
                        except Exception as e:
                            logger.warning(f"Failed to load S3 state from {key}: {e}")
                            continue
                            
                # Sort by updated_at descending (most recent first)
                sessions.sort(key=lambda s: s.timestamps.updated_at, reverse=True)
                return sessions[:limit]
            except Exception as e:
                logger.error(f"Failed to list sessions from S3: {e}")
                return []

        return await asyncio.to_thread(_scan)

    async def delete_session(self, session_id: str) -> bool:
        """
        Delete a session and all its data from S3.
        Note: Since we only upload state.json to S3 currently, we just delete that.
        Local deletion of fallback files still happens.
        """
        # First do the local deletion (for concurrent storage logs, spillovers, etc.)
        local_deleted = await super().delete_session(session_id)
        
        def _delete():
            prefix = f"sessions/{session_id}/"
            try:
                # Delete all objects with the session prefix
                paginator = self.s3_client.get_paginator('list_objects_v2')
                pages = paginator.paginate(Bucket=self.bucket_name, Prefix=prefix)
                
                objects_to_delete = []
                for page in pages:
                    if 'Contents' in page:
                        for obj in page['Contents']:
                            objects_to_delete.append({'Key': obj['Key']})
                            
                if objects_to_delete:
                    # Batch delete in chunks of 1000
                    for i in range(0, len(objects_to_delete), 1000):
                        chunk = objects_to_delete[i:i + 1000]
                        self.s3_client.delete_objects(
                            Bucket=self.bucket_name,
                            Delete={'Objects': chunk, 'Quiet': True}
                        )
                    logger.info(f"Deleted S3 session data for {session_id}")
                    return True
                return False
            except Exception as e:
                logger.error(f"Failed to delete S3 session {session_id}: {e}")
                return False

        s3_deleted = await asyncio.to_thread(_delete)
        return local_deleted or s3_deleted

    async def session_exists(self, session_id: str) -> bool:
        """
        Check if a session exists in S3.
        """
        def _check():
            key = self._get_s3_key(session_id)
            try:
                self.s3_client.head_object(Bucket=self.bucket_name, Key=key)
                return True
            except ClientError:
                return False

        return await asyncio.to_thread(_check)
