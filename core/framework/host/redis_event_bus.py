"""
Distributed Event Bus using Redis Pub/Sub.

This extends the base local EventBus to publish and subscribe to a shared
Redis cluster, allowing workers and orchestrators across different nodes
to communicate seamlessly.
"""

import asyncio
import json
import logging
from typing import Any

from framework.host.event_bus import AgentEvent, EventBus

try:
    import redis.asyncio as redis
except ImportError:
    redis = None  # type: ignore

logger = logging.getLogger(__name__)

class RedisEventBus(EventBus):
    """
    EventBus implementation that wraps the base EventBus but routes all
    publish() calls through Redis Pub/Sub. A background task listens to
    the Redis channel and feeds incoming events back into the base EventBus
    for local subscription dispatch and history tracking.
    """

    def __init__(
        self,
        redis_uri: str,
        session_id: str = "default",
        max_history: int = 1000,
        max_concurrent_handlers: int = 10,
        start_id: str = "$",
    ):
        """
        Initialize the Redis Event Bus using Redis Streams.

        Args:
            redis_uri: Connection string for Redis (e.g. redis://localhost:6379)
            session_id: The session namespace to prevent cross-talk.
            max_history: Passed to base EventBus.
            max_concurrent_handlers: Passed to base EventBus.
            start_id: The stream ID to start reading from. Defaults to "$" (only new events).
        """
        super().__init__(
            max_history=max_history,
            max_concurrent_handlers=max_concurrent_handlers,
        )
        if redis is None:
            raise ImportError(
                "redis is required for RedisEventBus. "
                "Install it with: uv pip install redis"
            )

        self.redis_uri = redis_uri
        self.session_id = session_id
        # Namespace the stream channel by session ID to avoid massive fanout
        self.channel_name = f"hive:events:{self.session_id}"
        self.last_read_id = start_id

        self._redis = redis.from_url(redis_uri)
        self._listen_task: asyncio.Task | None = None
        self._started = False

    async def start(self) -> None:
        """Connect to Redis and start listening for events on the stream."""
        if self._started:
            return

        try:
            self._listen_task = asyncio.create_task(self._listen())
            self._started = True
            logger.info("RedisEventBus connected and listening to stream: %s (start_id=%s)", self.channel_name, self.last_read_id)
        except Exception as e:
            logger.error("Failed to start RedisEventBus on %s: %s", self.redis_uri, e)
            raise

    async def stop(self) -> None:
        """Stop listening and close Redis connections."""
        if not self._started:
            return

        self._started = False
        if self._listen_task:
            self._listen_task.cancel()
            try:
                await self._listen_task
            except asyncio.CancelledError:
                pass

        try:
            await self._redis.aclose()
            logger.info("RedisEventBus closed connections.")
        except Exception as e:
            logger.error("Error closing RedisEventBus: %s", e)

    async def _listen(self) -> None:
        """Background task that polls the Redis Stream and triggers local dispatch."""
        try:
            while self._started:
                try:
                    # Block for up to 2 seconds waiting for new events
                    response = await self._redis.xread({self.channel_name: self.last_read_id}, block=2000)
                    
                    if not response:
                        continue
                        
                    for stream, messages in response:
                        for message_id, message_data in messages:
                            try:
                                data = message_data.get(b"payload") or message_data.get("payload")
                                if isinstance(data, bytes):
                                    data = data.decode("utf-8")

                                event_dict = json.loads(data)
                                event = AgentEvent.from_dict(event_dict)

                                # Call the base class publish to execute local subscribers,
                                # append to local history, and write to local JSONL logs.
                                await super().publish(event)
                                
                                # Update last_read_id to guarantee we don't drop events if we disconnect
                                if isinstance(message_id, bytes):
                                    self.last_read_id = message_id.decode("utf-8")
                                else:
                                    self.last_read_id = message_id
                            except Exception as e:
                                logger.error("RedisEventBus failed to process incoming event: %s", e)
                except redis.ConnectionError as e:
                    logger.warning("Redis stream read connection error, retrying... %s", e)
                    await asyncio.sleep(2)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            if self._started:
                logger.error("RedisEventBus listener failed fatally: %s", e)

    async def publish(self, event: AgentEvent) -> None:
        """
        Publish the event. 
        Instead of dispatching locally immediately, we append it to the Redis Stream. 
        The background listener will pick it up and trigger local dispatch.
        """
        # If we haven't started or Redis fails, fallback to local dispatch immediately
        if not self._started:
            await super().publish(event)
            return

        try:
            payload = json.dumps(event.to_dict(), default=str)
            await self._redis.xadd(self.channel_name, {"payload": payload})
        except Exception as e:
            logger.error("RedisEventBus failed to append to Redis Stream, falling back to local: %s", e)
            await super().publish(event)
