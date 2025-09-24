# api/simple_heartbeat.py
"""
Simple heartbeat mechanism for backend-only timeout prevention
============================================================
This module provides a minimal heartbeat system that keeps connections alive
without requiring any frontend changes. It sends periodic empty SSE comments
that browsers ignore but keep the connection active.
"""

import asyncio
import time
import logging
from typing import AsyncGenerator, Dict, Any

logger = logging.getLogger(__name__)


class SimpleHeartbeat:
    """Minimal heartbeat to prevent timeouts - no frontend changes needed"""

    def __init__(self, interval: float = 30.0):
        """
        Initialize simple heartbeat

        Args:
            interval: Heartbeat interval in seconds (default: 30s for safety)
        """
        self.interval = interval
        self.last_yield_time = None
        self.is_active = False

    def start(self):
        """Start heartbeat tracking"""
        self.last_yield_time = time.time()
        self.is_active = True
        logger.info(f"Heartbeat mechanism started (interval: {self.interval}s)")

    def stop(self):
        """Stop heartbeat tracking"""
        self.is_active = False
        logger.info("Heartbeat mechanism stopped")

    def should_send_heartbeat(self) -> bool:
        """Check if we need to send a heartbeat"""
        if not self.is_active or not self.last_yield_time:
            return False

        current_time = time.time()
        time_elapsed = current_time - self.last_yield_time
        should_send = time_elapsed >= self.interval

        if should_send:
            logger.debug(
                f"Time since last data: {time_elapsed:.2f}s > {self.interval}s interval, sending heartbeat"
            )

        return should_send

    def record_yield(self):
        """Record that we just yielded data"""
        prev_time = self.last_yield_time
        current_time = time.time()
        self.last_yield_time = current_time

        if prev_time:
            elapsed = current_time - prev_time
            # logger.debug(f"Data yielded (time since last data: {elapsed:.2f}s)")
        else:
            logger.debug("Initial data yielded")

    def get_heartbeat_comment(self) -> str:
        """Get a heartbeat comment that browsers ignore"""
        self.record_yield()
        # SSE comments start with ':' and are ignored by browsers
        timestamp = int(time.time())
        logger.info(f"Sending heartbeat SSE comment (timestamp: {timestamp})")
        return f": heartbeat {timestamp}\n\n"


async def stream_with_simple_heartbeat(
    source_stream: AsyncGenerator[Dict[str, Any], None],
    heartbeat_interval: float = 30.0,
) -> AsyncGenerator[str, None]:
    """
    Wrap any async generator with simple heartbeat protection

    Args:
        source_stream: Original async generator
        heartbeat_interval: Heartbeat interval in seconds

    Yields:
        SSE formatted strings with automatic heartbeat injection
    """
    heartbeat = SimpleHeartbeat(heartbeat_interval)
    heartbeat.start()

    logger.info(
        f"Starting stream with simple heartbeat (interval: {heartbeat_interval}s)"
    )

    try:
        # Create a queue to manage both stream events and heartbeat timing
        stream_queue = asyncio.Queue()
        stream_finished = False

        # Task to consume original stream
        async def stream_consumer():
            nonlocal stream_finished
            try:
                async for chunk in source_stream:
                    await stream_queue.put(("data", chunk))
            except Exception as e:
                await stream_queue.put(("error", str(e)))
            finally:
                stream_finished = True
                await stream_queue.put(("done", None))

        # Start consuming the stream
        consumer_task = asyncio.create_task(stream_consumer())

        # Main loop with heartbeat injection
        while not stream_finished:
            try:
                # Wait for data or timeout for heartbeat check
                try:
                    event_type, data = await asyncio.wait_for(
                        stream_queue.get(),
                        timeout=min(10.0, heartbeat_interval / 2),  # Check frequently
                    )

                    if event_type == "data":
                        # Send the actual data
                        heartbeat.record_yield()

                        # Handle different data types
                        if isinstance(data, dict):
                            import json

                            if data.get("type") == "progress":
                                yield f"event: progress\ndata: {json.dumps(data)}\n\n"
                            elif data.get("type") == "code":
                                yield f"event: code\ndata: {json.dumps(data)}\n\n"
                            elif data.get("type") == "error":
                                yield f"event: error\ndata: {json.dumps(data)}\n\n"
                                break
                            else:
                                yield f"data: {json.dumps(data)}\n\n"
                        else:
                            # Handle string data
                            yield f"data: {str(data)}\n\n"

                        # Check if this is the final message
                        if isinstance(data, dict) and data.get("done", False):
                            break

                    elif event_type == "error":
                        import json

                        error_msg = {
                            "content": f"Error: {data}",
                            "type": "error",
                            "done": True,
                        }
                        yield f"event: error\ndata: {json.dumps(error_msg)}\n\n"
                        break

                    elif event_type == "done":
                        break

                except asyncio.TimeoutError:
                    # No data received - check if we need heartbeat
                    if heartbeat.should_send_heartbeat():
                        heartbeat_comment = heartbeat.get_heartbeat_comment()
                        yield heartbeat_comment
                        logger.debug(
                            f"Heartbeat comment sent: {heartbeat_comment.strip()}"
                        )
                    else:
                        logger.debug(f"No data received, but heartbeat not needed yet")
                    continue

            except Exception as e:
                logger.error(f"Error in heartbeat streaming: {str(e)}")
                import json

                error_msg = {
                    "content": f"Stream error: {str(e)}",
                    "type": "error",
                    "done": True,
                }
                yield f"event: error\ndata: {json.dumps(error_msg)}\n\n"
                break

        logger.info("Stream completed successfully with heartbeat protection")

    finally:
        # Log total time the stream was active
        total_time = (
            time.time() - heartbeat.last_yield_time if heartbeat.last_yield_time else 0
        )
        logger.info(
            f"Heartbeat mechanism stopped (stream was active for {total_time:.2f}s)"
        )
        heartbeat.stop()
        # Cleanup
        if not consumer_task.done():
            consumer_task.cancel()
            try:
                await consumer_task
            except asyncio.CancelledError:
                pass
