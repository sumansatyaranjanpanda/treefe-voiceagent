"""
Interrupt Manager — per-session task cancellation.

One instance lives for the lifetime of a WebSocket connection.
Tracks the active LLM+TTS asyncio Tasks and cancels them cleanly on interrupt.
"""

import asyncio

from app.logger import get_logger

logger = get_logger(__name__)


class InterruptManager:
    """
    Manages cancellation of in-flight LLM and TTS tasks for a session.

    Usage:
        mgr = InterruptManager(session_id)
        task = asyncio.create_task(pipeline_coro())
        mgr.register_tasks(task)
        ...
        if mgr.is_busy():
            await mgr.interrupt()
    """

    def __init__(self, session_id: str) -> None:
        self._session_id = session_id
        self._active_task: asyncio.Task | None = None

    def register_tasks(self, pipeline_task: asyncio.Task) -> None:
        """
        Register the active pipeline task (LLM→TTS combined).

        Args:
            pipeline_task: The asyncio.Task running the full response pipeline.
        """
        self._active_task = pipeline_task

    def is_busy(self) -> bool:
        """Return True if a pipeline task is currently running."""
        return (
            self._active_task is not None
            and not self._active_task.done()
        )

    async def interrupt(self) -> bool:
        """
        Cancel the active pipeline task if one is running.

        Handles CancelledError gracefully and clears internal refs.

        Returns:
            True if a task was cancelled, False if nothing was running.
        """
        if not self.is_busy():
            return False

        task = self._active_task
        task.cancel()

        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=1.0)
        except (asyncio.CancelledError, asyncio.TimeoutError):
            pass
        except Exception as exc:
            logger.warning(
                "interrupt_task_error",
                session_id=self._session_id,
                error=str(exc),
            )

        self._active_task = None
        logger.info("session_interrupted", session_id=self._session_id)
        return True
