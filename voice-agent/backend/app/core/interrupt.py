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
        self._active_task = None
        task.cancel()
        # Don't await the task — it will handle CancelledError on its own.
        # Waiting here delays the INTERRUPTED signal and lets more audio queue up.
        logger.info("session_interrupted", session_id=self._session_id)
        return True

    async def interrupt_and_wait(self, timeout: float = 0.5) -> bool:
        """
        Cancel the active task AND wait briefly for it to actually finish.

        Why both: the in-flight task may be mid-Sarvam-TTS HTTP call. If we
        only call task.cancel() and return immediately, the old task keeps
        sending tts_chunk messages while the next pipeline starts and races
        with it. Awaiting (with a short timeout) guarantees a clean handoff.

        The timeout exists so a hung task can't block the WS receive loop
        forever; the gated_send wrapper (in voice.py) keeps any post-timeout
        leftovers from leaking to the client anyway.
        """
        if not self.is_busy():
            return False

        task = self._active_task
        self._active_task = None
        task.cancel()
        try:
            await asyncio.wait_for(task, timeout=timeout)
        except (asyncio.CancelledError, asyncio.TimeoutError):
            pass
        except Exception as exc:
            logger.warning(
                "interrupt_wait_unexpected_error",
                session_id=self._session_id,
                error=str(exc),
                error_type=type(exc).__name__,
            )

        logger.info("session_interrupted_awaited", session_id=self._session_id)
        return True
