"""
Structured logging setup using structlog.

Two parallel outputs:
  - Console (stdout): colored, human-readable for dev
  - File (logs/backend.log): plain text in dev / JSON in prod, UTF-8

Writing the file directly from Python avoids PowerShell's broken
stderr-redirect / UTF-16-default behaviour. Uvicorn's own loggers
propagate to root and land in both outputs too.
"""

import logging
import sys
from pathlib import Path

import structlog

from app.config import get_settings


def setup_logging() -> None:
    """
    Configure structlog and stdlib logging with console + file handlers.

    Console handler renders colored output for the terminal.
    File handler writes plain text (UTF-8) so the analyzer script can parse it.
    """
    settings = get_settings()
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

    # Shared processors that build the event dict inside structlog.
    # The final renderer is applied PER HANDLER below via ProcessorFormatter,
    # so console can be colored while the file stays plain.
    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
        structlog.processors.format_exc_info,
    ]

    structlog.configure(
        processors=[
            *shared_processors,
            # Hand off to stdlib so each handler can render differently
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # ── Console handler: colored, human-readable ──────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            processor=structlog.dev.ConsoleRenderer(colors=True),
        )
    )

    # ── File handler: UTF-8, plain text (or JSON in prod) ─────────────────────
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    file_handler = logging.FileHandler(
        log_dir / "backend.log",
        mode="a",
        encoding="utf-8",
    )
    file_renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer()
        if settings.is_production
        else structlog.dev.ConsoleRenderer(colors=False)
    )
    file_handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(processor=file_renderer)
    )

    # Configure root logger — uvicorn and other libraries propagate here too.
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(console_handler)
    root.addHandler(file_handler)
    root.setLevel(log_level)


# Run setup on module import
setup_logging()


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """
    Get a structured logger instance bound with the given name.

    Args:
        name: Logger name, typically __name__ of the calling module.

    Returns:
        A structlog BoundLogger instance.
    """
    return structlog.get_logger(name)
