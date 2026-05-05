"""
Async PostgreSQL database setup using SQLAlchemy.

Provides async engine with connection pooling, session management,
and ORM models for users, sessions, messages, conversations (analytics),
and turns (analytics).
"""

import json
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, AsyncGenerator

from sqlalchemy import String, Text, Integer, Float, DateTime, ForeignKey, func
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.config import get_settings
from app.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Engine & Session Factory
# ---------------------------------------------------------------------------

_engine = None
_session_factory = None


def _get_engine():
    """Create or return the cached async engine with connection pooling."""
    global _engine
    if _engine is None:
        settings = get_settings()
        _engine = create_async_engine(
            settings.database_url,
            pool_size=5,
            max_overflow=15,  # total max = pool_size + max_overflow = 20
            pool_recycle=3600,
            pool_pre_ping=True,
            echo=settings.is_development,
        )
        logger.info(
            "postgres_engine_created",
            pool_size=5,
            max_overflow=15,
            pool_recycle=3600,
        )
    return _engine


def _get_session_factory():
    """Create or return the cached async session factory."""
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            bind=_get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _session_factory


# ---------------------------------------------------------------------------
# ORM Base & Models
# ---------------------------------------------------------------------------


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""
    pass


class User(Base):
    """User account model."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    hashed_pw: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Relationships
    sessions: Mapped[list["Session"]] = relationship(back_populates="user", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<User id={self.id} email={self.email}>"


class Session(Base):
    """Voice agent conversation session model."""

    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    ended_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    message_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    # Relationships
    user: Mapped["User"] = relationship(back_populates="sessions")
    messages: Mapped[list["Message"]] = relationship(back_populates="session", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<Session id={self.id} user_id={self.user_id} messages={self.message_count}>"


class Message(Base):
    """Individual message within a session."""

    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)  # 'user' | 'assistant'
    content: Mapped[str] = mapped_column(Text, nullable=False)
    language: Mapped[str] = mapped_column(String(10), nullable=True)  # e.g. 'hi-IN'
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Relationships
    session: Mapped["Session"] = relationship(back_populates="messages")

    def __repr__(self) -> str:
        return f"<Message id={self.id} role={self.role} session_id={self.session_id}>"


class Conversation(Base):
    """
    Analytics record for a completed voice session.
    Created by archive_session() when a WebSocket closes.
    """

    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    session_id: Mapped[str] = mapped_column(
        String(36), nullable=False, unique=True, index=True
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    ended_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    turn_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    languages_used: Mapped[str] = mapped_column(
        Text, default="[]", nullable=False  # JSON-encoded list of language codes
    )

    # Relationships
    turns: Mapped[list["Turn"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Conversation id={self.id} session_id={self.session_id} turns={self.turn_count}>"


class Turn(Base):
    """
    Individual conversation turn archived from a voice session.
    """

    __tablename__ = "turns"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    conversation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False, index=True
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)   # 'user' | 'assistant'
    content: Mapped[str] = mapped_column(Text, nullable=False)
    language: Mapped[str | None] = mapped_column(String(10), nullable=True)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Relationships
    conversation: Mapped["Conversation"] = relationship(back_populates="turns")

    def __repr__(self) -> str:
        return f"<Turn id={self.id} role={self.role} conv={self.conversation_id}>"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def init_db() -> None:
    """
    Initialize the database by creating all tables.

    Should be called once during application startup.
    """
    engine = _get_engine()
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("database_initialized", tables=list(Base.metadata.tables.keys()))
    except Exception as exc:
        logger.error("database_init_failed", error=str(exc))
        raise


@asynccontextmanager
async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    Async context manager that yields a database session.

    Automatically commits on success and rolls back on exception.

    Usage:
        async with get_db() as db:
            result = await db.execute(...)
    """
    factory = _get_session_factory()
    session = factory()
    try:
        yield session
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()


async def get_db_status() -> dict[str, Any]:
    """
    Run a SELECT 1 health check against the database.

    Returns:
        Dict with 'ok' bool and optional 'error' string.
    """
    try:
        from sqlalchemy import text
        async with get_db() as db:
            await db.execute(text("SELECT 1"))
        return {"ok": True}
    except Exception as exc:
        logger.error("db_health_check_failed", error=str(exc))
        return {"ok": False, "error": str(exc)}


async def archive_session(
    session: dict,
    turns: list[dict],
) -> str | None:
    """
    Archive a completed voice session to PostgreSQL for analytics.

    Creates a Conversation record and one Turn record per history entry.
    Called from voice.py's finally block so sessions are always persisted.

    Args:
        session: Session dict from Redis (id, user_id, language, created_at, turn_count).
        turns: List of turn dicts from get_history() (role, content, language, latency_ms).

    Returns:
        The new Conversation.id, or None if archival fails (non-fatal).
    """
    try:
        session_id = session.get("id")
        user_id = session.get("user_id")
        created_at_str = session.get("created_at")

        if not session_id or not user_id:
            logger.warning("archive_session_missing_fields", session=session)
            return None

        # Parse started_at
        try:
            started_at = datetime.fromisoformat(created_at_str)
        except Exception:
            started_at = datetime.now(timezone.utc)

        # Collect unique languages used
        langs = list({t.get("language", "hi-IN") for t in turns if t.get("language")})

        async with get_db() as db:
            conversation = Conversation(
                user_id=user_id,
                session_id=session_id,
                started_at=started_at,
                turn_count=len(turns),
                languages_used=json.dumps(langs),
            )
            db.add(conversation)
            await db.flush()   # get conversation.id before inserting turns

            for turn_data in turns:
                turn = Turn(
                    conversation_id=conversation.id,
                    role=turn_data.get("role", "user"),
                    content=turn_data.get("content", ""),
                    language=turn_data.get("language"),
                    latency_ms=turn_data.get("latency_ms"),
                )
                db.add(turn)

        logger.info(
            "session_archived",
            session_id=session_id,
            conversation_id=conversation.id,
            turn_count=len(turns),
            languages=langs,
        )
        return conversation.id

    except Exception as exc:
        logger.error(
            "session_archive_failed",
            session_id=session.get("id"),
            error=str(exc),
        )
        return None   # non-fatal — session ends regardless


async def close_db() -> None:
    """
    Dispose of the database engine and release all connections.

    Should be called during application shutdown.
    """
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        logger.info("database_engine_disposed")
        _engine = None
        _session_factory = None
