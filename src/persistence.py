"""Cross-session persistence for the Multi-Agent Research Assistant.

Provides:
- ``get_checkpointer()`` — LangGraph SqliteSaver for graph checkpoints
- ``SessionManager`` — research session metadata, sources, and evidence storage
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from src.config import settings

logger = logging.getLogger(__name__)


# ── Checkpoint saver ─────────────────────────────────────────

_checkpointer_context: Any = None
_checkpointer: AsyncSqliteSaver | None = None


async def get_checkpointer() -> AsyncSqliteSaver:
    """Get or create the global LangGraph checkpoint saver."""
    global _checkpointer, _checkpointer_context
    if _checkpointer is None:
        db_path = settings.persistence.checkpoint_db
        _checkpointer_context = AsyncSqliteSaver.from_conn_string(db_path)
        _checkpointer = await _checkpointer_context.__aenter__()
        await _checkpointer.setup()
        logger.info("Checkpoint saver initialized: %s", db_path)
    return _checkpointer


async def close_checkpointer() -> None:
    """Close the global checkpoint saver if it is open."""
    global _checkpointer, _checkpointer_context
    if _checkpointer_context is not None:
        await _checkpointer_context.__aexit__(None, None, None)
        _checkpointer_context = None
        _checkpointer = None
        logger.info("Checkpoint saver closed")


# ── Session metadata ─────────────────────────────────────────


@dataclass
class SessionRecord:
    """Metadata and citation artifacts for a research session."""

    thread_id: str
    query: str
    status: str = "in_progress"
    report: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    citation_support_rate: float = 0.0
    citation_coverage: float = 0.0

    def to_dict(self) -> dict:
        """Serialize to a JSON-safe dictionary."""
        return asdict(self)

    @classmethod
    def from_row(cls, row: tuple) -> SessionRecord:
        """Construct from a SQLite row tuple."""
        return cls(
            thread_id=row[0],
            query=row[1],
            status=row[2],
            report=row[3],
            created_at=row[4],
            updated_at=row[5],
            metadata=json.loads(row[6]) if row[6] else {},
            sources=json.loads(row[7]) if len(row) > 7 and row[7] else {},
            evidence=json.loads(row[8]) if len(row) > 8 and row[8] else {},
            citation_support_rate=float(row[9]) if len(row) > 9 and row[9] is not None else 0.0,
            citation_coverage=float(row[10]) if len(row) > 10 and row[10] is not None else 0.0,
        )


class SessionManager:
    """Manages research session metadata and citation records in SQLite."""

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or settings.persistence.memory_db
        self._initialized = False

    async def _ensure_initialized(self) -> None:
        """Create or migrate the sessions table if needed."""
        if self._initialized:
            return

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    thread_id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'in_progress',
                    report TEXT DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    metadata TEXT DEFAULT '{}',
                    sources TEXT DEFAULT '{}',
                    evidence TEXT DEFAULT '{}',
                    citation_support_rate REAL DEFAULT 0.0,
                    citation_coverage REAL DEFAULT 0.0
                )
            """)
            # Migrate older databases lacking citation columns
            cursor = await db.execute("PRAGMA table_info(sessions)")
            cols = {row[1] for row in await cursor.fetchall()}
            if "sources" not in cols:
                await db.execute("ALTER TABLE sessions ADD COLUMN sources TEXT DEFAULT '{}'")
            if "evidence" not in cols:
                await db.execute("ALTER TABLE sessions ADD COLUMN evidence TEXT DEFAULT '{}'")
            if "citation_support_rate" not in cols:
                await db.execute(
                    "ALTER TABLE sessions ADD COLUMN citation_support_rate REAL DEFAULT 0.0"
                )
            if "citation_coverage" not in cols:
                await db.execute(
                    "ALTER TABLE sessions ADD COLUMN citation_coverage REAL DEFAULT 0.0"
                )

            await db.execute("""
                CREATE INDEX IF NOT EXISTS idx_sessions_created
                ON sessions (created_at DESC)
            """)
            await db.commit()

        self._initialized = True
        logger.info("Session manager initialized: %s", self.db_path)

    async def save_session(
        self,
        thread_id: str,
        query: str,
        status: str = "in_progress",
        report: str = "",
        metadata: dict | None = None,
        sources: dict | None = None,
        evidence: dict | None = None,
        citation_support_rate: float | None = None,
        citation_coverage: float | None = None,
    ) -> SessionRecord:
        """Create or update a research session record."""
        await self._ensure_initialized()
        now = time.time()
        meta_json = json.dumps(metadata or {})

        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT created_at, sources, evidence, citation_support_rate, citation_coverage "
                "FROM sessions WHERE thread_id = ?",
                (thread_id,),
            )
            existing = await cursor.fetchone()
            created_at = existing[0] if existing else now

            resolved_sources = (
                sources
                if sources is not None
                else (json.loads(existing[1]) if existing and existing[1] else {})
            )
            resolved_evidence = (
                evidence
                if evidence is not None
                else (json.loads(existing[2]) if existing and existing[2] else {})
            )
            resolved_rate = (
                float(citation_support_rate)
                if citation_support_rate is not None
                else (float(existing[3]) if existing and existing[3] is not None else 0.0)
            )
            resolved_cov = (
                float(citation_coverage)
                if citation_coverage is not None
                else (float(existing[4]) if existing and len(existing) > 4 and existing[4] is not None else 0.0)
            )

            await db.execute(
                """
                INSERT OR REPLACE INTO sessions
                    (thread_id, query, status, report, created_at, updated_at,
                     metadata, sources, evidence, citation_support_rate, citation_coverage)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    query,
                    status,
                    report,
                    created_at,
                    now,
                    meta_json,
                    json.dumps(resolved_sources),
                    json.dumps(resolved_evidence),
                    resolved_rate,
                    resolved_cov,
                ),
            )
            await db.commit()

        record = SessionRecord(
            thread_id=thread_id,
            query=query,
            status=status,
            report=report,
            created_at=created_at,
            updated_at=now,
            metadata=metadata or {},
            sources=resolved_sources,
            evidence=resolved_evidence,
            citation_support_rate=resolved_rate,
            citation_coverage=resolved_cov,
        )
        logger.debug("Session saved: %s (status=%s)", thread_id, status)
        return record

    async def get_session(self, thread_id: str) -> SessionRecord | None:
        """Retrieve a single session by thread ID."""
        await self._ensure_initialized()

        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT thread_id, query, status, report, created_at, updated_at, "
                "metadata, sources, evidence, citation_support_rate, citation_coverage "
                "FROM sessions WHERE thread_id = ?",
                (thread_id,),
            )
            row = await cursor.fetchone()

        if row:
            return SessionRecord.from_row(row)
        return None

    async def get_sessions(
        self,
        limit: int = 50,
        offset: int = 0,
    ) -> list[SessionRecord]:
        """List past research sessions, ordered by most recent first."""
        await self._ensure_initialized()

        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                SELECT thread_id, query, status, report, created_at, updated_at,
                       metadata, sources, evidence, citation_support_rate, citation_coverage
                FROM sessions
                ORDER BY updated_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            )
            rows = await cursor.fetchall()

        return [SessionRecord.from_row(row) for row in rows]

    async def delete_session(self, thread_id: str) -> bool:
        """Delete a session record."""
        await self._ensure_initialized()

        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "DELETE FROM sessions WHERE thread_id = ?",
                (thread_id,),
            )
            await db.commit()
            return cursor.rowcount > 0


# ── Singleton ────────────────────────────────────────────────

_session_manager: SessionManager | None = None


def get_session_manager() -> SessionManager:
    """Get or create the global session manager instance."""
    global _session_manager
    if _session_manager is None:
        _session_manager = SessionManager()
    return _session_manager
