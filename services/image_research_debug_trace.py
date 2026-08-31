"""Short-lived, source-safe SQLite traces for completed image research."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from services.search.image_research_backend import ImageResearchResult
from services.search.serpapi_lens_models import SerpApiLensResult


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ImageResearchDiagnosticTraceSettings:
    enabled: bool = True
    retention_minutes: int = 60
    max_records: int = 500
    owner_lookup_enabled: bool = True


@dataclass(frozen=True, slots=True)
class ImageResearchDebugTrace:
    trace_id: str
    request_id: str
    request_message_id: int | None
    response_message_id: int | None
    created_at: datetime
    expires_at: datetime
    backend: str
    intent: str
    consensus_status: str
    entity_type: str | None
    entity_name: str | None
    work_name: str | None
    aliases: tuple[str, ...]
    supporting_evidence: tuple[dict[str, object], ...]
    normalized_lens_matches: tuple[dict[str, object], ...]
    consensus_diagnostics: dict[str, object]
    final_answer: str


class ImageResearchDebugTraceRepository:
    """Persist only bounded, expiring, non-image diagnostic data."""

    def __init__(self, database_path: Path, settings: ImageResearchDiagnosticTraceSettings) -> None:
        self._path = database_path
        self._settings = settings

    async def initialize(self) -> int:
        return await asyncio.to_thread(self._initialize_sync)

    async def write(
        self,
        *,
        request_id: str,
        request_message_id: int | None,
        response_message_id: int | None,
        intent: str,
        result: ImageResearchResult,
        final_answer: str,
    ) -> str | None:
        if not self._settings.enabled:
            return None
        return await asyncio.to_thread(
            self._write_sync, request_id, request_message_id, response_message_id,
            intent, result, final_answer,
        )

    async def get_by_response_message_id(self, message_id: int) -> ImageResearchDebugTrace | None:
        return await asyncio.to_thread(self._get_by_response_message_id_sync, message_id)

    async def get_by_request_message_id(self, message_id: int) -> ImageResearchDebugTrace | None:
        return await asyncio.to_thread(self._get_by_request_message_id_sync, message_id)

    async def get_by_trace_id(self, trace_id: str) -> ImageResearchDebugTrace | None:
        if not isinstance(trace_id, str) or not trace_id.strip():
            return None
        return await asyncio.to_thread(self._get_by_trace_id_sync, trace_id.strip())

    async def recent(self, limit: int = 10) -> tuple[ImageResearchDebugTrace, ...]:
        return await asyncio.to_thread(self._recent_sync, max(1, min(limit, 10)))

    async def search(self, text: str, limit: int = 10) -> tuple[ImageResearchDebugTrace, ...]:
        return await asyncio.to_thread(self._search_sync, text, max(1, min(limit, 10)))

    def _connect(self) -> sqlite3.Connection:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self._path, timeout=5, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    def _initialize_sync(self) -> int:
        with closing(self._connect()) as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS image_research_debug_trace (
                    trace_id TEXT PRIMARY KEY, request_id TEXT NOT NULL,
                    request_message_id INTEGER NULL, response_message_id INTEGER NULL,
                    created_at TEXT NOT NULL, expires_at TEXT NOT NULL,
                    backend TEXT NOT NULL, intent TEXT NOT NULL, consensus_status TEXT NOT NULL,
                    entity_type TEXT NULL, entity_name TEXT NULL, work_name TEXT NULL,
                    aliases_json TEXT NOT NULL, supporting_evidence_json TEXT NOT NULL,
                    normalized_lens_matches_json TEXT NOT NULL,
                    consensus_diagnostics_json TEXT NOT NULL, final_answer TEXT NOT NULL
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_image_trace_response "
                "ON image_research_debug_trace(response_message_id)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_image_trace_expires "
                "ON image_research_debug_trace(expires_at)"
            )
            cleanup_count = self._cleanup_sync(connection)
        logger.info(
            "Image research diagnostic trace cleanup diagnostic_trace_cleanup_count=%d.",
            cleanup_count,
        )
        return cleanup_count

    def _write_sync(self, request_id: str, request_message_id: int | None,
                    response_message_id: int | None, intent: str,
                    result: ImageResearchResult, final_answer: str) -> str:
        now = datetime.now(timezone.utc)
        expires = now + timedelta(minutes=self._settings.retention_minutes)
        lens_result = result.evidence.search_result
        matches = lens_result.visual_matches if isinstance(lens_result, SerpApiLensResult) else ()
        normalized_matches = tuple(
            {
                "position": item.position,
                "title": item.title,
                "source": item.source,
                "source_domain": item.source_domain,
                "target_url": _safe_trace_target_url(item.target_url),
                "exact_match": item.exact_match,
            }
            for item in matches[:15]
        )
        supported_positions = set(result.supporting_result_positions)
        supporting = tuple(
            item
            for item in normalized_matches
            if item["position"] in supported_positions
            and isinstance(item["target_url"], str)
        )[:5]
        diagnostics = {
            "support_count": len(result.supporting_result_positions),
            "domain_count": len(result.supporting_domains),
            "confidence": result.confidence,
            "answer_basis": result.answer_basis,
        }
        trace_id = str(uuid4())
        cleanup_count = 0
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                cleanup_count = self._cleanup_sync(connection, now)
                connection.execute(
                    """INSERT INTO image_research_debug_trace VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (trace_id, request_id, request_message_id, response_message_id,
                     now.isoformat(), expires.isoformat(), result.provider_name, intent,
                     result.status, result.entity_type, result.entity_name, result.work_name,
                     json.dumps(result.aliases, ensure_ascii=False),
                     json.dumps(supporting, ensure_ascii=False),
                     json.dumps(normalized_matches, ensure_ascii=False),
                     json.dumps(diagnostics, ensure_ascii=False), final_answer[:2000]),
                )
                overflow = connection.execute(
                    "SELECT trace_id FROM image_research_debug_trace ORDER BY created_at DESC LIMIT -1 OFFSET ?",
                    (self._settings.max_records,),
                ).fetchall()
                if overflow:
                    connection.executemany(
                        "DELETE FROM image_research_debug_trace WHERE trace_id = ?",
                        ((row["trace_id"],) for row in overflow),
                    )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        logger.info("Image research diagnostic trace written diagnostic_trace_written=True "
                    "diagnostic_trace_ttl_minutes=%d diagnostic_trace_support_count=%d "
                    "diagnostic_trace_cleanup_count=%d.",
                    self._settings.retention_minutes, len(supporting), cleanup_count)
        return trace_id

    def _cleanup_sync(self, connection: sqlite3.Connection,
                      now: datetime | None = None) -> int:
        value = (now or datetime.now(timezone.utc)).isoformat()
        cursor = connection.execute(
            "DELETE FROM image_research_debug_trace WHERE expires_at <= ?", (value,)
        )
        return cursor.rowcount

    def _get_by_response_message_id_sync(self, message_id: int) -> ImageResearchDebugTrace | None:
        return self._one("response_message_id = ?", (message_id,))

    def _get_by_request_message_id_sync(self, message_id: int) -> ImageResearchDebugTrace | None:
        return self._one("request_message_id = ?", (message_id,))

    def _get_by_trace_id_sync(self, trace_id: str) -> ImageResearchDebugTrace | None:
        return self._one("trace_id = ?", (trace_id,))

    def _recent_sync(self, limit: int) -> tuple[ImageResearchDebugTrace, ...]:
        return self._many("", (), limit)

    def _search_sync(self, text: str, limit: int) -> tuple[ImageResearchDebugTrace, ...]:
        needle = f"%{text.strip()}%"
        return self._many(
            "AND (entity_name LIKE ? OR work_name LIKE ? OR aliases_json LIKE ? OR final_answer LIKE ?)",
            (needle, needle, needle, needle), limit,
        ) if text.strip() else ()

    def _one(self, condition: str, values: tuple[object, ...]) -> ImageResearchDebugTrace | None:
        rows = self._many(f"AND {condition}", values, 1)
        return rows[0] if rows else None

    def _many(self, suffix: str, values: tuple[object, ...], limit: int) -> tuple[ImageResearchDebugTrace, ...]:
        with closing(self._connect()) as connection:
            cleanup_count = self._cleanup_sync(connection)
            rows = connection.execute(
                "SELECT * FROM image_research_debug_trace WHERE expires_at > ? " + suffix +
                " ORDER BY created_at DESC LIMIT ?",
                (datetime.now(timezone.utc).isoformat(), *values, limit),
            ).fetchall()
        logger.info(
            "Image research diagnostic trace lookup diagnostic_trace_lookup_result_count=%d "
            "diagnostic_trace_cleanup_count=%d.",
            len(rows), cleanup_count,
        )
        return tuple(self._row(row) for row in rows)

    @staticmethod
    def _row(row: sqlite3.Row) -> ImageResearchDebugTrace:
        return ImageResearchDebugTrace(
            trace_id=row["trace_id"], request_id=row["request_id"],
            request_message_id=row["request_message_id"], response_message_id=row["response_message_id"],
            created_at=datetime.fromisoformat(row["created_at"]), expires_at=datetime.fromisoformat(row["expires_at"]),
            backend=row["backend"], intent=row["intent"], consensus_status=row["consensus_status"],
            entity_type=row["entity_type"], entity_name=row["entity_name"], work_name=row["work_name"],
            aliases=tuple(json.loads(row["aliases_json"])),
            supporting_evidence=tuple(json.loads(row["supporting_evidence_json"])),
            normalized_lens_matches=tuple(json.loads(row["normalized_lens_matches_json"])),
            consensus_diagnostics=dict(json.loads(row["consensus_diagnostics_json"])),
            final_answer=row["final_answer"],
        )


def _safe_trace_target_url(value: str) -> str | None:
    """Keep an external HTTPS source URL, never the input Discord CDN URL."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = urlsplit(value)
    except ValueError:
        return None
    host = (parsed.hostname or "").casefold()
    if parsed.scheme != "https" or not host:
        return None
    if host == "discord.com" or host.endswith(".discord.com") or "discordapp" in host:
        return None
    return value
