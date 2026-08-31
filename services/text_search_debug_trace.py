"""Short-lived, bounded SQLite traces for text-search answers.

These records are diagnostic aids, not conversation memory.  They deliberately
exclude credentials, prompts, ambient conversation, and unbounded result data.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from services.search.lyric_evidence import LyricEvidenceResolution
from services.search.models import SearchEvidenceBundle, SearchEvidenceItem, SearchPlan


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TextSearchDiagnosticTraceSettings:
    enabled: bool = True
    retention_minutes: int = 60
    max_records: int = 500
    owner_lookup_enabled: bool = True


@dataclass(frozen=True, slots=True)
class TextSearchTracePayload:
    request_id: str
    request_message_id: int | None
    intent: str
    search_mode: str
    reason_codes: tuple[str, ...]
    normalized_query_plan: tuple[dict[str, object], ...]
    normalized_search_results: tuple[dict[str, object], ...]
    selected_evidence: tuple[dict[str, object], ...]
    rejected_evidence_diagnostics: dict[str, object]
    answer_claims: tuple[dict[str, object], ...]
    final_answer: str
    citations: tuple[dict[str, object], ...]
    lyric_match_type: str | None = None
    exact_match_result_positions: tuple[int, ...] = ()
    localized_title_lookup_status: str = "not_applicable"
    lyric_query_stage: str = "not_applicable"


@dataclass(frozen=True, slots=True)
class TextSearchDebugTrace:
    trace_id: str
    request_id: str
    request_message_id: int | None
    response_message_id: int | None
    created_at: datetime
    expires_at: datetime
    intent: str
    search_mode: str
    reason_codes: tuple[str, ...]
    final_answer: str
    normalized_query_plan: tuple[dict[str, object], ...]
    normalized_search_results: tuple[dict[str, object], ...]
    selected_evidence: tuple[dict[str, object], ...]
    rejected_evidence_diagnostics: dict[str, object]
    lyric_match_type: str | None
    localized_title_lookup_status: str
    lyric_query_stage: str


class TextSearchDebugTraceRepository:
    def __init__(self, database_path: Path, settings: TextSearchDiagnosticTraceSettings) -> None:
        self._path = database_path
        self._settings = settings

    async def initialize(self) -> int:
        return await asyncio.to_thread(self._initialize_sync)

    async def write(self, payload: TextSearchTracePayload, response_message_id: int | None) -> str | None:
        if not self._settings.enabled:
            return None
        return await asyncio.to_thread(self._write_sync, payload, response_message_id)

    async def get_by_response_message_id(self, message_id: int) -> TextSearchDebugTrace | None:
        return await asyncio.to_thread(self._one, "response_message_id = ?", (message_id,))

    async def get_by_request_message_id(self, message_id: int) -> TextSearchDebugTrace | None:
        return await asyncio.to_thread(self._one, "request_message_id = ?", (message_id,))

    async def recent(self, limit: int = 10) -> tuple[TextSearchDebugTrace, ...]:
        return await asyncio.to_thread(self._many, "", (), max(1, min(limit, 10)))

    async def search(self, text: str, limit: int = 10) -> tuple[TextSearchDebugTrace, ...]:
        if not text.strip():
            return ()
        needle = f"%{text.strip()}%"
        return await asyncio.to_thread(
            self._many,
            "AND (final_answer LIKE ? OR intent LIKE ? OR selected_evidence_json LIKE ?)",
            (needle, needle, needle), max(1, min(limit, 10)),
        )

    def _connect(self) -> sqlite3.Connection:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self._path, timeout=5, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    def _initialize_sync(self) -> int:
        with closing(self._connect()) as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS text_search_debug_trace (
                    trace_id TEXT PRIMARY KEY, request_id TEXT NOT NULL,
                    request_message_id INTEGER NULL, response_message_id INTEGER NULL,
                    created_at TEXT NOT NULL, expires_at TEXT NOT NULL,
                    intent TEXT NOT NULL, search_mode TEXT NOT NULL,
                    reason_codes_json TEXT NOT NULL, normalized_query_plan_json TEXT NOT NULL,
                    normalized_search_results_json TEXT NOT NULL, selected_evidence_json TEXT NOT NULL,
                    rejected_evidence_diagnostics_json TEXT NOT NULL, answer_claims_json TEXT NOT NULL,
                    final_answer TEXT NOT NULL, citations_json TEXT NOT NULL,
                    lyric_match_type TEXT NULL, exact_match_result_positions_json TEXT NOT NULL,
                    localized_title_lookup_status TEXT NOT NULL,
                    lyric_query_stage TEXT NOT NULL DEFAULT 'not_applicable'
                )"""
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(text_search_debug_trace)")
            }
            if "lyric_query_stage" not in columns:
                connection.execute(
                    "ALTER TABLE text_search_debug_trace ADD COLUMN lyric_query_stage TEXT NOT NULL DEFAULT 'not_applicable'"
                )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_text_trace_response ON text_search_debug_trace(response_message_id)")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_text_trace_expires ON text_search_debug_trace(expires_at)")
            return self._cleanup_sync(connection)

    def _write_sync(self, payload: TextSearchTracePayload, response_message_id: int | None) -> str:
        now = datetime.now(timezone.utc)
        expires = now + timedelta(minutes=self._settings.retention_minutes)
        trace_id = str(uuid4())
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                cleanup_count = self._cleanup_sync(connection, now)
                connection.execute(
                    """INSERT INTO text_search_debug_trace (
                        trace_id, request_id, request_message_id, response_message_id,
                        created_at, expires_at, intent, search_mode, reason_codes_json,
                        normalized_query_plan_json, normalized_search_results_json,
                        selected_evidence_json, rejected_evidence_diagnostics_json,
                        answer_claims_json, final_answer, citations_json,
                        lyric_match_type, exact_match_result_positions_json,
                        localized_title_lookup_status, lyric_query_stage
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        trace_id, payload.request_id, payload.request_message_id, response_message_id,
                        now.isoformat(), expires.isoformat(), payload.intent, payload.search_mode,
                        _json(payload.reason_codes), _json(payload.normalized_query_plan),
                        _json(payload.normalized_search_results), _json(payload.selected_evidence),
                        _json(payload.rejected_evidence_diagnostics), _json(payload.answer_claims),
                        payload.final_answer[:2_000], _json(payload.citations), payload.lyric_match_type,
                        _json(payload.exact_match_result_positions), payload.localized_title_lookup_status,
                        payload.lyric_query_stage,
                    ),
                )
                overflow = connection.execute(
                    "SELECT trace_id FROM text_search_debug_trace ORDER BY created_at DESC LIMIT -1 OFFSET ?",
                    (self._settings.max_records,),
                ).fetchall()
                if overflow:
                    connection.executemany("DELETE FROM text_search_debug_trace WHERE trace_id = ?", ((row["trace_id"],) for row in overflow))
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        logger.info(
            "Text search diagnostic trace written text_search_trace_written=true "
            "diagnostic_trace_ttl_minutes=%d diagnostic_trace_support_count=%d "
            "diagnostic_trace_cleanup_count=%d.",
            self._settings.retention_minutes, len(payload.selected_evidence), cleanup_count,
        )
        return trace_id

    def _cleanup_sync(self, connection: sqlite3.Connection, now: datetime | None = None) -> int:
        return connection.execute(
            "DELETE FROM text_search_debug_trace WHERE expires_at <= ?",
            ((now or datetime.now(timezone.utc)).isoformat(),),
        ).rowcount

    def _one(self, condition: str, values: tuple[object, ...]) -> TextSearchDebugTrace | None:
        rows = self._many(f"AND {condition}", values, 1)
        return rows[0] if rows else None

    def _many(self, suffix: str, values: tuple[object, ...], limit: int) -> tuple[TextSearchDebugTrace, ...]:
        with closing(self._connect()) as connection:
            cleanup_count = self._cleanup_sync(connection)
            rows = connection.execute(
                "SELECT * FROM text_search_debug_trace WHERE expires_at > ? " + suffix + " ORDER BY created_at DESC LIMIT ?",
                (datetime.now(timezone.utc).isoformat(), *values, limit),
            ).fetchall()
        logger.info(
            "Text search diagnostic trace lookup text_search_trace_lookup_result_count=%d "
            "diagnostic_trace_cleanup_count=%d.", len(rows), cleanup_count,
        )
        return tuple(_row(row) for row in rows)


def make_trace_payload(
    *, request_id: str, request_message_id: int | None, intent: str,
    search_mode: str, reason_codes: tuple[str, ...], plan: SearchPlan | None,
    bundle: SearchEvidenceBundle | None, final_answer: str,
    lyric_resolution: LyricEvidenceResolution | None = None,
    supporting_items: tuple[SearchEvidenceItem, ...] | None = None,
    localized_title_lookup_status: str = "not_requested",
    lyric_match_type: str | None = None,
    rejected_evidence_diagnostics: dict[str, object] | None = None,
    lyric_query_stage: str | None = None,
    extra_diagnostics: dict[str, object] | None = None,
) -> TextSearchTracePayload:
    queries = tuple(
        ({
            "query_id": query.query_id,
            "source": query.source,
            "character_count": len(query.text),
        })
        for query in (plan.queries if plan is not None else ())
    )
    items = tuple(
        {"title": item.title[:240], "source_domain": item.source_domain,
         "snippet": item.snippet[:160], "target_url": item.url, "rank": item.rank,
         "provider": item.provider_name, "result_type": item.result_type}
        for item in (bundle.items[:10] if bundle is not None else ())
    )
    supporting = (
        supporting_items
        if supporting_items is not None
        else lyric_resolution.supporting_items if lyric_resolution is not None else ()
    )
    if lyric_resolution is not None:
        supporting = tuple(dict.fromkeys(
            (*supporting, *lyric_resolution.metadata_items)
        ))
    evidence = tuple(
        {"title": item.title[:240], "source_domain": item.source_domain,
         "snippet": item.snippet[:160], "target_url": item.url, "rank": item.rank,
         "provider": item.provider_name, "result_type": item.result_type}
        for item in supporting[:5]
    )
    return TextSearchTracePayload(
        request_id=request_id, request_message_id=request_message_id, intent=intent,
        search_mode=search_mode, reason_codes=reason_codes,
        normalized_query_plan=queries, normalized_search_results=items,
        selected_evidence=evidence,
        rejected_evidence_diagnostics=(
            {
                "rejected_count": lyric_resolution.rejected_count if lyric_resolution else 0,
                "exact_match_count": lyric_resolution.exact_match_count if lyric_resolution else 0,
                "ordered_near_exact_count": lyric_resolution.near_match_count if lyric_resolution else 0,
                "distinctive_fragment_count": lyric_resolution.partial_match_count if lyric_resolution else 0,
                "canonical_song_title_source": (
                    lyric_resolution.canonical_song_title_source if lyric_resolution else None
                ),
                "song_title_candidate_count": (
                    lyric_resolution.song_title_candidate_count if lyric_resolution else 0
                ),
                "work_name_candidate_count": (
                    lyric_resolution.work_name_candidate_count if lyric_resolution else 0
                ),
                "canonical_song_title_verified": (
                    lyric_resolution.canonical_song_title_verified if lyric_resolution else False
                ),
                "work_name_verified": (
                    lyric_resolution.work_name_verified if lyric_resolution else False
                ),
                "metadata_relation_verified": (
                    lyric_resolution.metadata_relation_verified if lyric_resolution else False
                ),
                "metadata_relation_type": (
                    lyric_resolution.metadata_relation_type if lyric_resolution else None
                ),
                "song_title_source_type": (
                    lyric_resolution.song_title_source_type if lyric_resolution else None
                ),
                "work_name_source_type": (
                    lyric_resolution.work_name_source_type if lyric_resolution else None
                ),
                "metadata_candidate_role_counts": (
                    dict(lyric_resolution.metadata_candidate_role_counts)
                    if lyric_resolution else {}
                ),
                "title_segment_count": (
                    lyric_resolution.title_segment_count if lyric_resolution else 0
                ),
                "song_role_evidence_candidate_count": (
                    lyric_resolution.song_role_evidence_candidate_count
                    if lyric_resolution else 0
                ),
                "work_role_evidence_candidate_count": (
                    lyric_resolution.work_role_evidence_candidate_count
                    if lyric_resolution else 0
                ),
                "unknown_role_candidate_count": (
                    lyric_resolution.unknown_role_candidate_count
                    if lyric_resolution else 0
                ),
                "song_candidate_rejection_reason_counts": (
                    dict(lyric_resolution.song_candidate_rejection_reason_counts)
                    if lyric_resolution else {}
                ),
                "song_work_field_collision_count": (
                    lyric_resolution.song_work_field_collision_count
                    if lyric_resolution else 0
                ),
                "canonical_song_title_verification_basis": (
                    lyric_resolution.canonical_song_title_verification_basis
                    if lyric_resolution else None
                ),
                "work_name_verification_basis": (
                    lyric_resolution.work_name_verification_basis
                    if lyric_resolution else None
                ),
                "metadata_resolver_invoked": (
                    lyric_resolution.metadata_resolver_invoked if lyric_resolution else False
                ),
                "metadata_resolver_output_candidate_count": (
                    lyric_resolution.metadata_resolver_output_candidate_count
                    if lyric_resolution else 0
                ),
                "metadata_resolver_rejected_candidate_count": (
                    lyric_resolution.metadata_resolver_rejected_candidate_count
                    if lyric_resolution else 0
                ),
                # Hints are query-only and recorded as a count here so that
                # normal diagnostic persistence never stores new unverified
                # entity text solely for this fallback path.
                "youtube_search_hint_count": (
                    len(lyric_resolution.youtube_search_hints)
                    if lyric_resolution else 0
                ),
                **(rejected_evidence_diagnostics or {}),
                **(extra_diagnostics or {}),
            }
        ),
        answer_claims=(({"evidence_type": "snippet_supported"},) if evidence else ()),
        final_answer=final_answer, citations=evidence,
        lyric_match_type=(
            lyric_resolution.lyric_match_type if lyric_resolution else lyric_match_type
        ),
        exact_match_result_positions=(
            lyric_resolution.exact_match_result_positions if lyric_resolution else ()
        ),
        localized_title_lookup_status=localized_title_lookup_status,
        lyric_query_stage=(
            lyric_query_stage
            if lyric_query_stage is not None
            else "relaxed" if any(query.get("source") == "lyric_relaxed" for query in queries)
            else "exact" if any(str(query.get("source", "")).startswith("lyric_exact") for query in queries)
            else "not_run"
        ),
    )


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _row(row: sqlite3.Row) -> TextSearchDebugTrace:
    return TextSearchDebugTrace(
        trace_id=row["trace_id"], request_id=row["request_id"],
        request_message_id=row["request_message_id"], response_message_id=row["response_message_id"],
        created_at=datetime.fromisoformat(row["created_at"]), expires_at=datetime.fromisoformat(row["expires_at"]),
        intent=row["intent"], search_mode=row["search_mode"],
        reason_codes=tuple(json.loads(row["reason_codes_json"])), final_answer=row["final_answer"],
        normalized_query_plan=tuple(json.loads(row["normalized_query_plan_json"])),
        normalized_search_results=tuple(json.loads(row["normalized_search_results_json"])),
        selected_evidence=tuple(json.loads(row["selected_evidence_json"])),
        rejected_evidence_diagnostics=dict(json.loads(row["rejected_evidence_diagnostics_json"])),
        lyric_match_type=row["lyric_match_type"],
        localized_title_lookup_status=row["localized_title_lookup_status"],
        lyric_query_stage=row["lyric_query_stage"],
    )
