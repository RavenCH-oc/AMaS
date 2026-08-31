"""Owner-gated safe presentation of expiring text-search diagnostic traces."""

from __future__ import annotations

from services.text_search_debug_trace import (
    TextSearchDebugTrace,
    TextSearchDebugTraceRepository,
)


class AdminTextSearchTraceHandler:
    def __init__(self, repository: TextSearchDebugTraceRepository | None, *, owner_lookup_enabled: bool) -> None:
        self._repository = repository
        self._owner_lookup_enabled = owner_lookup_enabled

    @property
    def available(self) -> bool:
        return self._repository is not None and self._owner_lookup_enabled

    async def recent(self) -> tuple[TextSearchDebugTrace, ...]:
        return await self._repository.recent() if self.available else ()  # type: ignore[union-attr]

    async def by_message_id(self, message_id: int) -> TextSearchDebugTrace | None:
        if not self.available:
            return None
        assert self._repository is not None
        return (
            await self._repository.get_by_request_message_id(message_id)
            or await self._repository.get_by_response_message_id(message_id)
        )

    async def search(self, text: str) -> tuple[TextSearchDebugTrace, ...]:
        return await self._repository.search(text) if self.available else ()  # type: ignore[union-attr]


def format_text_trace_summary(trace: TextSearchDebugTrace) -> str:
    return (
        f"時間：{trace.created_at.isoformat()}\n"
        f"trace_id：{trace.trace_id}\n"
        f"request_message_id：{trace.request_message_id or 'none'}\n"
        f"intent：{trace.intent}\n"
        f"search_mode：{trace.search_mode}\n"
        f"lyric_match_type：{trace.lyric_match_type or 'none'}\n"
        f"final answer：{_truncate(trace.final_answer, 500)}\n"
        f"support_count：{len(trace.selected_evidence)}"
    )


def format_text_trace_detail(trace: TextSearchDebugTrace) -> str:
    lines = [format_text_trace_summary(trace)]
    lyric_queries = [
        query for query in trace.normalized_query_plan
        if isinstance(query.get("normalized_query"), str)
    ]
    if lyric_queries:
        lines.extend(("", "normalized lyric queries:"))
        for query in lyric_queries[:3]:
            normalized = query["normalized_query"]
            assert isinstance(normalized, str)
            lines.append(f"- {_truncate(normalized, 240)}")
    lines.extend(("", "supporting sources:"))
    for source in trace.selected_evidence[:5]:
        title = source.get("title")
        domain = source.get("source_domain")
        url = source.get("target_url")
        if all(isinstance(value, str) and value.strip() for value in (title, domain, url)):
            lines.append(f"- {_truncate(title, 180)} — {domain}\n  {url}")
    if len(lines) == 3:
        lines.append("- none")
    return _truncate("\n".join(lines), 1_900)


def _truncate(value: str, maximum: int) -> str:
    return value if len(value) <= maximum else value[: maximum - 1] + "…"
