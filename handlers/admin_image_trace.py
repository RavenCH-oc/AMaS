"""Owner-gated, bounded presentation of short-lived image research traces."""

from __future__ import annotations

from services.image_research_debug_trace import (
    ImageResearchDebugTrace,
    ImageResearchDebugTraceRepository,
)


class AdminImageTraceHandler:
    """Expose only safe, expired-aware trace summaries to existing admins."""

    def __init__(
        self,
        repository: ImageResearchDebugTraceRepository | None,
        *,
        owner_lookup_enabled: bool,
    ) -> None:
        self._repository = repository
        self._owner_lookup_enabled = owner_lookup_enabled

    @property
    def available(self) -> bool:
        return self._repository is not None and self._owner_lookup_enabled

    async def recent(self) -> tuple[ImageResearchDebugTrace, ...]:
        if not self.available:
            return ()
        assert self._repository is not None
        return await self._repository.recent()

    async def by_message_id(self, message_id: int) -> ImageResearchDebugTrace | None:
        if not self.available:
            return None
        assert self._repository is not None
        trace = await self._repository.get_by_request_message_id(message_id)
        if trace is not None:
            return trace
        return await self._repository.get_by_response_message_id(message_id)

    async def by_trace_id(self, trace_id: str) -> ImageResearchDebugTrace | None:
        if not self.available:
            return None
        assert self._repository is not None
        return await self._repository.get_by_trace_id(trace_id)

    async def search(self, text: str) -> tuple[ImageResearchDebugTrace, ...]:
        if not self.available:
            return ()
        assert self._repository is not None
        return await self._repository.search(text)


def format_trace_summary(trace: ImageResearchDebugTrace) -> str:
    """Render metadata and a bounded final answer without raw provider payloads."""
    support_count = _diagnostic_int(trace, "support_count")
    domain_count = _diagnostic_int(trace, "domain_count")
    return (
        f"時間：{trace.created_at.isoformat()}\n"
        f"trace_id：{trace.trace_id}\n"
        f"request_message_id：{trace.request_message_id or 'none'}\n"
        f"backend：{trace.backend}\n"
        f"consensus_status：{trace.consensus_status}\n"
        f"entity_type：{trace.entity_type or 'unknown'}\n"
        f"final answer：{_truncate(trace.final_answer, 500)}\n"
        f"support_count：{support_count}\n"
        f"domain_count：{domain_count}"
    )


def format_trace_detail(trace: ImageResearchDebugTrace) -> str:
    """Show only normalized winning sources and bounded diagnostic metadata."""
    lines = [format_trace_summary(trace), "", "supporting sources:"]
    for source in trace.supporting_evidence[:5]:
        title = source.get("title")
        domain = source.get("source_domain")
        target_url = source.get("target_url")
        if all(isinstance(value, str) and value.strip() for value in (title, domain, target_url)):
            lines.append(f"- {_truncate(title, 180)} — {domain}\n  {target_url}")
    if len(lines) == 3:
        lines.append("- none")
    lines.extend(("", "consensus diagnostics:"))
    for key in ("support_count", "domain_count", "confidence", "answer_basis"):
        value = trace.consensus_diagnostics.get(key)
        if isinstance(value, (str, int, float)):
            lines.append(f"- {key}={value}")
    return _truncate("\n".join(lines), 1_900)


def _diagnostic_int(trace: ImageResearchDebugTrace, name: str) -> int:
    value = trace.consensus_diagnostics.get(name)
    return value if type(value) is int else 0


def _truncate(value: str, maximum: int) -> str:
    return value if len(value) <= maximum else value[: maximum - 1] + "…"
