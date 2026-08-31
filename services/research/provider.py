"""Provider protocol for application-owned research requests and results."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .models import ResearchRequest, ResearchResult


@runtime_checkable
class ResearchProvider(Protocol):
    async def research(self, request: ResearchRequest) -> ResearchResult:
        """Perform exactly one provider research operation."""
