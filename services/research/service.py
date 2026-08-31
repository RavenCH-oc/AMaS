"""Minimal provider-independent research delegation."""

from __future__ import annotations

from .models import ResearchRequest, ResearchResult
from .provider import ResearchProvider


class ResearchService:
    """Validate the boundary and delegate exactly once to one provider."""

    def __init__(self, provider: ResearchProvider) -> None:
        if not isinstance(provider, ResearchProvider):
            raise TypeError("provider must implement ResearchProvider")
        self._provider = provider

    async def research(self, request: ResearchRequest) -> ResearchResult:
        if not isinstance(request, ResearchRequest):
            raise TypeError("request must be a ResearchRequest")
        result = await self._provider.research(request)
        if not isinstance(result, ResearchResult):
            raise TypeError("provider must return a ResearchResult")
        return result
