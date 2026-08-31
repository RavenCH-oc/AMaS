"""Provider-neutral search protocol with a fixture-only fake implementation."""

import time
from datetime import datetime, timezone
from typing import Protocol

from .models import (
    SearchExecutionContext,
    SearchQuery,
    SearchResponse,
    SearchResultItem,
)


class SearchProvider(Protocol):
    async def search(
        self, query: SearchQuery, context: SearchExecutionContext
    ) -> SearchResponse:
        """Search one bounded query; production HTTP is intentionally absent."""


class FakeSearchProvider:
    """Fixture-only search provider.  It has no HTTP client or external access."""

    provider_name = "fake_search"

    def __init__(self, fixtures: dict[str, tuple[SearchResultItem, ...]] | None = None) -> None:
        self._fixtures = dict(fixtures or {})
        self.calls: list[SearchQuery] = []

    async def search(
        self, query: SearchQuery, context: SearchExecutionContext
    ) -> SearchResponse:
        del context
        started = time.monotonic()
        self.calls.append(query)
        items = self._fixtures.get(query.text, ())
        return SearchResponse(
            query=query,
            items=items,
            provider_name=self.provider_name,
            request_duration_ms=round((time.monotonic() - started) * 1000),
            success=True,
        )


def example_phone_fixture() -> dict[str, tuple[SearchResultItem, ...]]:
    """The documented, local-only fake fixture; it is never production wired."""
    return {
        "ExamplePhone X2 release date": (
            SearchResultItem(
                result_id="examplephone-x2-announcement",
                title="ExamplePhone X2 Official Announcement",
                url="https://example.test/x2",
                snippet="The X2 was announced on 2026-07-10.",
                source_domain="example.test",
                published_at=datetime(2026, 7, 10, tzinfo=timezone.utc),
                retrieved_at_utc=datetime.now(timezone.utc),
                rank=1,
                source_type="official",
                provider_name=FakeSearchProvider.provider_name,
            ),
        ),
    }
