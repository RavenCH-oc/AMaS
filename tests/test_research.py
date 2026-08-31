from __future__ import annotations

import unittest
from datetime import datetime, timezone

from services.research import (
    ResearchAuthenticationError,
    ResearchCitation,
    ResearchConfigurationError,
    ResearchFailureClass,
    ResearchInvalidRequestError,
    ResearchMalformedResponseError,
    ResearchRateLimitError,
    ResearchRequest,
    ResearchResult,
    ResearchService,
    ResearchSource,
    ResearchTimeoutError,
    ResearchTransientError,
)
from tests.frozen_slots_contract import assert_unknown_attribute_rejected


def result_for(query: str = "normalized query") -> ResearchResult:
    return ResearchResult(
        original_query=query,
        grounded_text="evidence",
        provider="fake",
        model="fake-model",
        searched_at=datetime.now(timezone.utc),
    )


class FakeProvider:
    def __init__(self, result: object = None, error: Exception | None = None) -> None:
        self.result = result if result is not None else result_for()
        self.error = error
        self.calls: list[ResearchRequest] = []

    async def research(self, request: ResearchRequest) -> ResearchResult:
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        return self.result  # type: ignore[return-value]


class ResearchContractTests(unittest.IsolatedAsyncioTestCase):
    def test_request_requires_string_and_rejects_blank(self) -> None:
        for value in (None, 123, b"query"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                ResearchRequest(value)  # type: ignore[arg-type]
        for value in ("", " \t\r\n "):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ResearchRequest(value)

    def test_request_nfkc_and_whitespace_normalization(self) -> None:
        request = ResearchRequest("  \uff21\uff22\uff23\u3000\u81fa\u7063\n  \u6700\u65b0  ")
        self.assertEqual(request.original_query, "ABC \u81fa\u7063 \u6700\u65b0")

    def test_contracts_are_immutable(self) -> None:
        values = (
            ResearchRequest("query"),
            ResearchSource(uri="https://example.test"),
            ResearchCitation(),
            result_for("query"),
        )
        for value in values:
            with self.subTest(value=type(value).__name__):
                assert_unknown_attribute_rejected(self, value)

    def test_optional_source_metadata_stays_missing(self) -> None:
        source = ResearchSource(uri=" https://example.test/path ")
        self.assertEqual(source.uri, "https://example.test/path")
        self.assertIsNone(source.source_id)
        self.assertIsNone(source.title)
        self.assertIsNone(source.publisher)
        self.assertIsNone(source.published_at)

    def test_result_converts_iterables_to_immutable_tuples(self) -> None:
        source = ResearchSource(uri="https://example.test")
        citation = ResearchCitation(source_id="source-1")
        result = ResearchResult(
            original_query="query",
            grounded_text="evidence",
            provider="fake",
            model="model",
            search_queries=["one", "two"],  # type: ignore[arg-type]
            sources=[source],  # type: ignore[arg-type]
            citations=[citation],  # type: ignore[arg-type]
            warnings=["warning"],  # type: ignore[arg-type]
        )
        self.assertEqual(result.search_queries, ("one", "two"))
        self.assertEqual(result.sources, (source,))
        self.assertEqual(result.citations, (citation,))
        self.assertEqual(result.warnings, ("warning",))

    def test_result_requires_timezone_aware_datetime(self) -> None:
        with self.assertRaises(ValueError):
            ResearchResult(
                original_query="query",
                grounded_text="evidence",
                provider="fake",
                model="model",
                searched_at=datetime.fromisoformat("2026-08-26T00:00:00"),
            )
        self.assertIsNotNone(result_for().searched_at.utcoffset())

    def test_citation_range_contract_is_strict(self) -> None:
        invalid = (
            {"start_index": 0},
            {"start_index": -1, "end_index": 0},
            {"start_index": 2, "end_index": 1},
            {"start_index": 0, "end_index": 1, "offset_unit": "character"},
        )
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ResearchCitation(**kwargs)

    async def test_service_delegates_exactly_once(self) -> None:
        expected = result_for()
        provider = FakeProvider(expected)
        service = ResearchService(provider)
        request = ResearchRequest(" normalized   query ")
        actual = await service.research(request)
        self.assertIs(actual, expected)
        self.assertEqual(provider.calls, [request])

    async def test_service_does_not_retry_provider_failure(self) -> None:
        provider = FakeProvider(error=ResearchTransientError("temporary"))
        service = ResearchService(provider)
        request = ResearchRequest("query")
        with self.assertRaises(ResearchTransientError):
            await service.research(request)
        self.assertEqual(provider.calls, [request])

    async def test_service_rejects_invalid_request_or_provider_result(self) -> None:
        provider = FakeProvider(result="not a result")
        service = ResearchService(provider)
        with self.assertRaises(TypeError):
            await service.research("query")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            await service.research(ResearchRequest("query"))
        self.assertEqual(len(provider.calls), 1)

    def test_failure_classes_are_stable(self) -> None:
        cases = (
            (ResearchConfigurationError, ResearchFailureClass.CONFIGURATION),
            (ResearchAuthenticationError, ResearchFailureClass.AUTHENTICATION),
            (ResearchInvalidRequestError, ResearchFailureClass.INVALID_REQUEST),
            (ResearchRateLimitError, ResearchFailureClass.RATE_LIMIT),
            (ResearchTimeoutError, ResearchFailureClass.TIMEOUT),
            (ResearchTransientError, ResearchFailureClass.TRANSIENT),
            (ResearchMalformedResponseError, ResearchFailureClass.MALFORMED_RESPONSE),
        )
        for error_type, expected in cases:
            with self.subTest(error_type=error_type.__name__):
                self.assertEqual(error_type.failure_class, expected)


if __name__ == "__main__":
    unittest.main()
