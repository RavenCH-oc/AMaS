from __future__ import annotations

import asyncio
import logging
import unittest
from types import SimpleNamespace

from services.research import (
    ResearchAuthenticationError,
    ResearchConfigurationError,
    ResearchInvalidRequestError,
    ResearchMalformedResponseError,
    ResearchRateLimitError,
    ResearchRequest,
    ResearchTimeoutError,
    ResearchTransientError,
)
from services.research.gemini_search_provider import (
    GeminiSearchProvider,
    GeminiSearchSettings,
)


def search_call(*queries: object, singular_query: object = None) -> SimpleNamespace:
    arguments = SimpleNamespace(queries=list(queries)) if queries else SimpleNamespace()
    if singular_query is not None:
        arguments.query = singular_query
    return SimpleNamespace(type="google_search_call", arguments=arguments)


def search_result(*entries: object, is_error: bool = False) -> SimpleNamespace:
    return SimpleNamespace(type="google_search_result", result=list(entries), is_error=is_error)


def url_citation(
    *,
    url: object = "https://docs.example.test/guide",
    title: object = "Guide",
    start_index: object = 0,
    end_index: object = 6,
) -> SimpleNamespace:
    return SimpleNamespace(
        type="url_citation",
        url=url,
        title=title,
        start_index=start_index,
        end_index=end_index,
    )


def text_block(text: object, annotations: object = ()) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text, annotations=list(annotations))


def model_output(*blocks: object) -> SimpleNamespace:
    return SimpleNamespace(type="model_output", content=list(blocks))


def interaction(
    *,
    steps: object | None = None,
    output_text: object = "answer",
    interaction_id: object = "interaction-123",
) -> SimpleNamespace:
    if steps is None:
        steps = [
            search_call("official query"),
            search_result(SimpleNamespace(url="https://docs.example.test/guide", title="Guide")),
            model_output(text_block("answer", [url_citation(end_index=6)])),
        ]
    return SimpleNamespace(
        id=interaction_id,
        status="completed",
        steps=steps,
        output_text=output_text,
    )


class FakeInteractions:
    def __init__(self, response: object | None = None, error: Exception | None = None) -> None:
        self.response = interaction() if response is None else response
        self.error = error
        self.calls: list[dict[str, object]] = []

    async def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeAio:
    def __init__(self, interactions: FakeInteractions) -> None:
        self.interactions = interactions
        self.close_calls = 0

    async def aclose(self) -> None:
        self.close_calls += 1


class ForbiddenSyncInteractions:
    def __init__(self) -> None:
        self.calls = 0

    def create(self, **kwargs: object) -> object:
        self.calls += 1
        raise AssertionError("synchronous path must not be used")


class FakeClient:
    def __init__(self, interactions: FakeInteractions) -> None:
        self.aio = FakeAio(interactions)
        self.interactions = ForbiddenSyncInteractions()


class StatusError(Exception):
    def __init__(self, status_code: int, message: str = "provider detail") -> None:
        super().__init__(message)
        self.status_code = status_code


class CaptureHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


class GeminiSearchProviderTests(unittest.IsolatedAsyncioTestCase):
    def settings(self, **overrides: object) -> GeminiSearchSettings:
        values: dict[str, object] = {
            "api_key": "api-key-private-sentinel",
            "timeout_seconds": 45,
            "thinking_level": "low",
        }
        values.update(overrides)
        return GeminiSearchSettings(**values)  # type: ignore[arg-type]

    async def run_research(
        self,
        response: object,
        *,
        settings: GeminiSearchSettings | None = None,
        owns_client: bool | None = None,
    ) -> tuple[object, GeminiSearchProvider, FakeClient, FakeInteractions]:
        interactions = FakeInteractions(response)
        client = FakeClient(interactions)
        provider = GeminiSearchProvider(
            settings or self.settings(),
            client,
            owns_client=owns_client,
        )
        result = await provider.research(ResearchRequest("private query sentinel"))
        return result, provider, client, interactions

    async def test_exact_async_payload_and_no_forbidden_options(self) -> None:
        result, _, client, interactions = await self.run_research(interaction())
        self.assertEqual(len(interactions.calls), 1)
        payload = interactions.calls[0]
        self.assertEqual(payload["model"], "gemini-3.7-flash")
        self.assertEqual(payload["tools"], [{"type": "google_search"}])
        self.assertIs(payload["store"], False)
        self.assertEqual(payload["generation_config"], {"thinking_level": "low"})
        self.assertEqual(payload["timeout"], 45.0)
        self.assertEqual(
            set(payload),
            {"model", "input", "tools", "store", "timeout", "generation_config"},
        )
        self.assertNotIn("previous_interaction_id", payload)
        self.assertNotIn("background", payload)
        self.assertNotIn("response_schema", payload)
        self.assertEqual(client.interactions.calls, 0)
        self.assertEqual(result.provider, "gemini")

    async def test_worker_instruction_is_research_only(self) -> None:
        _, _, _, interactions = await self.run_research(interaction())
        prompt = interactions.calls[0]["input"]
        self.assertIsInstance(prompt, str)
        self.assertIn("Research query:\nprivate query sentinel", prompt)
        for forbidden in ("AMaS", "Creator", "resonance", "Discord", "persona"):
            self.assertNotIn(forbidden.casefold(), prompt.casefold())

    async def test_all_closed_thinking_levels_are_forwarded(self) -> None:
        for level in ("low", "medium", "high"):
            with self.subTest(level=level):
                _, _, _, interactions = await self.run_research(
                    interaction(), settings=self.settings(thinking_level=level)
                )
                self.assertEqual(
                    interactions.calls[0]["generation_config"],
                    {"thinking_level": level},
                )
        for level in ("", "minimal", "LOW"):
            with self.subTest(invalid=level), self.assertRaises(ValueError):
                self.settings(thinking_level=level)

    async def test_queries_normalize_order_deduplicate_and_support_singular(self) -> None:
        response = interaction(
            steps=[
                search_call("  first   query ", "second query", "first query", 1, ""),
                search_call(singular_query="third　query"),
                search_call(singular_query="second query"),
                search_result(SimpleNamespace(url="https://example.test/one")),
                model_output(text_block("answer")),
            ]
        )
        result, provider, _, _ = await self.run_research(response)
        self.assertEqual(result.search_queries, ("first query", "second query", "third query"))
        self.assertEqual(provider.last_observation.google_search_call_count, 3)

    async def test_sources_deduplicate_by_url_preserve_distinct_paths_and_enrich_title(self) -> None:
        response = interaction(
            steps=[
                search_call("query"),
                search_result(
                    SimpleNamespace(url="HTTPS://Docs.Example.test/guide#fragment"),
                    SimpleNamespace(url="https://docs.example.test/guide", title="Enriched"),
                    SimpleNamespace(url="https://docs.example.test/other"),
                ),
                model_output(text_block("answer")),
            ]
        )
        result, _, _, _ = await self.run_research(response)
        self.assertEqual(len(result.sources), 2)
        self.assertEqual(result.sources[0].uri, "https://docs.example.test/guide")
        self.assertEqual(result.sources[0].title, "Enriched")
        self.assertEqual(result.sources[1].uri, "https://docs.example.test/other")
        self.assertEqual(result.sources[0].domain, "docs.example.test")
        self.assertIsNone(result.sources[0].publisher)
        self.assertIsNone(result.sources[0].published_at)

    async def test_suggestion_html_is_ignored_and_suggestion_only_is_not_grounded(self) -> None:
        secret_html = "<div>suggestion-private-sentinel</div>"
        response = interaction(
            steps=[
                search_call("query"),
                search_result(SimpleNamespace(search_suggestions=secret_html)),
                model_output(text_block("answer")),
            ]
        )
        result, _, _, _ = await self.run_research(response)
        self.assertTrue(result.search_used)
        self.assertFalse(result.grounded)
        self.assertEqual(result.sources, ())
        self.assertIn("search_suggestions_ignored", result.warnings)
        self.assertIn("search_suggestions_only", result.warnings)
        self.assertNotIn(secret_html, repr(result))

    async def test_thought_is_ignored_and_unknown_step_warns_without_leaking(self) -> None:
        response = interaction(
            interaction_id=None,
            steps=[
                SimpleNamespace(type="thought", content="thought-private-sentinel"),
                SimpleNamespace(type="future-private-sentinel", content="future-private-sentinel"),
                search_call("query"),
                search_result(SimpleNamespace(url="https://example.test/source")),
                model_output(text_block("answer")),
            ],
        )
        result, provider, _, _ = await self.run_research(response)
        self.assertIn("unknown_step_type", result.warnings)
        self.assertNotIn("thought-private-sentinel", repr(result))
        self.assertNotIn("future-private-sentinel", repr(result))
        self.assertIn("unknown", provider.last_observation.step_types)
        self.assertIsNone(result.provider_request_id)

    async def test_output_text_preferred_and_model_blocks_are_ordered_fallback(self) -> None:
        preferred = interaction(
            output_text="preferred output",
            steps=[model_output(text_block("fallback output"))],
        )
        result, _, _, _ = await self.run_research(preferred)
        self.assertEqual(result.grounded_text, "preferred output")

        fallback = interaction(
            output_text=None,
            steps=[
                model_output(text_block("first"), text_block("second")),
                model_output(text_block("third")),
            ],
        )
        result, _, _, _ = await self.run_research(fallback)
        self.assertEqual(result.grounded_text, "first\n\nsecond\n\nthird")

    async def test_no_usable_output_is_malformed_response(self) -> None:
        provider = GeminiSearchProvider(
            self.settings(),
            FakeClient(FakeInteractions(interaction(output_text=" ", steps=[search_call("q")]))),
        )
        with self.assertRaises(ResearchMalformedResponseError):
            await provider.research(ResearchRequest("query"))

    async def test_provider_request_id_is_optional_and_must_be_structurally_safe(self) -> None:
        for value, expected in (
            ("request-123", "request-123"),
            (None, None),
            ("unsafe request/query", None),
        ):
            with self.subTest(value=value):
                result, _, _, _ = await self.run_research(interaction(interaction_id=value))
                self.assertEqual(result.provider_request_id, expected)

    async def test_search_used_and_grounded_contracts_are_independent(self) -> None:
        cases = (
            ([model_output(text_block("answer"))], False, False),
            ([search_call("q"), model_output(text_block("answer"))], True, False),
            (
                [
                    search_call("q"),
                    search_result(SimpleNamespace(url="https://example.test/source")),
                    model_output(text_block("answer")),
                ],
                True,
                True,
            ),
        )
        for steps, search_used, grounded in cases:
            with self.subTest(search_used=search_used, grounded=grounded):
                result, _, _, _ = await self.run_research(interaction(steps=steps))
                self.assertEqual(result.search_used, search_used)
                self.assertEqual(result.grounded, grounded)

    async def test_ascii_and_mixed_cjk_citation_byte_offsets_are_preserved(self) -> None:
        for text, quoted in (("answer text", "answer"), ("A臺灣B資料", "臺灣B")):
            encoded = text.encode("utf-8")
            start = encoded.index(quoted.encode("utf-8"))
            end = start + len(quoted.encode("utf-8"))
            response = interaction(
                output_text=text,
                steps=[
                    search_call("q"),
                    search_result(SimpleNamespace(url="https://docs.example.test/guide")),
                    model_output(
                        text_block(
                            text,
                            [url_citation(start_index=start, end_index=end)],
                        )
                    ),
                ],
            )
            result, _, _, _ = await self.run_research(response)
            citation = result.citations[0]
            self.assertEqual(citation.offset_unit, "utf8_byte")
            self.assertEqual(citation.start_index, start)
            self.assertEqual(citation.end_index, end)
            self.assertEqual(
                citation.text.encode("utf-8")[start:end].decode("utf-8"),
                quoted,
            )

    async def test_invalid_citation_ranges_warn_and_are_not_shifted(self) -> None:
        text = "臺灣資料"
        annotations = (
            url_citation(start_index=-1, end_index=1),
            url_citation(start_index=4, end_index=3),
            url_citation(start_index=0, end_index=999),
            url_citation(start_index=1, end_index=3),
            url_citation(start_index=None, end_index=3),
        )
        response = interaction(
            output_text=text,
            steps=[
                search_call("q"),
                search_result(SimpleNamespace(url="https://docs.example.test/guide")),
                model_output(text_block(text, annotations)),
            ],
        )
        result, _, _, _ = await self.run_research(response)
        self.assertEqual(len(result.citations), len(annotations))
        self.assertTrue(all(citation.start_index is None for citation in result.citations))
        self.assertIn("citation_range_invalid", result.warnings)
        self.assertIn("citation_range_incomplete", result.warnings)

    async def test_official_style_suggestions_plus_valid_citation_creates_source(self) -> None:
        suggestion_html = "<div>suggestion-private-r1-sentinel</div>"
        response = interaction(
            steps=[
                search_call("official source query"),
                search_result(SimpleNamespace(search_suggestions=suggestion_html)),
                model_output(
                    text_block(
                        "answer",
                        [
                            url_citation(
                                url="https://Example.test/source#fragment",
                                title="Example Source",
                                start_index=0,
                                end_index=6,
                            )
                        ],
                    )
                ),
            ]
        )
        result, _, _, _ = await self.run_research(response)
        self.assertEqual(len(result.sources), 1)
        self.assertEqual(result.sources[0].uri, "https://example.test/source")
        self.assertEqual(result.sources[0].title, "Example Source")
        self.assertIsNone(result.sources[0].publisher)
        self.assertIsNone(result.sources[0].published_at)
        self.assertEqual(result.citations[0].source_id, result.sources[0].source_id)
        self.assertEqual(result.citations[0].offset_unit, "utf8_byte")
        self.assertTrue(result.search_used)
        self.assertTrue(result.grounded)
        self.assertNotIn("citation_source_unknown", result.warnings)
        self.assertNotIn(suggestion_html, repr(result))

    async def test_search_result_and_same_citation_url_deduplicate(self) -> None:
        response = interaction(
            steps=[
                search_call("q"),
                search_result(SimpleNamespace(url="https://example.test/source")),
                model_output(
                    text_block(
                        "answer",
                        [url_citation(url="https://example.test/source", title="Title")],
                    )
                ),
            ]
        )
        result, _, _, _ = await self.run_research(response)
        self.assertEqual(len(result.sources), 1)
        self.assertEqual(result.sources[0].title, "Title")
        self.assertEqual(result.citations[0].source_id, result.sources[0].source_id)

    async def test_duplicate_citation_urls_create_one_source(self) -> None:
        response = interaction(
            steps=[
                search_call("q"),
                search_result(SimpleNamespace(search_suggestions="<div>ignored</div>")),
                model_output(
                    text_block(
                        "answer",
                        [
                            url_citation(url="https://example.test/source"),
                            url_citation(url="HTTPS://EXAMPLE.TEST/source#fragment"),
                        ],
                    )
                ),
            ]
        )
        result, _, _, _ = await self.run_research(response)
        self.assertEqual(len(result.sources), 1)
        self.assertEqual(len(result.citations), 2)
        self.assertTrue(
            all(citation.source_id == result.sources[0].source_id for citation in result.citations)
        )

    async def test_citation_urls_on_same_domain_preserve_distinct_sources(self) -> None:
        response = interaction(
            steps=[
                search_call("q"),
                model_output(
                    text_block(
                        "answer",
                        [
                            url_citation(url="https://example.test/one"),
                            url_citation(url="https://example.test/two"),
                        ],
                    )
                ),
            ]
        )
        result, _, _, _ = await self.run_research(response)
        self.assertEqual(
            [source.uri for source in result.sources],
            ["https://example.test/one", "https://example.test/two"],
        )
        self.assertNotEqual(result.sources[0].source_id, result.sources[1].source_id)

    async def test_later_citation_title_enriches_existing_source(self) -> None:
        response = interaction(
            steps=[
                search_call("q"),
                search_result(SimpleNamespace(url="https://example.test/source")),
                model_output(
                    text_block(
                        "answer",
                        [
                            url_citation(
                                url="https://example.test/source",
                                title="Provider Title",
                            )
                        ],
                    )
                ),
            ]
        )
        result, _, _, _ = await self.run_research(response)
        self.assertEqual(len(result.sources), 1)
        self.assertEqual(result.sources[0].title, "Provider Title")

    async def test_invalid_or_missing_citation_urls_remain_unlinked(self) -> None:
        response = interaction(
            steps=[
                search_call("q"),
                model_output(
                    text_block(
                        "answer",
                        [
                            url_citation(url=None),
                            url_citation(url="not-a-url"),
                            url_citation(url="ftp://example.test/source"),
                            url_citation(url="https://user:pass@example.test/source"),
                        ],
                    )
                ),
            ]
        )
        result, _, _, _ = await self.run_research(response)
        self.assertEqual(result.sources, ())
        self.assertTrue(all(citation.source_id is None for citation in result.citations))
        self.assertIn("citation_url_missing_or_invalid", result.warnings)
        self.assertTrue(result.search_used)
        self.assertFalse(result.grounded)

    async def test_partial_and_unknown_annotations_warn(self) -> None:
        response = interaction(
            steps=[
                model_output(
                    text_block(
                        "answer",
                        [object(), SimpleNamespace(type="file_citation")],
                    )
                )
            ]
        )
        result, _, _, _ = await self.run_research(response)
        self.assertIn("citation_metadata_incomplete", result.warnings)
        self.assertIn("unknown_annotation_type", result.warnings)

    async def test_provider_errors_map_without_retry_or_raw_detail(self) -> None:
        cases = (
            (StatusError(401, "authorization-private-sentinel"), ResearchAuthenticationError),
            (StatusError(400), ResearchInvalidRequestError),
            (StatusError(429), ResearchRateLimitError),
            (StatusError(503), ResearchTransientError),
            (ConnectionError("network-private-sentinel"), ResearchTransientError),
            (TimeoutError("timeout-private-sentinel"), ResearchTimeoutError),
        )
        for error, expected in cases:
            with self.subTest(expected=expected.__name__):
                interactions = FakeInteractions(error=error)
                provider = GeminiSearchProvider(self.settings(), FakeClient(interactions))
                with self.assertRaises(expected) as raised:
                    await provider.research(ResearchRequest("query-private-sentinel"))
                self.assertEqual(len(interactions.calls), 1)
                self.assertNotIn("private-sentinel", str(raised.exception))

    async def test_cancelled_error_propagates(self) -> None:
        class BlockingInteractions(FakeInteractions):
            async def create(self, **kwargs: object) -> object:
                self.calls.append(kwargs)
                await asyncio.Event().wait()
                return interaction()

        interactions = BlockingInteractions()
        provider = GeminiSearchProvider(self.settings(), FakeClient(interactions))
        task = asyncio.create_task(provider.research(ResearchRequest("query")))
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(len(interactions.calls), 1)

    async def test_owned_client_close_is_async_idempotent_after_success_or_failure(self) -> None:
        for interactions in (
            FakeInteractions(),
            FakeInteractions(error=ConnectionError()),
        ):
            with self.subTest(error=interactions.error is not None):
                client = FakeClient(interactions)
                provider = GeminiSearchProvider(
                    self.settings(), client, owns_client=True
                )
                try:
                    await provider.research(ResearchRequest("query"))
                except ResearchTransientError:
                    pass
                await provider.close()
                await provider.close()
                self.assertEqual(client.aio.close_calls, 1)

    async def test_injected_client_is_not_closed_unless_ownership_is_explicit(self) -> None:
        client = FakeClient(FakeInteractions())
        provider = GeminiSearchProvider(self.settings(), client)
        await provider.close()
        self.assertEqual(client.aio.close_calls, 0)

    async def test_structural_logs_exclude_all_content_and_secret_sentinels(self) -> None:
        evidence = "evidence-private-sentinel"
        private_url = "https://url-private-sentinel.example/source"
        private_title = "title-private-sentinel"
        private_suggestion = "<div>suggestion-private-log-sentinel</div>"
        response = interaction(
            output_text=evidence,
            steps=[
                search_call("query-private-sentinel"),
                search_result(SimpleNamespace(search_suggestions=private_suggestion)),
                model_output(
                    text_block(
                        evidence,
                        [url_citation(url=private_url, title=private_title)],
                    )
                ),
            ],
        )
        logger = logging.getLogger("tests.gemini.privacy")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        handler = CaptureHandler()
        logger.addHandler(handler)
        try:
            interactions = FakeInteractions(response)
            provider = GeminiSearchProvider(
                self.settings(), FakeClient(interactions), logger=logger
            )
            result = await provider.research(ResearchRequest("request-private-sentinel"))
        finally:
            logger.removeHandler(handler)

        self.assertEqual(
            [record.getMessage() for record in handler.records],
            ["research_request_started", "research_request_completed"],
        )
        rendered = repr(
            [
                (
                    record.getMessage(),
                    getattr(record, "research_fields", None),
                )
                for record in handler.records
            ]
        )
        for sentinel in (
            "request-private-sentinel",
            "query-private-sentinel",
            evidence,
            private_url,
            private_title,
            private_suggestion,
            "api-key-private-sentinel",
            "authorization-private-sentinel",
        ):
            self.assertNotIn(sentinel, rendered)
        self.assertFalse(hasattr(result, "raw_interaction"))
        self.assertFalse(hasattr(result, "raw_response"))

    def test_provider_construction_without_injected_client_requires_key(self) -> None:
        with self.assertRaises(ResearchConfigurationError):
            GeminiSearchProvider(GeminiSearchSettings(api_key=None))


if __name__ == "__main__":
    unittest.main()
