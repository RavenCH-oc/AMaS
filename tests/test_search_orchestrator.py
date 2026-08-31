"""Request-local fake-search flow tests with no Discord, HTTP, or LLM service."""

import unittest
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace

from services.config_loader import (
    SearchExecutionSettings,
    SearchPolicySettings,
    SearchSettings,
)
from services.application.lifecycle import ApplicationLifecycle
from services.observability.health_registry import HealthRegistry
from services.search.brave_errors import SearchInvalidResponseError
from services.search.evidence_bundle_builder import EvidenceBundleBuilder
from services.search.models import (
    ResearchScratchState,
    SearchDecision,
    SearchExecutionContext,
    SearchMode,
    SearchOverride,
    SearchPlan,
    SearchPolicyInput,
    SearchQuery,
    SearchResponse,
    SearchResultItem,
)
from services.search.search_result_normalizer import SearchResultNormalizer
from services.search.search_orchestrator import (
    SearchOrchestrator,
    SearchExecutionFailedError,
    SearchProviderUnavailableError,
)
from services.search.search_plan_builder import SearchPlanBuilder
from services.search.search_policy_engine import SearchPolicyEngine
from services.search.search_provider import FakeSearchProvider, example_phone_fixture
from services.search.fake_search_tool import FakeWebSearchTool
from services.tools.tool_registry import ToolRegistry


def settings() -> SearchPolicySettings:
    return SearchPolicySettings(
        automatic_detection_enabled=True,
        explicit_command_enabled=True,
        image_clue_extraction_enabled=True,
        force_search_on_correction_request=True,
        force_search_on_verification_request=True,
        force_search_on_recent_time_terms=True,
        force_search_on_price_terms=True,
        force_search_on_version_terms=True,
        force_search_on_law_policy_terms=True,
        force_search_on_news_terms=True,
        auto_search_on_unknown_entity=True,
        max_query_count=4,
        max_query_characters=240,
        max_clue_characters=2000,
    )


def context() -> SearchExecutionContext:
    return SearchExecutionContext("request-1", 1, 2, 3, datetime.now(timezone.utc))


class SearchOrchestratorTests(unittest.IsolatedAsyncioTestCase):
    def _orchestrator(self, *, provider: object | None = None) -> SearchOrchestrator:
        policy = settings()
        configuration = SearchSettings(True, policy, False)
        return SearchOrchestrator(
            configuration,
            SearchPolicyEngine(policy),
            SearchPlanBuilder(policy),
            provider=provider,  # type: ignore[arg-type]
            is_fake_provider=provider is not None,
        )

    async def test_required_search_without_provider_is_a_safe_failure(self) -> None:
        with self.assertRaises(SearchProviderUnavailableError):
            await self._orchestrator().run(
                SearchPolicyInput("ExamplePhone X2 release date", is_explicit_search_command=True),
                context(), override=SearchOverride.FORCE_SEARCH,
            )

    async def test_explicit_command_can_be_disabled_without_a_provider_call(self) -> None:
        policy = settings()
        disabled_policy = replace(policy, explicit_command_enabled=False)
        orchestrator = SearchOrchestrator(
            SearchSettings(True, disabled_policy, False),
            SearchPolicyEngine(disabled_policy),
            SearchPlanBuilder(disabled_policy),
        )
        from services.search.search_orchestrator import SearchDisabledError
        with self.assertRaises(SearchDisabledError):
            await orchestrator.run(
                SearchPolicyInput("ExamplePhone X2 release date", is_explicit_search_command=True),
                context(), override=SearchOverride.FORCE_SEARCH,
            )

    async def test_fake_provider_runs_only_the_local_fixture(self) -> None:
        provider = FakeSearchProvider(example_phone_fixture())
        execution_context = context()
        result = await self._orchestrator(provider=provider).run(
            SearchPolicyInput("ExamplePhone X2 release date", is_explicit_search_command=True),
            execution_context, override=SearchOverride.FORCE_SEARCH,
        )
        self.assertTrue(result.search_performed)
        self.assertIs(result.execution_context, execution_context)
        self.assertEqual(len(provider.calls), 2)
        self.assertEqual(provider.calls[1].source, "temporal_followup")
        self.assertEqual(result.scratch.responses[0].items[0].url, "https://example.test/x2")

    async def test_auto_with_no_provider_keeps_direct_answer_path(self) -> None:
        result = await self._orchestrator().run(
            SearchPolicyInput("NewEntity", user_claims_information_is_new=True), context()
        )
        self.assertFalse(result.search_performed)
        self.assertEqual(result.scratch.responses, ())

    async def test_lyric_search_stops_after_verified_exact_phrase(self) -> None:
        lyric = "you will get to say hello to my jaws"
        item = SearchResultItem(
            "lyric", "Example Song Lyrics", "https://example.test/song", lyric,
            "example.test", None, datetime.now(timezone.utc), 1, "news", "fake_search",
        )
        provider = FakeSearchProvider({f'"{lyric}"': (item,)})
        await self._orchestrator(provider=provider).run(
            SearchPolicyInput(f'"{lyric}" 是哪首歌的歌詞'), context(),
        )
        self.assertEqual(
            ["lyric_exact"],
            [query.source for query in provider.calls],
        )

    async def test_lyric_relaxed_query_runs_after_exact_stage_has_no_verified_match(self) -> None:
        lyric = "you will get to say hello to my jaws"
        unrelated = SearchResultItem(
            "other", "My Last Breath Lyrics", "https://example.test/other",
            "last breath words", "example.test", None, datetime.now(timezone.utc), 1,
            "news", "fake_search",
        )
        provider = FakeSearchProvider({
            f'"{lyric}"': (unrelated,),
            f'"{lyric}" lyrics': (unrelated,),
            '"get to say hello to my jaws" lyrics': (),
        })
        await self._orchestrator(provider=provider).run(
            SearchPolicyInput(f'"{lyric}" 是哪首歌的歌詞'), context(),
        )
        self.assertEqual(
            ["lyric_exact", "lyric_exact_with_keyword", "lyric_relaxed"],
            [query.source for query in provider.calls],
        )

    async def test_scratch_state_has_no_context_or_persistence_api(self) -> None:
        result = await self._orchestrator().run(SearchPolicyInput("1+1"), context())
        self.assertFalse(hasattr(result.scratch, "save"))
        self.assertFalse(hasattr(result.scratch, "conversation_messages"))

    async def test_fake_search_tool_is_not_presented_until_development_enables_it(self) -> None:
        registry = ToolRegistry()
        registry.register(FakeWebSearchTool(FakeSearchProvider(example_phone_fixture())))
        self.assertEqual(registry.list_enabled_definitions(), ())
        development_registry = ToolRegistry()
        development_registry.register(
            FakeWebSearchTool(FakeSearchProvider(example_phone_fixture()), enabled=True)
        )
        self.assertEqual(
            development_registry.list_enabled_definitions()[0].name, "fake_web_search"
        )

    async def test_health_records_only_safe_search_metadata(self) -> None:
        lifecycle = ApplicationLifecycle()
        registry = HealthRegistry(
            lifecycle,
            recent_error_capacity=10,
            rate_limits_enabled=True,
            search_enabled=True,
            search_explicit_command_enabled=True,
            search_image_clue_extraction_enabled=True,
        )
        policy = settings()
        orchestrator = SearchOrchestrator(
            SearchSettings(True, policy, False),
            SearchPolicyEngine(policy),
            SearchPlanBuilder(policy),
            provider=FakeSearchProvider(example_phone_fixture()),
            is_fake_provider=True,
            health_registry=registry,
        )
        await registry.mark_search_initialized(
            provider_configured=True, fake_provider_active=True
        )
        await orchestrator.run(
            SearchPolicyInput("ExamplePhone X2 release date", is_explicit_search_command=True),
            context(), override=SearchOverride.FORCE_SEARCH,
        )
        status = (await registry.snapshot()).search_status
        self.assertIsNotNone(status.last_search_request_at_utc)
        self.assertIsNotNone(status.last_search_success_at_utc)
        self.assertEqual(status.last_search_mode, "required")
        self.assertEqual(status.active_search_requests, 0)
        self.assertFalse(hasattr(status, "query"))

    async def test_partial_multi_query_failure_keeps_successful_results_and_bundle(self) -> None:
        provider = _SequencedSearchProvider((
            _success_items(8),
            SearchInvalidResponseError(
                "invalid JSON", error_category="invalid_json"
            ),
            _success_items(2),
            _success_items(1),
        ))
        page_research = _RecordingPageResearch()
        orchestrator, decision, plan = self._prepared_orchestrator(
            provider, page_research_service=page_research
        )

        with self.assertLogs(
            "services.search.search_orchestrator", level="INFO"
        ) as logs:
            result = await orchestrator.run_prepared(
                decision=decision,
                plan=plan,
                context=context(),
                user_query="private user query",
                scratch_seed=ResearchScratchState(decision=decision),
            )

        self.assertTrue(result.search_performed)
        self.assertEqual(len(provider.calls), 4)
        self.assertEqual(
            [(item.query_index, item.query_count_total) for item in provider.contexts],
            [(1, 4), (2, 4), (3, 4), (4, 4)],
        )
        self.assertEqual(sum(len(response.items) for response in result.scratch.responses), 11)
        self.assertIsNotNone(result.evidence_bundle)
        assert result.evidence_bundle is not None
        self.assertGreater(len(result.evidence_bundle.items), 0)
        self.assertEqual(page_research.calls, 1)
        metadata = "\n".join(logs.output)
        self.assertIn("successful_query_count=3", metadata)
        self.assertIn("failed_query_count=1", metadata)
        self.assertIn("empty_query_result_count=0", metadata)
        self.assertIn("total_raw_result_count=11", metadata)
        self.assertIn("partial_search_success=True", metadata)
        self.assertIn("failure_reason_counts=invalid_json:1", metadata)
        self.assertNotIn("private user query", metadata)

    async def test_four_successful_queries_are_all_preserved(self) -> None:
        provider = _SequencedSearchProvider((
            _success_items(1),
            _success_items(1),
            _success_items(1),
            _success_items(1),
        ))
        orchestrator, decision, plan = self._prepared_orchestrator(provider)

        result = await orchestrator.run_prepared(
            decision=decision,
            plan=plan,
            context=context(),
            user_query="safe",
            scratch_seed=ResearchScratchState(decision=decision),
        )

        self.assertEqual(len(provider.calls), 4)
        self.assertEqual(len(result.scratch.responses), 4)
        self.assertEqual(sum(len(response.items) for response in result.scratch.responses), 4)

    async def test_one_eight_result_success_and_three_failures_is_partial_success(self) -> None:
        provider = _SequencedSearchProvider((
            _success_items(8),
            SearchInvalidResponseError("invalid", error_category="invalid_json"),
            SearchInvalidResponseError(
                "payload", error_category="provider_error_payload"
            ),
            SearchInvalidResponseError("shape", error_category="schema_mismatch"),
        ))
        orchestrator, decision, plan = self._prepared_orchestrator(provider)

        with self.assertLogs(
            "services.search.search_orchestrator", level="INFO"
        ) as logs:
            result = await orchestrator.run_prepared(
                decision=decision,
                plan=plan,
                context=context(),
                user_query="safe",
                scratch_seed=ResearchScratchState(decision=decision),
            )

        self.assertEqual(len(result.scratch.responses), 1)
        self.assertEqual(sum(len(response.items) for response in result.scratch.responses), 8)
        self.assertIsNotNone(result.evidence_bundle)
        metadata = "\n".join(logs.output)
        self.assertIn("successful_query_count=1", metadata)
        self.assertIn("failed_query_count=3", metadata)
        self.assertIn("total_raw_result_count=8", metadata)
        self.assertIn("partial_search_success=True", metadata)

    async def test_schema_failures_are_isolated_and_all_failures_raise_only_after_every_query(self) -> None:
        partial_provider = _SequencedSearchProvider((
            _success_items(1),
            SearchInvalidResponseError(
                "schema mismatch", error_category="schema_mismatch"
            ),
            _success_items(1),
            _success_items(1),
        ))
        orchestrator, decision, plan = self._prepared_orchestrator(partial_provider)
        partial = await orchestrator.run_prepared(
            decision=decision,
            plan=plan,
            context=context(),
            user_query="safe",
            scratch_seed=ResearchScratchState(decision=decision),
        )
        self.assertEqual(len(partial.scratch.responses), 3)
        self.assertTrue(partial.search_performed)

        all_failed = _SequencedSearchProvider((
            SearchInvalidResponseError("invalid", error_category="invalid_json"),
            SearchInvalidResponseError(
                "schema", error_category="schema_mismatch"
            ),
            SearchInvalidResponseError(
                "payload", error_category="provider_error_payload"
            ),
            SearchInvalidResponseError("shape", error_category="schema_mismatch"),
        ))
        failing_orchestrator, failing_decision, failing_plan = self._prepared_orchestrator(
            all_failed
        )
        with self.assertRaises(SearchExecutionFailedError) as caught:
            await failing_orchestrator.run_prepared(
                decision=failing_decision,
                plan=failing_plan,
                context=context(),
                user_query="safe",
                scratch_seed=ResearchScratchState(decision=failing_decision),
            )

        self.assertEqual(len(all_failed.calls), 4)
        self.assertIsInstance(caught.exception.__cause__, SearchInvalidResponseError)

    def _prepared_orchestrator(
        self,
        provider: object,
        *,
        page_research_service: object | None = None,
    ) -> tuple[SearchOrchestrator, SearchDecision, SearchPlan]:
        policy = settings()
        execution = SearchExecutionSettings(2, 1, 4, True, 1, 12_000, 1200, 6)
        configuration = SearchSettings(
            True, policy, False, execution=execution
        )
        decision = SearchDecision(
            SearchMode.REQUIRED, ("prepared_test",), (), "high", False, False
        )
        plan = SearchPlan(
            decision,
            tuple(
                SearchQuery(
                    f"q{index}",
                    f"private query {index}",
                    "fake_test",
                    index,
                )
                for index in range(1, 5)
            ),
            False,
            (),
            False,
        )
        return (
            SearchOrchestrator(
                configuration,
                SearchPolicyEngine(policy),
                SearchPlanBuilder(policy),
                provider=provider,  # type: ignore[arg-type]
                is_fake_provider=True,
                result_normalizer=SearchResultNormalizer(
                    execution, configuration.source_preferences
                ),
                bundle_builder=EvidenceBundleBuilder(execution),
                page_research_service=page_research_service,  # type: ignore[arg-type]
            ),
            decision,
            plan,
        )


class _SequencedSearchProvider:
    provider_name = "fake"

    def __init__(
        self,
        outcomes: tuple[
            tuple[SearchResultItem, ...] | SearchInvalidResponseError, ...
        ],
    ) -> None:
        self._outcomes = outcomes
        self.calls: list[SearchQuery] = []
        self.contexts: list[SearchExecutionContext] = []

    async def search(
        self, query: SearchQuery, search_context: SearchExecutionContext
    ) -> SearchResponse:
        outcome = self._outcomes[len(self.calls)]
        self.calls.append(query)
        self.contexts.append(search_context)
        if isinstance(outcome, Exception):
            raise outcome
        return SearchResponse(query, outcome, "fake", 1, True)


class _RecordingPageResearch:
    def __init__(self) -> None:
        self.calls = 0

    async def research(self, *_args: object, **_kwargs: object) -> object:
        self.calls += 1
        return SimpleNamespace(
            bundle=None,
            selected_result_ids=(),
            fetched_pages=(),
            extracted_documents=(),
            quality_assessments=(),
            injection_assessments=(),
            passages=(),
            relevance_accepted_count=0,
        )


def _success_items(count: int) -> tuple[SearchResultItem, ...]:
    now = datetime.now(timezone.utc)
    return tuple(
        SearchResultItem(
            result_id=f"result-{index}",
            title=f"Safe title {index}",
            url=f"https://source-{index}.example/result-{index}",
            snippet=f"Safe result snippet {index}",
            source_domain=f"source-{index}.example",
            published_at=None,
            retrieved_at_utc=now,
            rank=index,
            source_type="news",
            provider_name="fake",
        )
        for index in range(1, count + 1)
    )


if __name__ == "__main__":
    unittest.main()
