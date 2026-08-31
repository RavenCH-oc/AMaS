"""Offline two-provider lyric lookup regression coverage."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from services.chat_service import ChatRequest, ChatService
from services.config_loader import (
    ContextSettings,
    LyricsSecondaryProviderSettings,
    SearchExecutionSettings,
    SearchPolicySettings,
    SearchSettings,
    SearchSourcePreferences,
)
from services.context_key_factory import ContextKeyFactory
from services.context_manager import ContextManager
from services.context_scope import ContextScope
from services.conversation_formatter import ConversationFormatter
from services.discord_identity import DiscordUserIdentity
from services.llm.base import ConversationMessage
from services.prompt_budget import PromptBudgetManager
from services.search.evidence_bundle_builder import EvidenceBundleBuilder
from services.search.models import (
    SearchExecutionContext,
    SearchPolicyInput,
    SearchQuery,
    SearchResponse,
    SearchResultItem,
)
from services.search.search_orchestrator import SearchOrchestrator
from services.search.search_usage import SearchQuotaExceededError
from services.search.search_plan_builder import SearchPlanBuilder
from services.search.search_policy_engine import SearchPolicyEngine
from services.search.search_provider import FakeSearchProvider
from services.search.search_result_normalizer import SearchResultNormalizer


_PHRASE = "are the words spoken on their last breaths"
_QUESTION = (
    'AMI，幫我找"' + _PHRASE + '"這個歌詞出自哪一首歌'
)
_EXPECTED = (
    "這句出自《Guided by Echoes》，"
    "是《明日方舟：終末地》的歌曲。"
)


def _policy() -> SearchPolicySettings:
    return SearchPolicySettings(
        True, True, True, True, True, True, True, True, True, True, True,
        4, 240, 2_000,
    )


def _execution() -> SearchExecutionSettings:
    return SearchExecutionSettings(2, 5, 4, True, 1, 4_000, 400, 6)


def _settings() -> SearchSettings:
    policy = _policy()
    return SearchSettings(
        True,
        policy,
        False,
        execution=_execution(),
        source_preferences=SearchSourcePreferences(),
        lyrics_secondary_provider=LyricsSecondaryProviderSettings(
            enabled=True,
            provider="serpapi_google",
            max_queries=3,
            daily_user_limit=20,
            daily_global_limit=200,
            country="US",
            language="en",
            safe="active",
            timeout_seconds=5.0,
            max_retries=1,
        ),
    )


def _context() -> SearchExecutionContext:
    return SearchExecutionContext(
        "lyric-request", 10, 20, 30, datetime.now(timezone.utc)
    )


def _secondary_item(*, exact: bool) -> SearchResultItem:
    snippet = (
        "\u300a\u660e\u65e5\u65b9\u821f\uff1a\u7d42\u672b\u5730\u300b " + _PHRASE
        if exact
        else "last breaths are final words"
    )
    return SearchResultItem(
        "secondary-song",
        "Guided by Echoes | Arknights: Endfield OST",
        "https://music.example.test/guided-by-echoes",
        snippet,
        "music.example.test",
        None,
        datetime.now(timezone.utc),
        1,
        "unknown",
        "serpapi_google",
    )


class _SecondaryProvider:
    provider_name = "serpapi_google"
    available = True

    def __init__(self, fixtures: dict[str, tuple[SearchResultItem, ...]]) -> None:
        self._fixtures = fixtures
        self.calls: list[SearchQuery] = []

    async def search(
        self, query: SearchQuery, context: SearchExecutionContext
    ) -> SearchResponse:
        del context
        self.calls.append(query)
        return SearchResponse(
            query=query,
            items=self._fixtures.get(query.text, ()),
            provider_name=self.provider_name,
            request_duration_ms=1,
            success=True,
        )


class _Prompt:
    def build_system_prompt(self, summary: object = None, *, includes_images: bool = False) -> str:
        del summary, includes_images
        return "rules"


class _TextModel:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def generate(self, **kwargs: object) -> str:
        self.calls.append(kwargs)
        return "must not be called"


class _Estimator:
    def estimate_text(self, text: str) -> int:
        return len(text)

    def estimate_messages(self, messages: tuple[ConversationMessage, ...]) -> int:
        return sum(len(message.content) for message in messages)


class _SearchUsageSpy:
    def __init__(self, *, deny: bool = False) -> None:
        self.deny = deny
        self.reservation = object()
        self.recorded: list[tuple[str, str, int]] = []
        self.committed: list[object] = []
        self.released: list[object] = []

    async def reserve_event(self, context: SearchExecutionContext, *, ttl_seconds: float) -> object:
        del context, ttl_seconds
        if self.deny:
            raise SearchQuotaExceededError("user_daily_search_quota")
        return self.reservation

    async def record_success(
        self, response: SearchResponse, context: SearchExecutionContext, *,
        query_index: int, provider_name: str = "brave", operation_type: str = "web_search",
        **kwargs: object,
    ) -> bool:
        del response, context, kwargs
        self.recorded.append((provider_name, operation_type, query_index))
        return True

    async def record_failure(
        self, query: SearchQuery, context: SearchExecutionContext, *,
        query_index: int, provider_name: str = "brave", operation_type: str = "web_search",
        **kwargs: object,
    ) -> bool:
        del query, context, kwargs
        self.recorded.append((provider_name, operation_type, query_index))
        return True

    async def record_external_result(self, **kwargs: object) -> bool:
        self.recorded.append((
            str(kwargs["provider_name"]), str(kwargs["operation_type"]),
            int(kwargs["query_index"]),
        ))
        return True

    async def commit(self, reservation: object | None) -> None:
        if reservation is not None:
            self.committed.append(reservation)

    async def release(self, reservation: object | None) -> None:
        if reservation is not None:
            self.released.append(reservation)


def _orchestrator(
    primary: FakeSearchProvider, secondary: _SecondaryProvider,
    usage_accounting: _SearchUsageSpy | None = None,
) -> SearchOrchestrator:
    settings = _settings()
    return SearchOrchestrator(
        settings,
        SearchPolicyEngine(settings.policy),
        SearchPlanBuilder(settings.policy),
        provider=primary,
        is_fake_provider=True,
        result_normalizer=SearchResultNormalizer(
            settings.execution, settings.source_preferences, max_total_results=20
        ),
        bundle_builder=EvidenceBundleBuilder(settings.execution),
        lyrics_secondary_provider=secondary,
        usage_accounting=usage_accounting,  # type: ignore[arg-type]
    )


class LyricsSecondaryFallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_brave_and_secondary_share_one_parent_search_hold_and_record_each_call(self) -> None:
        accounting = _SearchUsageSpy()
        secondary = _SecondaryProvider({f'"{_PHRASE}"': (_secondary_item(exact=True),)})
        result = await _orchestrator(
            FakeSearchProvider(), secondary, accounting,
        ).run(SearchPolicyInput(_QUESTION), _context())

        self.assertIs(accounting.reservation, result.search_quota_reservation)
        self.assertTrue(any(
            provider == "brave" and operation == "web_search"
            for provider, operation, _ in accounting.recorded
        ))
        self.assertTrue(any(
            provider == "serpapi_google_text" and operation == "lyrics_secondary_search"
            for provider, operation, _ in accounting.recorded
        ))
        self.assertEqual([], accounting.committed)
        self.assertEqual([], accounting.released)

    async def test_quota_denial_prevents_primary_and_secondary_provider_calls(self) -> None:
        primary = FakeSearchProvider()
        secondary = _SecondaryProvider({f'"{_PHRASE}"': (_secondary_item(exact=True),)})
        with self.assertRaises(SearchQuotaExceededError):
            await _orchestrator(primary, secondary, _SearchUsageSpy(deny=True)).run(
                SearchPolicyInput(_QUESTION), _context(),
            )
        self.assertEqual([], primary.calls)
        self.assertEqual([], secondary.calls)

    async def test_attempted_empty_lyric_search_commits_the_parent_hold(self) -> None:
        accounting = _SearchUsageSpy()
        result = await _orchestrator(
            FakeSearchProvider(), _SecondaryProvider({}), accounting,
        ).run(SearchPolicyInput(_QUESTION), _context())
        self.assertTrue(result.external_search_call_attempted)
        self.assertEqual([accounting.reservation], accounting.committed)
        self.assertEqual([], accounting.released)

    async def test_empty_primary_uses_secondary_exact_evidence_and_natural_answer(self) -> None:
        secondary = _SecondaryProvider({
            f'"{_PHRASE}"': (_secondary_item(exact=True),),
        })
        search = _orchestrator(FakeSearchProvider(), secondary)

        with self.assertLogs("services.search.search_orchestrator", level="INFO") as logs:
            result = await search.run(SearchPolicyInput(_QUESTION), _context())

        self.assertTrue(result.lyrics_secondary_provider_invoked)
        self.assertEqual(result.lyrics_primary_query_count, 3)
        self.assertEqual(result.lyrics_primary_empty_result_count, 3)
        self.assertEqual(result.lyrics_secondary_query_count, 1)
        self.assertEqual(result.lyrics_secondary_raw_result_count, 1)
        self.assertEqual(result.lyrics_fallback_reason, "primary_all_empty")
        self.assertEqual(result.lyrics_secondary_provider_status, "completed")
        self.assertEqual("serpapi_google", result.provider_name)
        self.assertTrue(any(
            "effective_result_provider=serpapi_google" in message
            for message in logs.output
        ))
        self.assertIsNotNone(result.evidence_bundle)

        text_model = _TextModel()
        service = ChatService(
            text_model,
            _Prompt(),
            ContextManager(max_messages=12),
            PromptBudgetManager(
                ContextSettings(12, 4_000, 200, 2_000, 3_000, 500, 6, ContextScope.CHANNEL),
                _Estimator(),
            ),
            None,
            ContextKeyFactory(ContextScope.CHANNEL),
            ConversationFormatter(),
            search_orchestrator=_orchestrator(
                FakeSearchProvider(),
                _SecondaryProvider({f'"{_PHRASE}"': (_secondary_item(exact=True),)}),
            ),
        )
        identity = DiscordUserIdentity(30, "ExampleUser", "<@30>")
        key = service.context_key_factory.create(guild_id=10, channel_id=20, identity=identity)
        chat_result = await service.chat(ChatRequest(key, identity, _QUESTION))

        self.assertIn("Guided by Echoes", chat_result.response_text)
        self.assertIn("Arknights: Endfield", chat_result.response_text)
        self.assertEqual(text_model.calls, [])
        assert chat_result.text_search_trace_payload is not None
        trace = chat_result.text_search_trace_payload
        self.assertEqual("exact_phrase", trace.lyric_match_type)
        self.assertEqual(3, trace.rejected_evidence_diagnostics["primary_query_count"])
        self.assertEqual(1, trace.rejected_evidence_diagnostics["secondary_query_count"])
        self.assertTrue(trace.rejected_evidence_diagnostics["metadata_relation_verified"])
        self.assertEqual(
            "soundtrack_track",
            trace.rejected_evidence_diagnostics["metadata_relation_type"],
        )
        self.assertEqual(4, len(trace.rejected_evidence_diagnostics["query_serialization_diagnostics"]))

    async def test_keyword_only_primary_evidence_still_uses_secondary_provider(self) -> None:
        keyword = SearchResultItem(
            "keyword", "My Last Breath Lyrics", "https://lyrics.example.test/last",
            "last words and final breath", "lyrics.example.test", None,
            datetime.now(timezone.utc), 1, "unknown", "fake_search",
        )
        primary = FakeSearchProvider({
            f'"{_PHRASE}"': (keyword,),
            f'"{_PHRASE}" lyrics': (keyword,),
            '"words spoken on their last breaths" lyrics': (keyword,),
        })
        secondary = _SecondaryProvider({f'"{_PHRASE}"': (_secondary_item(exact=True),)})

        result = await _orchestrator(primary, secondary).run(
            SearchPolicyInput(_QUESTION), _context()
        )

        self.assertEqual(result.lyrics_fallback_reason, "primary_evidence_rejected")
        self.assertEqual(len(secondary.calls), 1)
        self.assertIsNotNone(result.evidence_bundle)

    async def test_primary_exact_evidence_does_not_call_secondary_provider(self) -> None:
        exact = SearchResultItem(
            "primary-exact", "Guided by Echoes | Arknights: Endfield OST",
            "https://primary.example.test/song", _PHRASE,
            "primary.example.test", None, datetime.now(timezone.utc), 1,
            "unknown", "fake_search",
        )
        primary = FakeSearchProvider({f'"{_PHRASE}"': (exact,)})
        secondary = _SecondaryProvider({f'"{_PHRASE}"': (_secondary_item(exact=True),)})

        result = await _orchestrator(primary, secondary).run(
            SearchPolicyInput(_QUESTION), _context()
        )

        self.assertFalse(result.lyrics_secondary_provider_invoked)
        self.assertEqual(secondary.calls, [])
        self.assertEqual(result.lyrics_primary_query_count, 1)

    async def test_secondary_keyword_only_evidence_remains_a_safe_no_match(self) -> None:
        secondary = _SecondaryProvider({
            f'"{_PHRASE}"': (_secondary_item(exact=False),),
            f'"{_PHRASE}" lyrics': (_secondary_item(exact=False),),
        })
        result = await _orchestrator(FakeSearchProvider(), secondary).run(
            SearchPolicyInput(_QUESTION), _context()
        )
        from services.search.lyric_identification import detect_lyric_identification
        from services.search.lyric_evidence import resolve_lyric_evidence

        identification = detect_lyric_identification(_QUESTION)
        assert identification is not None
        resolution = resolve_lyric_evidence(identification, result.evidence_bundle)
        self.assertFalse(resolution.resolved)
        self.assertGreater(result.lyrics_secondary_query_count, 0)


if __name__ == "__main__":
    unittest.main()
