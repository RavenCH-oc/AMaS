"""Offline Phase 17B evidence-to-answer flow tests with fixture-only providers."""

import unittest
from datetime import datetime, timezone

from services.chat_service import (
    ChatRequest, ChatService, SearchInsufficientEvidenceChatError,
)
from services.config_loader import (
    BraveSearchProviderSettings, ContextSettings, SearchExecutionSettings,
    LyricsYouTubeDescriptionFallbackSettings, SearchPolicySettings,
    SearchSettings, SearchSourcePreferences,
)
from services.context_key_factory import ContextKeyFactory
from services.context_manager import ContextManager
from services.context_scope import ContextScope
from services.conversation_formatter import ConversationFormatter
from services.discord_identity import DiscordUserIdentity
from services.llm.base import ConversationMessage
from services.prompt_budget import PromptBudgetManager
from services.search.evidence_bundle_builder import EvidenceBundleBuilder
from services.search.search_orchestrator import SearchOrchestrator
from services.search.search_plan_builder import SearchPlanBuilder
from services.search.search_policy_engine import SearchPolicyEngine
from services.search.search_provider import FakeSearchProvider
from services.search.search_result_normalizer import SearchResultNormalizer
from services.search.lyrics_youtube_fallback import LyricsYouTubeDescriptionFallback
from services.search.youtube_lyrics_provider import (
    YouTubeVideoCandidate,
    YouTubeVideoMetadata,
)


class _Prompt:
    def build_system_prompt(self, summary: object = None, *, includes_images: bool = False) -> str:
        return "base rules"


class _Provider:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[dict[str, object]] = []

    async def generate(self, **kwargs: object) -> str:
        self.calls.append(kwargs)
        return self.text


class _YouTubeProvider:
    available = True

    def __init__(
        self,
        first_pass_video: YouTubeVideoMetadata,
        contextual_video: YouTubeVideoMetadata,
        initial_query: str,
        expected_query: str,
    ) -> None:
        self.first_pass_video = first_pass_video
        self.contextual_video = contextual_video
        self.initial_query = initial_query
        self.expected_query = expected_query
        self.search_calls: list[str] = []

    async def search_videos(self, query: str, **kwargs: object) -> tuple[YouTubeVideoCandidate, ...]:
        del kwargs
        self.search_calls.append(query)
        if query == self.initial_query:
            video = self.first_pass_video
        elif query == self.expected_query:
            video = self.contextual_video
        else:
            return ()
        return (
            YouTubeVideoCandidate(
                video.video_id,
                video.channel_id,
                video.channel_title,
                video.title,
            ),
        )

    async def get_video_metadata(
        self,
        video_ids: tuple[str, ...] | list[str],
    ) -> tuple[YouTubeVideoMetadata, ...]:
        requested = set(video_ids)
        return tuple(
            video
            for video in (self.first_pass_video, self.contextual_video)
            if video.video_id in requested
        )


class _Estimator:
    def estimate_text(self, text: str) -> int:
        return len(text)

    def estimate_messages(self, messages: object) -> int:
        return sum(len(message.content) + 1 for message in messages)  # type: ignore[union-attr]


def policy() -> SearchPolicySettings:
    return SearchPolicySettings(True, True, True, True, True, True, True, True, True, True, True, 4, 240, 2000)


def provider_settings() -> BraveSearchProviderSettings:
    return BraveSearchProviderSettings("brave", True, "https://api.search.brave.com", 5, 1, 8, 20, "TW", "zh-hant", "zh-TW", "moderate", True)


def execution() -> SearchExecutionSettings:
    return SearchExecutionSettings(2, 5, 4, True, 1, 4000, 400, 6)


def result_item() -> object:
    from services.search.models import SearchResultItem
    return SearchResultItem(
        "widget", "Widget update", "https://example.com/widget", "Widget latest update",
        "example.com", datetime(2026, 7, 1, tzinfo=timezone.utc),
        datetime.now(timezone.utc), 1, "unknown", "brave",
    )


class SearchChatIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def _service(self, fixture: tuple[object, ...], answer: str) -> tuple[ChatService, ContextManager, _Provider]:
        settings = SearchSettings(
            enabled=True,
            policy=policy(),
            fake_provider_enabled_in_production=False,
            provider=provider_settings(),
            execution=execution(),
            source_preferences=SearchSourcePreferences(official_domains=("example.com",)),
        )
        search = SearchOrchestrator(
            settings, SearchPolicyEngine(settings.policy), SearchPlanBuilder(settings.policy),
            provider=FakeSearchProvider({"最新 Widget": fixture}), is_fake_provider=True,
            result_normalizer=SearchResultNormalizer(settings.execution, settings.source_preferences, max_total_results=20),
            bundle_builder=EvidenceBundleBuilder(settings.execution),
        )
        context_settings = ContextSettings(20, 4000, 200, 2000, 3000, 500, 6, ContextScope.CHANNEL)
        manager = ContextManager(max_messages=20)
        provider = _Provider(answer)
        service = ChatService(
            provider, _Prompt(), manager, PromptBudgetManager(context_settings, _Estimator()),
            None, ContextKeyFactory(ContextScope.CHANNEL), ConversationFormatter(),
            search_orchestrator=search,
        )
        return service, manager, provider

    async def test_required_search_precedes_one_final_answer_and_only_final_exchange_persists(self) -> None:
        service, manager, provider = self._service((result_item(),), "Widget updated. [1]")
        identity = DiscordUserIdentity(1, "ExampleUser", "<@1>")
        key = service.context_key_factory.create(guild_id=10, channel_id=20, identity=identity)
        result = await service.chat(ChatRequest(key, identity, "最新 Widget"))
        self.assertEqual(len(provider.calls), 1)
        messages = provider.calls[0]["conversation_messages"]
        self.assertTrue(any("搜尋證據資料" in item.content for item in messages))
        self.assertNotIn("來源：", result.response_text)
        self.assertNotIn(
            "\u76ee\u524d\u50c5\u80fd\u6839\u64da\u641c\u5c0b\u6458\u8981\u63d0\u4f9b\u6709\u9650\u8cc7\u8a0a\u3002",
            result.response_text,
        )
        self.assertNotIn(
            "\u76ee\u524d\u53ea\u53d6\u5f97\u90e8\u5206\u7db2\u9801\u6bb5\u843d\uff0c\u8acb\u4ee5\u4f86\u6e90\u5167\u5bb9\u70ba\u6e96\u3002",
            result.response_text,
        )
        stored = await manager.get_messages(key)
        self.assertEqual(len(stored), 2)
        self.assertNotIn("搜尋證據資料", stored[1].content)

    async def test_required_empty_search_never_calls_final_provider_or_persists(self) -> None:
        service, manager, provider = self._service((), "should not run")
        identity = DiscordUserIdentity(1, "ExampleUser", "<@1>")
        key = service.context_key_factory.create(guild_id=10, channel_id=20, identity=identity)
        with self.assertRaises(SearchInsufficientEvidenceChatError):
            await service.chat(ChatRequest(key, identity, "最新 Widget"))
        self.assertEqual(provider.calls, [])
        self.assertEqual(await manager.get_messages(key), ())

    async def test_lyric_identification_uses_verified_template_not_language_model(self) -> None:
        from services.search.models import SearchResultItem
        lyric = "you will get to say hello to my jaws"
        item = SearchResultItem(
            "song", "Example Song Lyrics | Genius", "https://example.com/song",
            lyric, "example.com", None, datetime.now(timezone.utc), 1,
            "news", "fake_search",
        )
        settings = SearchSettings(
            enabled=True,
            policy=policy(),
            fake_provider_enabled_in_production=False,
            provider=provider_settings(),
            execution=execution(),
            source_preferences=SearchSourcePreferences(),
        )
        search = SearchOrchestrator(
            settings, SearchPolicyEngine(settings.policy), SearchPlanBuilder(settings.policy),
            provider=FakeSearchProvider({f'"{lyric}"': (item,), f'"{lyric}" lyrics': (item,)}),
            is_fake_provider=True,
            result_normalizer=SearchResultNormalizer(settings.execution, settings.source_preferences, max_total_results=20),
            bundle_builder=EvidenceBundleBuilder(settings.execution),
        )
        context_settings = ContextSettings(20, 4000, 200, 2000, 3000, 500, 6, ContextScope.CHANNEL)
        manager = ContextManager(max_messages=20)
        provider = _Provider("the language model must not be called")
        service = ChatService(
            provider, _Prompt(), manager, PromptBudgetManager(context_settings, _Estimator()),
            None, ContextKeyFactory(ContextScope.CHANNEL), ConversationFormatter(),
            search_orchestrator=search,
        )
        identity = DiscordUserIdentity(1, "ExampleUser", "<@1>")
        key = service.context_key_factory.create(guild_id=10, channel_id=20, identity=identity)
        result = await service.chat(ChatRequest(key, identity, f'"{lyric}" 是哪首歌的歌詞'))
        self.assertEqual("這句歌詞出自《Example Song》。", result.response_text)
        self.assertEqual([], provider.calls)
        self.assertIsNotNone(result.text_search_trace_payload)

    async def test_lyric_search_failure_is_closed_without_a_guessed_song(self) -> None:
        settings = SearchSettings(
            enabled=True,
            policy=policy(),
            fake_provider_enabled_in_production=False,
            provider=provider_settings(),
            execution=execution(),
        )
        search = SearchOrchestrator(
            settings, SearchPolicyEngine(settings.policy), SearchPlanBuilder(settings.policy),
            provider=FakeSearchProvider(), is_fake_provider=True,
            result_normalizer=SearchResultNormalizer(settings.execution, settings.source_preferences, max_total_results=20),
            bundle_builder=EvidenceBundleBuilder(settings.execution),
        )
        context_settings = ContextSettings(20, 4000, 200, 2000, 3000, 500, 6, ContextScope.CHANNEL)
        manager = ContextManager(max_messages=20)
        provider = _Provider("guessed song")
        service = ChatService(
            provider, _Prompt(), manager, PromptBudgetManager(context_settings, _Estimator()),
            None, ContextKeyFactory(ContextScope.CHANNEL), ConversationFormatter(),
            search_orchestrator=search,
        )
        identity = DiscordUserIdentity(1, "ExampleUser", "<@1>")
        key = service.context_key_factory.create(guild_id=10, channel_id=20, identity=identity)
        result = await service.chat(ChatRequest(key, identity, '"you will get to say hello to my jaws" 是哪首歌'))
        self.assertEqual("這句歌詞目前查不到可靠的出處。", result.response_text)
        self.assertEqual([], provider.calls)
        self.assertIsNotNone(result.text_search_trace_payload)
        assert result.text_search_trace_payload is not None
        self.assertEqual("no_match", result.text_search_trace_payload.lyric_match_type)

    async def test_lyric_exact_evidence_answers_with_explicit_work_metadata(self) -> None:
        from services.search.models import SearchResultItem

        lyric = "are the words spoken on their last breaths"
        item = SearchResultItem(
            "song", "Guided by Echoes | Arknights: Endfield OST",
            "https://example.com/song", f"《明日方舟：終末地》 {lyric}",
            "example.com", None, datetime.now(timezone.utc), 1, "news", "fake_search",
        )
        settings = SearchSettings(
            enabled=True,
            policy=policy(),
            fake_provider_enabled_in_production=False,
            provider=provider_settings(),
            execution=execution(),
            source_preferences=SearchSourcePreferences(),
        )
        search = SearchOrchestrator(
            settings, SearchPolicyEngine(settings.policy), SearchPlanBuilder(settings.policy),
            provider=FakeSearchProvider({f'"{lyric}"': (item,)}),
            is_fake_provider=True,
            result_normalizer=SearchResultNormalizer(settings.execution, settings.source_preferences, max_total_results=20),
            bundle_builder=EvidenceBundleBuilder(settings.execution),
        )
        context_settings = ContextSettings(20, 4000, 200, 2000, 3000, 500, 6, ContextScope.CHANNEL)
        manager = ContextManager(max_messages=20)
        provider = _Provider("must not be called")
        service = ChatService(
            provider, _Prompt(), manager, PromptBudgetManager(context_settings, _Estimator()),
            None, ContextKeyFactory(ContextScope.CHANNEL), ConversationFormatter(),
            search_orchestrator=search,
        )
        identity = DiscordUserIdentity(1, "ExampleUser", "<@1>")
        key = service.context_key_factory.create(guild_id=10, channel_id=20, identity=identity)
        result = await service.chat(
            ChatRequest(key, identity, f'幫我找"{lyric}"這個歌詞出自哪一首歌')
        )
        self.assertIn("Guided by Echoes", result.response_text)
        self.assertIn("Arknights: Endfield", result.response_text)
        self.assertEqual([], provider.calls)
        self.assertIsNotNone(result.text_search_trace_payload)

    async def test_chat_service_passes_provisional_work_hint_to_youtube_fallback(self) -> None:
        from services.search.models import SearchResultItem

        lyric = "are the words spoken on their last breaths"
        work_name = "Example Quest"
        song_title = "Hidden Signal"
        evidence = (
            SearchResultItem(
                "work-1", f"Game: {work_name}", "https://one.example.test/lyrics",
                lyric, "one.example.test", None, datetime.now(timezone.utc), 1,
                "news", "fake_search",
            ),
            SearchResultItem(
                "work-2", f"Featured in: {work_name}", "https://two.example.test/lyrics",
                lyric, "two.example.test", None, datetime.now(timezone.utc), 2,
                "news", "fake_search",
            ),
        )
        settings = SearchSettings(
            enabled=True,
            policy=policy(),
            fake_provider_enabled_in_production=False,
            provider=provider_settings(),
            execution=execution(),
            source_preferences=SearchSourcePreferences(),
        )
        search = SearchOrchestrator(
            settings, SearchPolicyEngine(settings.policy), SearchPlanBuilder(settings.policy),
            provider=FakeSearchProvider({
                f'"{lyric}"': evidence,
                f'"{lyric}" lyrics': evidence,
            }),
            is_fake_provider=True,
            result_normalizer=SearchResultNormalizer(
                settings.execution, settings.source_preferences, max_total_results=20,
            ),
            bundle_builder=EvidenceBundleBuilder(settings.execution),
        )
        contextual_query = f'{work_name} "{lyric}"'
        first_pass_video = YouTubeVideoMetadata(
            "provisional-chat-first-pass", "Official Audio",
            f"Game: {work_name}\n{lyric}", "first-pass-channel", "First pass",
            "2026-01-01T00:00:00Z", (), "en", False,
        )
        video = YouTubeVideoMetadata(
            "provisional-chat-video", f"{work_name} - {song_title} (Official Audio)",
            f"Game: {work_name}\n{lyric}", "community-channel", "Community",
            "2026-01-01T00:00:00Z", (), "en", False,
        )
        youtube_provider = _YouTubeProvider(
            first_pass_video,
            video,
            f'"{lyric}"',
            contextual_query,
        )
        fallback = LyricsYouTubeDescriptionFallback(
            LyricsYouTubeDescriptionFallbackSettings(True, 5, 20, 50, 10.0, 1_440),
            youtube_provider,  # type: ignore[arg-type]
        )
        context_settings = ContextSettings(20, 4000, 200, 2000, 3000, 500, 6, ContextScope.CHANNEL)
        manager = ContextManager(max_messages=20)
        llm = _Provider("must not be called")
        service = ChatService(
            llm, _Prompt(), manager, PromptBudgetManager(context_settings, _Estimator()),
            None, ContextKeyFactory(ContextScope.CHANNEL), ConversationFormatter(),
            search_orchestrator=search,
            lyrics_youtube_fallback=fallback,
        )
        identity = DiscordUserIdentity(1, "ExampleUser", "<@1>")
        key = service.context_key_factory.create(guild_id=10, channel_id=20, identity=identity)

        result = await service.chat(
            ChatRequest(key, identity, f'幫我找"{lyric}"這個歌詞出自哪一首歌')
        )

        self.assertIn(contextual_query, youtube_provider.search_calls)
        self.assertIn(song_title, result.response_text)
        self.assertIn(work_name, result.response_text)
        self.assertEqual([], llm.calls)
        self.assertIsNotNone(result.text_search_trace_payload)
        assert result.text_search_trace_payload is not None
        diagnostics = result.text_search_trace_payload.rejected_evidence_diagnostics
        self.assertGreaterEqual(diagnostics["youtube_work_hint_candidate_count"], 1)
        self.assertGreaterEqual(diagnostics["youtube_work_hint_used_count"], 1)
        self.assertTrue(diagnostics["youtube_second_pass_triggered"])
        self.assertEqual("second_pass", diagnostics["youtube_selected_search_stage"])
