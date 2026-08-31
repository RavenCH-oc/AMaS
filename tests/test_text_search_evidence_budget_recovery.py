"""Offline contracts for bounded structured text-search evidence recovery."""

import unittest
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace

from services.chat_service import (
    ChatRequest,
    ChatService,
    _remove_lowest_value_text_evidence_item,
)
from services.config_loader import ContextSettings
from services.context_key_factory import ContextKeyFactory
from services.context_manager import ContextManager
from services.context_scope import ContextScope
from services.conversation_formatter import ConversationFormatter
from services.discord_identity import DiscordUserIdentity
from services.llm.mock import MockLLMProvider
from services.prompt_budget import PromptBudgetManager, PromptTooLargeError
from services.search.models import (
    EvidenceAssessment,
    EvidenceLevel,
    ResearchScratchState,
    SearchDecision,
    SearchEvidenceBundle,
    SearchEvidenceItem,
    SearchMode,
    SearchPlan,
    SearchQuery,
    SourceType,
)
from services.search.evidence_prompt_formatter import SEARCH_EVIDENCE_SYSTEM_RULES
from services.search.page_models import (
    EvidencePassage,
    PageEvidenceBundle,
    PageEvidenceLevel,
    PageEvidenceSource,
    QualityLevel,
    RiskLevel,
)
from services.search.page_evidence_prompt_formatter import PAGE_EVIDENCE_SYSTEM_RULES
from services.search.search_orchestrator import SearchOrchestrationResult


class _Prompt:
    def build_system_prompt(
        self, summary: object = None, *, includes_images: bool = False,
    ) -> str:
        del summary, includes_images
        return "System prompt"


class _LengthEstimator:
    def estimate_text(self, text: str) -> int:
        return len(text)

    def estimate_messages(self, messages: object) -> int:
        return sum(1 + len(message.content) for message in messages)  # type: ignore[union-attr]


class _RecordingProvider(MockLLMProvider):
    def __init__(self) -> None:
        self.calls: list[object] = []

    async def generate_request(self, request: object):  # type: ignore[override]
        self.calls.append(request)
        return replace(
            await super().generate_request(request),  # type: ignore[arg-type]
            text="Grounded fixture answer. [1]",
        )


class _StaticTextSearch:
    def __init__(
        self,
        bundle: SearchEvidenceBundle | None,
        page_bundle: PageEvidenceBundle | None = None,
    ) -> None:
        self.bundle = bundle
        self.page_bundle = page_bundle
        self._settings = SimpleNamespace(
            execution=SimpleNamespace(max_sources_in_final_answer=6)
        )
        self.decide_call_count = 0
        self.run_call_count = 0
        self.page_research_call_count = 0
        self.decision = SearchDecision(
            SearchMode.REQUIRED,
            ("date_scoped_external_fact", "holiday_or_observance"),
            ("calendar_date", "holiday_or_observance"),
            "high",
            False,
            False,
            generated_at_utc=datetime.now(UTC),
        )
        self.plan = SearchPlan(
            self.decision,
            (
                SearchQuery("q1", "fixture primary", "fake_test", 1),
                SearchQuery("q2", "fixture support", "fake_test", 2),
            ),
            False,
            (),
            False,
        )

    def decide(self, _value: object, **_kwargs: object) -> SearchDecision:
        self.decide_call_count += 1
        return self.decision

    async def run(self, _value: object, _context: object, **_kwargs: object) -> SearchOrchestrationResult:
        self.run_call_count += 1
        if self.page_bundle is not None:
            self.page_research_call_count += 1
        items = self.bundle.items if self.bundle is not None else ()
        return SearchOrchestrationResult(
            scratch=ResearchScratchState(
                decision=self.decision,
                plan=self.plan,
                selected_page_result_ids=(
                    ("page-fixture",) if self.page_bundle is not None else ()
                ),
            ),
            provider_name="fixture_search",
            search_performed=True,
            evidence_assessment=EvidenceAssessment(
                True,
                EvidenceLevel.MODERATE,
                (),
                len(items),
                len({item.source_domain for item in items}),
                False,
                True,
                True,
            ),
            evidence_bundle=self.bundle,
            page_evidence_bundle=self.page_bundle,
            external_search_call_attempted=True,
        )


def _bundle(*, snippet_size: int, item_count: int) -> SearchEvidenceBundle:
    items = tuple(
        SearchEvidenceItem(
            citation_id=index,
            title=f"SENSITIVE_TITLE_{index}",
            source_domain=("duplicate.example" if index in {3, 4} else f"source{index}.example"),
            url=f"https://sensitive{index}.example/entry",
            snippet=(f"SENSITIVE_SNIPPET_{index}_" + "x" * snippet_size),
            published_at=None,
            rank=index,
            source_type=SourceType.NEWS,
            originating_query_index=1 if index in {1, 4} else 2,
            result_id=f"fixture-{index}",
        )
        for index in range(1, item_count + 1)
    )
    return SearchEvidenceBundle(
        query_summary="sensitive fixture query summary",
        evidence_level=EvidenceLevel.MODERATE,
        items=items,
        generated_at_utc=datetime.now(UTC),
        searched_freshness=(),
        limitations=("snippet_only",),
    )


def _page_bundle(*, passage_size: int) -> PageEvidenceBundle:
    source = PageEvidenceSource(
        1,
        "page-fixture",
        "SENSITIVE_PAGE_TITLE",
        "page.fixture.example",
        "https://page.fixture.example/result",
        "page-fixture",
        QualityLevel.HIGH,
        None,
        "official",
    )
    passage_text = "SENSITIVE_PAGE_PASSAGE_" + "p" * passage_size
    passage = EvidencePassage(
        "1:p1",
        "page-fixture",
        1,
        1,
        (),
        passage_text,
        1.0,
        True,
        RiskLevel.NONE,
        len(passage_text),
    )
    return PageEvidenceBundle(
        PageEvidenceLevel.STRONG,
        (source,),
        (passage,),
        (),
    )


def _service(
    bundle: SearchEvidenceBundle | None,
    page_bundle: PageEvidenceBundle | None = None,
) -> tuple[ChatService, _RecordingProvider, _StaticTextSearch]:
    settings = ContextSettings(
        max_messages=20,
        max_prompt_tokens=10_000,
        reserved_output_tokens=1_000,
        max_user_input_tokens=4_000,
        summary_trigger_tokens=5_000,
        summary_target_tokens=1_000,
        summary_min_messages=6,
        scope=ContextScope.CHANNEL,
    )
    provider = _RecordingProvider()
    search = _StaticTextSearch(bundle, page_bundle)
    service = ChatService(
        provider,
        _Prompt(),  # type: ignore[arg-type]
        ContextManager(max_messages=20),
        PromptBudgetManager(settings, _LengthEstimator()),  # type: ignore[arg-type]
        None,
        ContextKeyFactory(ContextScope.CHANNEL),
        ConversationFormatter(),
        search_orchestrator=search,  # type: ignore[arg-type]
    )
    return service, provider, search


def _request(service: ChatService, text: str, request_id: str) -> ChatRequest:
    identity = DiscordUserIdentity(700, "ExampleUser", "<@700>")
    key = service.context_key_factory.create(
        guild_id=1, channel_id=2, identity=identity,
    )
    return ChatRequest(key, identity, text, request_id=request_id)


class StructuredTextEvidenceRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_page_evidence_that_fits_remains_selected_without_fallback(self) -> None:
        service, provider, search = _service(
            _bundle(snippet_size=20, item_count=2),
            _page_bundle(passage_size=20),
        )

        with self.assertNoLogs("services.chat_service", level="WARNING"):
            result = await service.chat(
                _request(service, "今天有甚麼節日嗎", "page-evidence-fits"),
            )

        self.assertEqual(result.response_text, "Grounded fixture answer.")
        self.assertEqual(search.run_call_count, 1)
        self.assertEqual(search.page_research_call_count, 1)
        self.assertEqual(len(provider.calls), 1)
        messages = provider.calls[0].conversation_messages  # type: ignore[union-attr]
        self.assertTrue(any("<page_evidence>" in message.content for message in messages))
        self.assertFalse(any("<search_evidence>" in message.content for message in messages))
        self.assertIn(
            PAGE_EVIDENCE_SYSTEM_RULES,
            provider.calls[0].system_prompt,  # type: ignore[union-attr]
        )
        self.assertNotIn(
            SEARCH_EVIDENCE_SYSTEM_RULES,
            provider.calls[0].system_prompt,  # type: ignore[union-attr]
        )

    async def test_page_evidence_overflow_falls_back_to_same_request_snippets(self) -> None:
        service, provider, search = _service(
            _bundle(snippet_size=20, item_count=2),
            _page_bundle(passage_size=12_000),
        )

        with self.assertLogs("services.chat_service", level="WARNING") as logs:
            result = await service.chat(
                _request(service, "今天有甚麼節日嗎", "page-to-snippet-fit"),
            )

        self.assertEqual(result.response_text, "Grounded fixture answer.")
        self.assertEqual(search.run_call_count, 1)
        self.assertEqual(search.page_research_call_count, 1)
        self.assertEqual(len(provider.calls), 1)
        messages = provider.calls[0].conversation_messages  # type: ignore[union-attr]
        evidence = next(
            message.content for message in messages if "<search_evidence>" in message.content
        )
        self.assertIn("SENSITIVE_TITLE_1", evidence)
        self.assertIn("SENSITIVE_TITLE_2", evidence)
        self.assertFalse(any("<page_evidence>" in message.content for message in messages))
        self.assertIn(
            SEARCH_EVIDENCE_SYSTEM_RULES,
            provider.calls[0].system_prompt,  # type: ignore[union-attr]
        )
        self.assertNotIn(
            PAGE_EVIDENCE_SYSTEM_RULES,
            provider.calls[0].system_prompt,  # type: ignore[union-attr]
        )
        diagnostic = "\n".join(logs.output)
        self.assertIn("route=page_evidence_to_text_evidence", diagnostic)
        self.assertIn("fallback_outcome=attempted", diagnostic)
        self.assertIn("fallback_outcome=search_evidence_fit", diagnostic)
        self.assertNotIn("SENSITIVE_PAGE_TITLE", diagnostic)
        self.assertNotIn("SENSITIVE_PAGE_PASSAGE", diagnostic)

    async def test_page_evidence_overflow_reuses_atomic_snippet_recovery(self) -> None:
        service, provider, search = _service(
            _bundle(snippet_size=3_000, item_count=4),
            _page_bundle(passage_size=12_000),
        )

        with self.assertLogs("services.chat_service", level="WARNING") as logs:
            result = await service.chat(
                _request(service, "今天有甚麼節日嗎", "page-to-snippet-recovery"),
            )

        self.assertEqual(result.response_text, "Grounded fixture answer.")
        self.assertEqual(search.run_call_count, 1)
        self.assertEqual(search.page_research_call_count, 1)
        self.assertEqual(len(provider.calls), 1)
        messages = provider.calls[0].conversation_messages  # type: ignore[union-attr]
        evidence = next(
            message.content for message in messages if "<search_evidence>" in message.content
        )
        self.assertIn("SENSITIVE_TITLE_1", evidence)
        self.assertIn("SENSITIVE_TITLE_2", evidence)
        self.assertNotIn("SENSITIVE_TITLE_3", evidence)
        self.assertNotIn("SENSITIVE_TITLE_4", evidence)
        diagnostic = "\n".join(logs.output)
        self.assertIn("fallback_outcome=search_evidence_recovered", diagnostic)
        self.assertIn("recovery_outcome=recovered", diagnostic)

    async def test_page_evidence_overflow_with_irreducible_snippets_fails_closed(self) -> None:
        service, provider, search = _service(
            _bundle(snippet_size=10_000, item_count=1),
            _page_bundle(passage_size=12_000),
        )

        with self.assertRaises(PromptTooLargeError):
            await service.chat(
                _request(service, "今天有甚麼節日嗎", "page-to-snippet-irreduciable"),
            )

        self.assertEqual(search.run_call_count, 1)
        self.assertEqual(search.page_research_call_count, 1)
        self.assertEqual(provider.calls, [])

    async def test_page_evidence_overflow_without_same_request_snippets_fails_closed(self) -> None:
        service, provider, search = _service(
            None,
            _page_bundle(passage_size=12_000),
        )

        with self.assertRaises(PromptTooLargeError):
            await service.chat(
                _request(service, "今天有甚麼節日嗎", "page-without-snippets"),
            )

        self.assertEqual(search.run_call_count, 1)
        self.assertEqual(search.page_research_call_count, 1)
        self.assertEqual(provider.calls, [])

    async def test_current_external_overflow_recovers_without_extra_search_or_provider_calls(self) -> None:
        service, provider, search = _service(_bundle(snippet_size=3_000, item_count=4))

        with self.assertLogs("services.chat_service", level="WARNING") as logs:
            result = await service.chat(
                _request(service, "目前的外部資料是什麼？", "recovery-current"),
            )

        self.assertEqual(result.response_text, "Grounded fixture answer.")
        self.assertEqual(search.run_call_count, 1)
        self.assertEqual(len(provider.calls), 1)
        request = provider.calls[0]
        messages = request.conversation_messages  # type: ignore[union-attr]
        evidence = next(
            message.content for message in messages if "<search_evidence>" in message.content
        )
        self.assertIn("SENSITIVE_TITLE_1", evidence)
        self.assertIn("SENSITIVE_TITLE_2", evidence)
        self.assertNotIn("SENSITIVE_TITLE_3", evidence)
        self.assertNotIn("SENSITIVE_TITLE_4", evidence)
        diagnostic = "\n".join(logs.output)
        self.assertIn("request_id=recovery-current", diagnostic)
        self.assertIn("recovery_outcome=initial_overflow", diagnostic)
        self.assertIn("recovery_outcome=recovered", diagnostic)
        self.assertNotIn("目前的外部資料是什麼？", diagnostic)
        self.assertNotIn("SENSITIVE_SNIPPET_1", diagnostic)
        self.assertNotIn("SENSITIVE_TITLE_1", diagnostic)
        self.assertNotIn("sensitive1.example", diagnostic)

    async def test_explicit_date_overflow_uses_the_same_local_recovery(self) -> None:
        service, provider, search = _service(_bundle(snippet_size=3_000, item_count=4))

        result = await service.chat(
            _request(service, "8月23日是什麼節日？", "recovery-explicit-date"),
        )

        self.assertEqual(result.response_text, "Grounded fixture answer.")
        self.assertEqual(search.run_call_count, 1)
        self.assertEqual(len(provider.calls), 1)

    async def test_irreducible_single_entry_overflow_fails_closed_without_provider_call(self) -> None:
        service, provider, search = _service(_bundle(snippet_size=10_000, item_count=1))

        with self.assertRaises(PromptTooLargeError):
            await service.chat(
                _request(service, "需要可靠來源", "recovery-irreduciable"),
            )

        self.assertEqual(search.run_call_count, 1)
        self.assertEqual(provider.calls, [])

    async def test_small_evidence_does_not_trigger_recovery_or_change_payload(self) -> None:
        service, provider, search = _service(_bundle(snippet_size=20, item_count=2))

        with self.assertNoLogs("services.chat_service", level="WARNING"):
            await service.chat(_request(service, "小型證據", "recovery-small"))

        self.assertEqual(search.run_call_count, 1)
        self.assertEqual(len(provider.calls), 1)
        request = provider.calls[0]
        evidence = next(
            message.content
            for message in request.conversation_messages  # type: ignore[union-attr]
            if "<search_evidence>" in message.content
        )
        self.assertIn("SENSITIVE_TITLE_1", evidence)
        self.assertIn("SENSITIVE_TITLE_2", evidence)

    def test_compaction_keeps_one_complete_entry_for_each_query(self) -> None:
        items = _bundle(snippet_size=1, item_count=4).items

        after_first = _remove_lowest_value_text_evidence_item(items)
        assert after_first is not None
        after_second = _remove_lowest_value_text_evidence_item(after_first)
        assert after_second is not None

        self.assertEqual([item.rank for item in after_first], [1, 2, 3])
        self.assertEqual([item.rank for item in after_second], [1, 2])
        self.assertEqual(
            {item.originating_query_index for item in after_second}, {1, 2},
        )
        self.assertIsNone(_remove_lowest_value_text_evidence_item(after_second))


if __name__ == "__main__":
    unittest.main()
