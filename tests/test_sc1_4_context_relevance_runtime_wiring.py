"""SC1-4C-C runtime seam tests before priority-aware budget integration."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime
from types import SimpleNamespace

from services.chat_service import ChatRequest, ChatService
from services.config_loader import ContextSettings
from services.context_key_factory import ContextKeyFactory
from services.context_manager import ContextManager
from services.context_relevance import ContextDependencyMode, ContextRelevanceSelector
from services.context_relevance_adapter import (
    ContextRelevanceAdapter,
    FormalHistoryStatus,
)
from services.context_scope import ContextScope
from services.conversation_formatter import ConversationFormatter
from services.conversation_summary import ConversationSummary
from services.discord_identity import DiscordUserIdentity
from services.image_input import ImageInput
from services.llm.base import ConversationMessage, LLMRequest
from services.llm.mock import MockLLMProvider
from services.llm.mock_multimodal import MockMultimodalLLMProvider
from services.prompt_budget import PromptBudgetManager
from services.search.models import (
    EvidenceLevel,
    SearchEvidenceBundle,
    SearchEvidenceItem,
    SearchMode,
    SourceType,
)
from services.transient_context import AmbientMessage, ReplyContext


_NOW = datetime(2026, 8, 20, 12, 0, tzinfo=UTC)


class _LengthEstimator:
    def estimate_text(self, text: str) -> int:
        return len(text)

    def estimate_messages(self, messages: object) -> int:
        return sum(1 + len(message.content) for message in messages)


class _RecordingPromptBuilder:
    def __init__(self) -> None:
        self.summaries: list[object | None] = []
        self.includes_images: list[bool] = []

    def build_system_prompt(
        self, summary: object = None, *, includes_images: bool = False
    ) -> str:
        self.summaries.append(summary)
        self.includes_images.append(includes_images)
        suffix = f"\nSUMMARY={summary.text}" if summary is not None else ""
        return "SC1-4C-C SYSTEM" + suffix


class _RecordingBudgetManager(PromptBudgetManager):
    def __init__(self, settings: ContextSettings) -> None:
        super().__init__(settings, _LengthEstimator())
        self.calls: list[dict[str, object]] = []

    def fit(self, **kwargs: object):
        self.calls.append(dict(kwargs))
        return super().fit(**kwargs)  # type: ignore[arg-type]


class _RecordingAdapter(ContextRelevanceAdapter):
    __slots__ = ("calls", "prepared")

    def __init__(self) -> None:
        self.calls = 0
        self.prepared: list[object] = []

    def prepare(self, **kwargs: object):
        self.calls += 1
        result = super().prepare(**kwargs)  # type: ignore[arg-type]
        self.prepared.append(result)
        return result


class _RecordingSelector:
    def __init__(self) -> None:
        self.calls = 0
        self.plans: list[object] = []
        self._selector = ContextRelevanceSelector()

    def select(self, request: object):
        self.calls += 1
        plan = self._selector.select(request)  # type: ignore[arg-type]
        self.plans.append(plan)
        return plan


class _RecordingTextProvider(MockLLMProvider):
    def __init__(self) -> None:
        self.calls = 0
        self.last_request: LLMRequest | None = None

    async def generate_request(self, request: LLMRequest):
        self.calls += 1
        self.last_request = request
        return await super().generate_request(request)


class _EvidenceSearchOrchestrator:
    def __init__(self) -> None:
        self._settings = SimpleNamespace(
            execution=SimpleNamespace(max_sources_in_final_answer=6)
        )

    def decide(self, _value: object, **_kwargs: object) -> object:
        return SimpleNamespace(mode=SearchMode.REQUIRED)

    async def run(self, _value: object, *_args: object, **_kwargs: object) -> object:
        bundle = SearchEvidenceBundle(
            query_summary="fixture evidence",
            evidence_level=EvidenceLevel.MODERATE,
            items=(
                SearchEvidenceItem(
                    1,
                    "Fixture source",
                    "fixture.example",
                    "https://fixture.example/evidence",
                    "Verified fixture evidence.",
                    None,
                    1,
                    SourceType.PRIMARY,
                    1,
                ),
            ),
            generated_at_utc=_NOW,
            searched_freshness=(),
            limitations=("fixture",),
        )
        return SimpleNamespace(
            scratch=SimpleNamespace(
                decision=SimpleNamespace(mode=SearchMode.REQUIRED, reason_codes=()),
                plan=None,
                selected_page_result_ids=(),
            ),
            evidence_assessment=SimpleNamespace(evidence_level=EvidenceLevel.MODERATE),
            page_evidence_bundle=None,
            evidence_bundle=bundle,
            search_quota_reservation=None,
            search_performed=True,
            external_search_call_attempted=False,
        )


def _formal(
    source_message_id: int | None,
    question: str,
    answer: str,
    *,
    author_id: int = 100,
) -> tuple[ConversationMessage, ConversationMessage]:
    return (
        ConversationMessage(
            role="user",
            content=question,
            author_id=author_id,
            author_display_name=str(author_id),
            source_message_id=source_message_id,
            created_at_utc=_NOW,
        ),
        ConversationMessage(
            role="assistant",
            content=answer,
            created_at_utc=_NOW,
        ),
    )


def _ambient(
    message_id: int, content: str, *, author_id: int = 200
) -> AmbientMessage:
    return AmbientMessage(
        message_id=message_id,
        author_id=author_id,
        author_display_name=str(author_id),
        content=content,
        created_at=_NOW,
    )


def _image() -> ImageInput:
    return ImageInput(
        filename="fixture.png",
        media_type="image/png",
        data=b"sc1-4c-c-image",
        source_message_id=800,
        source_author_id=100,
        source_attachment_id=801,
    )


def _make_harness(
    *,
    provider: object | None = None,
    search_orchestrator: object | None = None,
) -> SimpleNamespace:
    settings = ContextSettings(
        max_messages=20,
        max_prompt_tokens=100_000,
        reserved_output_tokens=100,
        max_user_input_tokens=10_000,
        summary_trigger_tokens=90_000,
        summary_target_tokens=1_000,
        summary_min_messages=6,
        scope=ContextScope.CHANNEL,
    )
    manager = ContextManager(max_messages=settings.max_messages)
    factory = ContextKeyFactory(settings.scope)
    prompt_builder = _RecordingPromptBuilder()
    budget = _RecordingBudgetManager(settings)
    adapter = _RecordingAdapter()
    selector = _RecordingSelector()
    selected_provider = provider or _RecordingTextProvider()
    service = ChatService(
        selected_provider,  # type: ignore[arg-type]
        prompt_builder,  # type: ignore[arg-type]
        manager,
        budget,
        None,
        factory,
        ConversationFormatter(),
        search_orchestrator=search_orchestrator,  # type: ignore[arg-type]
        context_relevance_adapter=adapter,
        context_relevance_selector=selector,  # type: ignore[arg-type]
    )
    identity = DiscordUserIdentity(100, "Requester", "<@100>")
    key = factory.create(guild_id=1, channel_id=10, identity=identity)
    return SimpleNamespace(
        service=service,
        manager=manager,
        prompt_builder=prompt_builder,
        budget=budget,
        adapter=adapter,
        selector=selector,
        provider=selected_provider,
        identity=identity,
        key=key,
    )


class ContextRelevanceRuntimeWiringTests(unittest.IsolatedAsyncioTestCase):
    async def _execute(
        self,
        current_text: str,
        *,
        formal_messages: tuple[ConversationMessage, ...] = (),
        ambient_messages: tuple[AmbientMessage, ...] = (),
        reply_context: ReplyContext | None = None,
        summary: ConversationSummary | None = None,
        provider: object | None = None,
        search_orchestrator: object | None = None,
        images: tuple[ImageInput, ...] = (),
    ) -> tuple[SimpleNamespace, ChatRequest]:
        harness = _make_harness(
            provider=provider,
            search_orchestrator=search_orchestrator,
        )
        await harness.manager.replace_state(
            harness.key,
            messages=formal_messages,
            summary=summary,
        )
        request = ChatRequest(
            harness.key,
            harness.identity,
            current_text,
            ambient_messages=ambient_messages,
            reply_context=reply_context,
            images=images,
            source_message_id=9000,
            source_message_occurred_at_utc=_NOW,
        )

        await harness.service.chat(request)

        self.assertEqual(harness.adapter.calls, 1)
        self.assertEqual(harness.selector.calls, 1)
        self.assertEqual(len(harness.budget.calls), 1)
        return harness, request

    async def test_c1_fresh_suppresses_unrelated_conversation_and_summary(self) -> None:
        summary = ConversationSummary("old summary", 2, 1)
        harness, _ = await self._execute(
            "黑洞是怎麼形成的？",
            formal_messages=_formal(10, "old keyboard issue", "old answer"),
            ambient_messages=(_ambient(20, "recent ramen plan"),),
            summary=summary,
        )
        call = harness.budget.calls[0]
        self.assertEqual(call["conversation_messages"], ())
        self.assertEqual(call["ambient_messages"], ())
        self.assertIsNone(call["reply_context_message"])
        self.assertFalse(call["summary_present"])
        self.assertIsNone(harness.prompt_builder.summaries[0])

    async def test_c2_local_pronoun_selects_only_minimal_ambient(self) -> None:
        harness, _ = await self._execute(
            "它能跑這個模型嗎？",
            ambient_messages=(
                _ambient(20, "unrelated lunch"),
                _ambient(21, "I bought a Mac mini"),
            ),
            summary=ConversationSummary("old summary", 2, 1),
        )
        call = harness.budget.calls[0]
        self.assertEqual(
            tuple(message.message_id for message in call["ambient_messages"]),
            (21,),
        )
        self.assertFalse(call["summary_present"])

    async def test_c3_explicit_reply_is_the_only_conversation_context(self) -> None:
        reply = ReplyContext(30, 200, "RTX 5090 target", "Other")
        harness, _ = await self._execute(
            "那功耗呢？",
            formal_messages=_formal(10, "old formal", "old answer"),
            ambient_messages=(_ambient(20, "conflicting RX 9070"),),
            reply_context=reply,
            summary=ConversationSummary("old summary", 2, 1),
        )
        call = harness.budget.calls[0]
        self.assertEqual(call["conversation_messages"], ())
        self.assertEqual(call["ambient_messages"], ())
        self.assertIn("RTX 5090 target", call["reply_context_message"].content)
        self.assertFalse(call["summary_present"])
        provider_request = harness.provider.last_request
        self.assertEqual(
            sum("RTX 5090 target" in message.content for message in provider_request.conversation_messages),
            1,
        )

    async def test_c4_long_range_admits_only_stored_summary(self) -> None:
        summary = ConversationSummary("historical project decision", 8, 2)
        harness, _ = await self._execute(
            "What did we discuss earlier?",
            formal_messages=_formal(10, "recent noise", "noise answer"),
            ambient_messages=(_ambient(20, "more noise"),),
            summary=summary,
        )
        call = harness.budget.calls[0]
        plan = harness.selector.plans[0]
        self.assertEqual(plan.dependency_mode, ContextDependencyMode.LONG_RANGE_REFERENCE)
        self.assertEqual(call["conversation_messages"], ())
        self.assertEqual(call["ambient_messages"], ())
        self.assertTrue(call["summary_present"])
        self.assertIs(harness.prompt_builder.summaries[0], summary)

    async def test_c5_malformed_formal_is_unavailable_but_request_continues(self) -> None:
        malformed = _formal(None, "old malformed question", "old answer")
        harness, request = await self._execute(
            "它能跑嗎？",
            formal_messages=malformed,
            ambient_messages=(_ambient(20, "valid ambient antecedent"),),
        )
        prepared = harness.adapter.prepared[0]
        self.assertEqual(
            prepared.formal_history_status,
            FormalHistoryStatus.UNAVAILABLE_MISSING_IDENTITY,
        )
        call = harness.budget.calls[0]
        self.assertEqual(call["conversation_messages"], ())
        self.assertEqual(len(call["ambient_messages"]), 1)
        stored = await harness.manager.get_messages(request.conversation_key)
        self.assertEqual(stored[:2], malformed)
        self.assertEqual(len(stored), 4)

    async def test_c6_cross_source_recency_maps_new_ambient_only(self) -> None:
        harness, _ = await self._execute(
            "它能跑嗎？",
            formal_messages=_formal(10, "old same requester device", "old answer"),
            ambient_messages=(_ambient(20, "new other author device"),),
        )
        call = harness.budget.calls[0]
        self.assertEqual(call["conversation_messages"], ())
        self.assertEqual(
            tuple(message.message_id for message in call["ambient_messages"]),
            (20,),
        )

    async def test_c7_exact_duplicate_retains_complete_formal_pair_only(self) -> None:
        formal = _formal(70, "trace_id-42 build status", "trace_id-42 passed")
        harness, _ = await self._execute(
            "那 trace_id-42 呢？",
            formal_messages=formal,
            ambient_messages=(_ambient(70, "trace_id-42 build status", author_id=100),),
        )
        call = harness.budget.calls[0]
        self.assertEqual(len(call["conversation_messages"]), 2)
        self.assertEqual(call["ambient_messages"], ())
        self.assertIn("trace_id-42 build status", call["conversation_messages"][0].content)
        self.assertIn("trace_id-42 passed", call["conversation_messages"][1].content)

    async def test_c8_discourse_na_distinguishes_fresh_and_dependent_forms(self) -> None:
        fresh, _ = await self._execute(
            "那，黑洞是怎麼形成的？",
            ambient_messages=(_ambient(20, "stale context"),),
            summary=ConversationSummary("old summary", 2, 1),
        )
        self.assertEqual(fresh.budget.calls[0]["ambient_messages"], ())
        self.assertFalse(fresh.budget.calls[0]["summary_present"])

        local, _ = await self._execute(
            "那，這個呢？",
            ambient_messages=(_ambient(21, "valid antecedent"),),
        )
        self.assertEqual(
            tuple(message.message_id for message in local.budget.calls[0]["ambient_messages"]),
            (21,),
        )

    async def test_c9_summary_withholding_does_not_mutate_stored_summary(self) -> None:
        summary = ConversationSummary("durable old summary", 8, 2)
        harness, request = await self._execute(
            "請獨立解釋光合作用。",
            summary=summary,
        )
        self.assertFalse(harness.budget.calls[0]["summary_present"])
        self.assertIsNone(harness.prompt_builder.summaries[0])
        self.assertEqual(
            await harness.manager.get_summary(request.conversation_key), summary
        )

    async def test_c10_search_evidence_and_image_paths_are_preserved(self) -> None:
        evidence, _ = await self._execute(
            "請獨立說明光合作用。",
            ambient_messages=(_ambient(20, "stale conversation"),),
            search_orchestrator=_EvidenceSearchOrchestrator(),
        )
        evidence_call = evidence.budget.calls[0]
        self.assertEqual(evidence_call["ambient_messages"], ())
        self.assertIsNotNone(evidence_call["evidence_context_message"])
        self.assertIn(
            "Verified fixture evidence",
            evidence_call["evidence_context_message"].content,
        )

        image_provider = MockMultimodalLLMProvider()
        image_harness, _ = await self._execute(
            "請描述這張圖片。",
            ambient_messages=(_ambient(20, "stale conversation"),),
            provider=image_provider,
            images=(_image(),),
        )
        self.assertIsNotNone(image_provider.last_request)
        self.assertEqual(len(image_provider.last_request.images), 1)
        self.assertEqual(image_harness.budget.calls[0]["ambient_messages"], ())


if __name__ == "__main__":
    unittest.main()
