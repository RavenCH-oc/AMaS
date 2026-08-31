"""SC1-4C-E end-to-end provider payload proof with local SDK fakes only."""

from __future__ import annotations

import base64
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace

from services.ambient_context_formatter import AmbientContextFormatter
from services.chat_service import ChatRequest, ChatService
from services.config_loader import ContextSettings
from services.context_key_factory import ContextKeyFactory
from services.context_manager import ContextManager
from services.context_provenance import ConversationContextSource
from services.context_scope import ContextScope
from services.conversation_formatter import ConversationFormatter
from services.conversation_summary import ConversationSummary
from services.discord_identity import DiscordUserIdentity
from services.image_input import ImageInput
from services.llm.base import ConversationMessage
from services.llm.deepseek import DeepSeekLLMProvider
from services.llm.provider_router import ProviderRouter
from services.llm.qwen_text_provider import QwenTextProvider
from services.llm.qwen_vision_provider import QwenVisionProvider
from services.prompt_budget import PriorityBudgetContext, PromptBudgetManager, RequiredContextBudgetError
from services.search.models import (
    EvidenceLevel,
    SearchEvidenceBundle,
    SearchEvidenceItem,
    SearchMode,
    SourceType,
)
from services.transient_context import (
    AmbientMessage,
    ReplyAttachmentContext,
    ReplyContext,
    ReplyResolutionOutcome,
    ReplyResolutionStatus,
)


_NOW = datetime(2026, 8, 20, 12, 0, tzinfo=UTC)
_CURRENT_MARKER = "SECRET_E_CURRENT_UNIQUE"


class _LengthEstimator:
    def estimate_text(self, text: str) -> int:
        return len(text)

    def estimate_messages(self, messages: object) -> int:
        return sum(1 + len(message.content) for message in messages)  # type: ignore[union-attr]


class _FakeCompletions:
    def __init__(self) -> None:
        self.requests: list[dict[str, object]] = []

    async def create(self, **kwargs: object) -> object:
        self.requests.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="provider ok"))]
        )


class _FakeClient:
    def __init__(self, completions: _FakeCompletions) -> None:
        self.chat = SimpleNamespace(completions=completions)


class _PromptBuilder:
    def build_system_prompt(
        self, summary: object | None = None, *, includes_images: bool = False
    ) -> str:
        suffix = "" if summary is None else f"\n<summary>{summary.text}</summary>"
        image = "\nIMAGES=YES" if includes_images else ""
        return "SYSTEM_E_FIXED_RULES" + image + suffix


class _RecordingBudgetManager(PromptBudgetManager):
    def __init__(self, settings: ContextSettings) -> None:
        super().__init__(settings, _LengthEstimator())
        self.calls: list[dict[str, object]] = []
        self.results = []

    def fit(self, **kwargs: object):
        self.calls.append(dict(kwargs))
        result = super().fit(**kwargs)  # type: ignore[arg-type]
        self.results.append(result)
        return result


class _EvidenceSearchOrchestrator:
    def __init__(self, marker: str) -> None:
        self._marker = marker
        self._settings = SimpleNamespace(
            execution=SimpleNamespace(max_sources_in_final_answer=6)
        )

    def decide(self, _value: object, **_kwargs: object) -> object:
        return SimpleNamespace(mode=SearchMode.REQUIRED)

    async def run(self, _value: object, *_args: object, **_kwargs: object) -> object:
        bundle = SearchEvidenceBundle(
            query_summary=self._marker,
            evidence_level=EvidenceLevel.MODERATE,
            items=(
                SearchEvidenceItem(
                    1,
                    "Fixture evidence",
                    "fixture.example",
                    "https://fixture.example/evidence",
                    self._marker,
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
    source_message_id: int, question: str, answer: str, *, author_id: int = 100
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


def _ambient(message_id: int, content: str, *, author_id: int = 200) -> AmbientMessage:
    return AmbientMessage(
        message_id=message_id,
        author_id=author_id,
        author_display_name=str(author_id),
        content=content,
        created_at=_NOW,
    )


def _image(
    attachment_id: int, data: bytes, *, message_id: int, author_id: int
) -> ImageInput:
    return ImageInput(
        filename=f"fixture-{attachment_id}.png",
        media_type="image/png",
        data=data,
        source_message_id=message_id,
        source_author_id=author_id,
        source_attachment_id=attachment_id,
    )


class ProviderPayloadProofTests(unittest.IsolatedAsyncioTestCase):
    async def test_e1_fresh_qwen_payload_never_reintroduces_suppressed_context(self) -> None:
        harness = await self._run(
            "請獨立解釋黑洞的形成機制。 " + _CURRENT_MARKER,
            formal_messages=_formal(10, "SECRET_E_FRESH_STALE_FORMAL", "old answer"),
            ambient_messages=(_ambient(20, "SECRET_E_FRESH_STALE_AMBIENT"),),
            summary=ConversationSummary("SECRET_E_FRESH_SUMMARY", 2, 1),
        )
        messages = self._qwen_messages(harness)
        text = self._payload_text(messages)
        self._assert_once(text, _CURRENT_MARKER)
        for marker in (
            "SECRET_E_FRESH_STALE_FORMAL",
            "SECRET_E_FRESH_STALE_AMBIENT",
            "SECRET_E_FRESH_SUMMARY",
        ):
            self.assertNotIn(marker, text)
        self.assertEqual([message["role"] for message in messages], ["system", "user"])
        self._assert_common_payload_invariants(text)

    async def test_e2_explicit_reply_qwen_payload_is_distinct_and_once(self) -> None:
        harness = await self._run(
            "那功耗呢？ " + _CURRENT_MARKER,
            formal_messages=_formal(10, "SECRET_E_REPLY_FORMAL_NOISE", "old answer"),
            ambient_messages=(_ambient(20, "SECRET_E_REPLY_AMBIENT_NOISE"),),
            summary=ConversationSummary("SECRET_E_REPLY_SUMMARY", 2, 1),
            reply_context=ReplyContext(30, 200, "SECRET_E_REPLY_TARGET", "Other"),
        )
        messages = self._qwen_messages(harness)
        text = self._payload_text(messages)
        self._assert_once(text, "SECRET_E_REPLY_TARGET")
        self._assert_once(text, _CURRENT_MARKER)
        for marker in (
            "SECRET_E_REPLY_FORMAL_NOISE",
            "SECRET_E_REPLY_AMBIENT_NOISE",
            "SECRET_E_REPLY_SUMMARY",
        ):
            self.assertNotIn(marker, text)
        self.assertEqual([message["role"] for message in messages], ["system", "user", "user"])
        self.assertEqual(messages[1]["role"], "user")
        self._assert_common_payload_invariants(text)

    async def test_e3_explicit_reply_deepseek_sdk_payload_matches_qwen_semantics(self) -> None:
        harness = await self._run(
            "那功耗呢？ " + _CURRENT_MARKER,
            text_route="deepseek",
            formal_messages=_formal(10, "SECRET_E_REPLY_FORMAL_NOISE", "old answer"),
            ambient_messages=(_ambient(20, "SECRET_E_REPLY_AMBIENT_NOISE"),),
            summary=ConversationSummary("SECRET_E_REPLY_SUMMARY", 2, 1),
            reply_context=ReplyContext(30, 200, "SECRET_E_REPLY_TARGET", "Other"),
        )
        messages = self._deepseek_messages(harness)
        text = self._payload_text(messages)
        self._assert_once(text, "SECRET_E_REPLY_TARGET")
        self._assert_once(text, _CURRENT_MARKER)
        for marker in (
            "SECRET_E_REPLY_FORMAL_NOISE",
            "SECRET_E_REPLY_AMBIENT_NOISE",
            "SECRET_E_REPLY_SUMMARY",
        ):
            self.assertNotIn(marker, text)
        self.assertEqual([message["role"] for message in messages], ["system", "user", "user"])
        self._assert_common_payload_invariants(text)

    async def test_e4_summary_retained_reaches_qwen_system_once(self) -> None:
        harness = await self._run(
            "What did we discuss earlier? " + _CURRENT_MARKER,
            summary=ConversationSummary("SECRET_E_SUMMARY_SELECTED", 8, 2),
        )
        messages = self._qwen_messages(harness)
        self._assert_once(str(messages[0]["content"]), "SECRET_E_SUMMARY_SELECTED")
        self._assert_once(self._payload_text(messages), _CURRENT_MARKER)
        self._assert_common_payload_invariants(self._payload_text(messages))

    async def test_e5_removed_summary_does_not_reappear_in_qwen_payload(self) -> None:
        summary = ConversationSummary("SECRET_E_SUMMARY_REMOVED", 8, 2)
        probe = await self._run("What did we discuss earlier? " + _CURRENT_MARKER, summary=summary)
        call = probe.budget.calls[0]
        context = self._priority_context(call)
        available = self._estimate_call(
            call,
            replace(context, summary_option=None),
            system_prompt=context.summary_option.system_prompt_without_summary,
        )
        pressured = await self._run(
            "What did we discuss earlier? " + _CURRENT_MARKER,
            summary=summary,
            available_input_tokens=available,
        )
        messages = self._qwen_messages(pressured)
        text = self._payload_text(messages)
        self.assertNotIn("SECRET_E_SUMMARY_REMOVED", text)
        self.assertEqual(
            messages[0]["content"],
            pressured.budget.results[0].effective_system_prompt,
        )
        self.assertNotIn("SECRET_E_SUMMARY_REMOVED", messages[0]["content"])
        self._assert_common_payload_invariants(text)

    async def test_e6_p3_ambient_trim_does_not_reappear_in_qwen_payload(self) -> None:
        current = "他剛剛說要去哪？"
        ambient = (
            _ambient(20, "我要去大阪。 SECRET_E_P2_PRIMARY", author_id=200),
            _ambient(21, "大阪今天很熱。 SECRET_E_P3_SUPPORT", author_id=201),
        )
        probe = await self._run(current, ambient_messages=ambient)
        call = probe.budget.calls[0]
        context = self._priority_context(call)
        primary = tuple(
            item for item in context.ambient_items if int(item.priority) == 2
        )
        self.assertEqual(len(primary), 1)
        self.assertIn("SECRET_E_P2_PRIMARY", primary[0].message.content)
        available = self._estimate_call(call, replace(context, ambient_items=primary))
        pressured = await self._run(
            current, ambient_messages=ambient, available_input_tokens=available
        )
        text = self._payload_text(self._qwen_messages(pressured))
        self.assertIn("SECRET_E_P2_PRIMARY", text)
        self.assertNotIn("SECRET_E_P3_SUPPORT", text)
        self._assert_once(text, "他剛剛說要去哪？")
        self._assert_common_payload_invariants(text)

    async def test_e7_formal_exchange_survives_or_is_removed_atomically_at_provider(self) -> None:
        formal = _formal(
            70,
            "SECRET_E_FORMAL_USER trace_id-42",
            "SECRET_E_FORMAL_ASSISTANT trace_id-42",
        )
        current = "那 trace_id-42 呢？ " + _CURRENT_MARKER
        retained = await self._run(current, formal_messages=formal)
        retained_text = self._payload_text(self._qwen_messages(retained))
        self.assertIn("SECRET_E_FORMAL_USER", retained_text)
        self.assertIn("SECRET_E_FORMAL_ASSISTANT", retained_text)
        call = retained.budget.calls[0]
        context = self._priority_context(call)
        available = self._estimate_call(
            call, replace(context, formal_exchange_groups=())
        )
        removed = await self._run(
            current, formal_messages=formal, available_input_tokens=available
        )
        removed_text = self._payload_text(self._qwen_messages(removed))
        self.assertNotIn("SECRET_E_FORMAL_USER", removed_text)
        self.assertNotIn("SECRET_E_FORMAL_ASSISTANT", removed_text)
        self._assert_common_payload_invariants(retained_text)
        self._assert_common_payload_invariants(removed_text)

    async def test_e8_p1_reply_survives_at_tight_budget_boundary(self) -> None:
        reply = ReplyContext(30, 200, "SECRET_E_P1_REPLY", "Other")
        current = "那功耗呢？ " + _CURRENT_MARKER
        probe = await self._run(current, reply_context=reply)
        available = probe.budget.results[0].estimated_total_input_tokens
        pressured = await self._run(
            current, reply_context=reply, available_input_tokens=available
        )
        text = self._payload_text(self._qwen_messages(pressured))
        self._assert_once(text, "SECRET_E_P1_REPLY")
        self._assert_once(text, _CURRENT_MARKER)
        self._assert_common_payload_invariants(text)

    async def test_e9_unsatisfiable_p1_emits_no_provider_payload(self) -> None:
        reply = ReplyContext(30, 200, "SECRET_E_P1_REPLY", "Other")
        current = "那功耗呢？ " + _CURRENT_MARKER
        probe = await self._run(current, reply_context=reply)
        call = probe.budget.calls[0]
        context = self._priority_context(call)
        available = self._estimate_call(
            call,
            replace(context, reply_item=None),
            reply_message=None,
        )
        harness = self._make_harness(available_input_tokens=available)
        prior = _formal(10, "prior question", "prior answer")
        await harness.manager.replace_state(harness.key, messages=prior, summary=None)
        with self.assertRaises(RequiredContextBudgetError) as captured:
            await harness.service.chat(
                self._request(harness, current, reply_context=reply)
            )
        self.assertEqual(
            captured.exception.failure_code,
            "direct_reply_budget_unsatisfiable",
        )
        self.assertEqual(len(harness.qwen_text.requests), 0)
        self.assertEqual(await harness.manager.get_messages(harness.key), prior)

    async def test_e10_p0_evidence_survives_when_p2_context_is_trimmed(self) -> None:
        current = "那 model-x 呢？ " + _CURRENT_MARKER
        ambient = (_ambient(20, "model-x SECRET_E_P2_DROP_FOR_EVIDENCE", author_id=100),)
        probe = await self._run(
            current,
            ambient_messages=ambient,
            search_orchestrator=_EvidenceSearchOrchestrator("SECRET_E_EVIDENCE"),
        )
        call = probe.budget.calls[0]
        context = self._priority_context(call)
        available = self._estimate_call(
            call, replace(context, ambient_items=())
        )
        pressured = await self._run(
            current,
            ambient_messages=ambient,
            search_orchestrator=_EvidenceSearchOrchestrator("SECRET_E_EVIDENCE"),
            available_input_tokens=available,
        )
        text = self._payload_text(self._qwen_messages(pressured))
        self.assertIn("SECRET_E_EVIDENCE", text)
        self.assertNotIn("SECRET_E_P2_DROP_FOR_EVIDENCE", text)
        self._assert_common_payload_invariants(text)

    async def test_e11_reference_unavailable_marker_survives_to_qwen_payload(self) -> None:
        outcome = ReplyResolutionOutcome(ReplyResolutionStatus.REFERENCE_HTTP_FAILED)
        harness = await self._run(
            "請獨立回答目前問題。 " + _CURRENT_MARKER,
            reply_resolution_outcome=outcome,
        )
        text = self._payload_text(self._qwen_messages(harness))
        self._assert_once(text, "<reply_context_unavailable>")
        self._assert_once(text, _CURRENT_MARKER)
        self._assert_common_payload_invariants(text)

    async def test_e12_qwen_vision_payload_preserves_context_and_image_order(self) -> None:
        reply_image = _image(41, b"reply-image", message_id=30, author_id=200)
        current_image = _image(42, b"current-image", message_id=9000, author_id=100)
        harness = await self._run(
            "請描述圖片。 " + _CURRENT_MARKER,
            formal_messages=_formal(10, "SECRET_E_VISION_FORMAL_NOISE", "old answer"),
            ambient_messages=(_ambient(20, "SECRET_E_VISION_AMBIENT_NOISE"),),
            reply_context=ReplyContext(30, 200, "SECRET_E_VISION_REPLY", "Other"),
            images=(current_image,),
            reply_attachment_context=ReplyAttachmentContext(
                source_message_id=30,
                source_author_id=200,
                images=(reply_image,),
            ),
        )
        messages = self._qwen_messages(harness, vision=True)
        text = self._payload_text(messages)
        self._assert_once(text, "SECRET_E_VISION_REPLY")
        self._assert_once(text, _CURRENT_MARKER)
        self.assertNotIn("SECRET_E_VISION_FORMAL_NOISE", text)
        self.assertNotIn("SECRET_E_VISION_AMBIENT_NOISE", text)
        content = messages[-1]["content"]
        image_urls = [
            part["image_url"]["url"]
            for part in content
            if part.get("type") == "image_url"
        ]
        self.assertEqual(
            image_urls,
            [
                "data:image/png;base64," + base64.b64encode(b"reply-image").decode("ascii"),
                "data:image/png;base64," + base64.b64encode(b"current-image").decode("ascii"),
            ],
        )
        self.assertEqual(content[-1], {"type": "text", "text": harness.qwen_text_user_text})
        self._assert_common_payload_invariants(text)
        self.assertEqual(len(harness.qwen_vision.requests), 1)

    async def _run(
        self,
        current_text: str,
        *,
        text_route: str = "qwen_text",
        formal_messages: tuple[ConversationMessage, ...] = (),
        ambient_messages: tuple[AmbientMessage, ...] = (),
        reply_context: ReplyContext | None = None,
        reply_resolution_outcome: ReplyResolutionOutcome = ReplyResolutionOutcome(
            ReplyResolutionStatus.NO_REFERENCE
        ),
        summary: ConversationSummary | None = None,
        images: tuple[ImageInput, ...] = (),
        reply_attachment_context: ReplyAttachmentContext | None = None,
        search_orchestrator: object | None = None,
        available_input_tokens: int | None = None,
    ) -> SimpleNamespace:
        harness = self._make_harness(
            text_route=text_route,
            available_input_tokens=available_input_tokens,
            search_orchestrator=search_orchestrator,
        )
        await harness.manager.replace_state(
            harness.key,
            messages=formal_messages,
            summary=summary,
        )
        await harness.service.chat(
            self._request(
                harness,
                current_text,
                ambient_messages=ambient_messages,
                reply_context=reply_context,
                reply_resolution_outcome=reply_resolution_outcome,
                images=images,
                reply_attachment_context=reply_attachment_context,
            )
        )
        return harness

    @staticmethod
    def _make_harness(
        *,
        text_route: str = "qwen_text",
        available_input_tokens: int | None = None,
        search_orchestrator: object | None = None,
    ) -> SimpleNamespace:
        settings = ContextSettings(
            max_messages=20,
            max_prompt_tokens=(100_000 if available_input_tokens is None else available_input_tokens),
            reserved_output_tokens=0,
            max_user_input_tokens=10_000,
            summary_trigger_tokens=90_000,
            summary_target_tokens=1_000,
            summary_min_messages=6,
            scope=ContextScope.CHANNEL,
        )
        qwen_text = _FakeCompletions()
        qwen_vision = _FakeCompletions()
        deepseek = _FakeCompletions()
        router = ProviderRouter(
            deepseek_provider=DeepSeekLLMProvider(client=_FakeClient(deepseek)),
            qwen_text_provider=QwenTextProvider(
                client=_FakeClient(qwen_text),
                model="qwen-text-fixture",
                timeout_seconds=1,
                enable_thinking=False,
                max_output_tokens=128,
            ),
            qwen_vision_provider=QwenVisionProvider(
                client=_FakeClient(qwen_vision),
                model="qwen-vision-fixture",
                timeout_seconds=1,
                enable_thinking=False,
                thinking_budget=1,
                max_output_tokens=128,
                max_images_per_request=4,
                max_raw_image_bytes=1_000,
                max_total_raw_image_bytes=2_000,
            ),
            text_provider_name=text_route,
        )
        manager = ContextManager(max_messages=settings.max_messages)
        factory = ContextKeyFactory(settings.scope)
        budget = _RecordingBudgetManager(settings)
        service = ChatService(
            router,
            _PromptBuilder(),  # type: ignore[arg-type]
            manager,
            budget,
            None,
            factory,
            ConversationFormatter(),
            search_orchestrator=search_orchestrator,  # type: ignore[arg-type]
        )
        identity = DiscordUserIdentity(100, "Requester", "<@100>")
        key = factory.create(guild_id=1, channel_id=10, identity=identity)
        return SimpleNamespace(
            service=service,
            manager=manager,
            budget=budget,
            identity=identity,
            key=key,
            qwen_text=qwen_text,
            qwen_vision=qwen_vision,
            deepseek=deepseek,
            qwen_text_user_text=None,
        )

    @staticmethod
    def _request(
        harness: SimpleNamespace,
        current_text: str,
        *,
        ambient_messages: tuple[AmbientMessage, ...] = (),
        reply_context: ReplyContext | None = None,
        reply_resolution_outcome: ReplyResolutionOutcome = ReplyResolutionOutcome(
            ReplyResolutionStatus.NO_REFERENCE
        ),
        images: tuple[ImageInput, ...] = (),
        reply_attachment_context: ReplyAttachmentContext | None = None,
    ) -> ChatRequest:
        return ChatRequest(
            harness.key,
            harness.identity,
            current_text,
            ambient_messages=ambient_messages,
            reply_context=reply_context,
            reply_resolution_outcome=reply_resolution_outcome,
            images=images,
            reply_attachment_context=reply_attachment_context,
            source_message_id=9000,
            source_message_occurred_at_utc=_NOW,
        )

    @staticmethod
    def _priority_context(call: dict[str, object]) -> PriorityBudgetContext:
        context = call["priority_context"]
        assert isinstance(context, PriorityBudgetContext)
        return context

    @staticmethod
    def _estimate_call(
        call: dict[str, object],
        context: PriorityBudgetContext,
        *,
        system_prompt: str | None = None,
        reply_message: ConversationMessage | None | object = ...,
    ) -> int:
        estimator = _LengthEstimator()
        if system_prompt is None:
            system_prompt = (
                context.summary_option.system_prompt_with_summary
                if context.summary_option is not None
                else call["system_prompt"]
            )
        formatted_ambient = AmbientContextFormatter().format(
            tuple(item.message for item in context.ambient_items),
            current_requester_id=call["current_requester_id"],
        )
        selected_reply = (
            call["reply_context_message"] if reply_message is ... else reply_message
        )
        messages = tuple(
            message
            for group in context.formal_exchange_groups
            for message in group.messages
        )
        if formatted_ambient is not None:
            messages = (*messages, formatted_ambient)
        if selected_reply is not None:
            messages = (*messages, selected_reply)  # type: ignore[arg-type]
        evidence = call["evidence_context_message"]
        if evidence is not None:
            messages = (*messages, evidence)  # type: ignore[arg-type]
        return (
            estimator.estimate_text(system_prompt)
            + estimator.estimate_messages(messages)
            + estimator.estimate_text(call["user_message"])
        )

    @staticmethod
    def _qwen_messages(harness: SimpleNamespace, *, vision: bool = False) -> list[dict[str, object]]:
        requests = harness.qwen_vision.requests if vision else harness.qwen_text.requests
        assert len(requests) == 1
        messages = requests[0]["messages"]
        assert isinstance(messages, list)
        if vision:
            harness.qwen_text_user_text = next(
                part["text"]
                for part in messages[-1]["content"]
                if part.get("type") == "text" and _CURRENT_MARKER in part["text"]
            )
        return messages

    @staticmethod
    def _deepseek_messages(harness: SimpleNamespace) -> list[dict[str, str]]:
        assert len(harness.deepseek.requests) == 1
        messages = harness.deepseek.requests[0]["messages"]
        assert isinstance(messages, list)
        return messages

    @staticmethod
    def _payload_text(messages: list[dict[str, object]]) -> str:
        segments: list[str] = []
        for message in messages:
            content = message["content"]
            if isinstance(content, str):
                segments.append(content)
            else:
                segments.extend(
                    part["text"]
                    for part in content
                    if part.get("type") == "text"
                )
        return "\n".join(segments)

    def _assert_common_payload_invariants(self, text: str) -> None:
        for marker in (
            "P0_MANDATORY",
            "P1_DIRECT_REPLY",
            "P2_DEPENDENCY",
            "P3_SUPPORTING",
            "P4_FALLBACK",
            "direct_reply_budget_unsatisfiable",
            "formal-exchange:",
            "formal-assistant-for:",
            "discord-message:",
        ):
            self.assertNotIn(marker, text)

    def _assert_once(self, text: str, marker: str) -> None:
        self.assertEqual(text.count(marker), 1, marker)


if __name__ == "__main__":
    unittest.main()
