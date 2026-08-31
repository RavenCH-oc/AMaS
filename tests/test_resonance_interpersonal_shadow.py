"""Focused runtime and isolation tests for SC1-8B3A shadow observation."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from zoneinfo import ZoneInfo

from services.addressing import (
    AddressingContext,
    AddressingParticipant,
    DiscordActorType,
    TriggerSource,
)
from services.chat_service import ChatRequest, ChatService
from services.config_loader import (
    ContextSettings,
    PersonaSettings,
    ResonanceInterpersonalMutationSettings,
    ResonancePolicySettings,
    load_bot_settings,
)
from services.context_key_factory import ContextKeyFactory
from services.context_manager import ContextManager
from services.context_scope import ContextScope
from services.conversation_formatter import ConversationFormatter
from services.discord_identity import DiscordUserIdentity
from services.image_input import ImageInput
from services.llm.base import ConversationMessage, LLMProvider, LLMRequest, ProviderCapabilities
from services.llm.provider_router import ProviderIntent, ProviderRouter
from services.message_trigger import MessageTrigger
from services.persona.resonance_interpersonal_candidate import InterpersonalCandidateDetector
from services.persona.resonance_interpersonal_evaluator import (
    ResonanceInterpersonalEventEvaluator,
)
from services.persona.resonance_interpersonal_models import InterpersonalEventDecision
from services.persona.resonance_interpersonal_shadow import (
    InterpersonalShadowObservation,
    InterpersonalTargetSource,
    ResonanceInterpersonalShadowService,
)
from services.persona.resonance_interpersonal_mutation import (
    ResonanceInterpersonalMutationService,
)
from services.persona.resonance_policy_application import (
    ResonancePolicyApplicationService,
    ResonancePolicyApplicationStatus,
)
from services.persona.resonance_policy_engine import ResonancePolicyEngine
from services.persona.resonance_models import ResonanceOperation
from services.persona.sqlite_resonance_repository import SQLiteResonanceRepository
from services.persona.runtime_context import (
    IdentityType,
    MemoryVisibility,
    PreferredAddress,
    ResonanceTier,
    RitualIntensity,
    SafetyState,
    TemporaryEmotion,
    TrustedRuntimeContext,
)
from services.prompt_budget import PromptBudgetManager
from services.prompt_builder import PromptBuilder
from services.search.models import SearchOverride
from services.transient_context import ReplyAuthorType, ReplyContext
from services.token_estimator import ConservativeTokenEstimator
from services.usage.models import LLMResult, ProviderUsage


class _ShadowExecutor:
    def __init__(self, decision: InterpersonalEventDecision) -> None:
        self._decision = decision
        self.calls = 0
        self.request: LLMRequest | None = None

    async def generate(self, request: LLMRequest) -> LLMResult:
        self.calls += 1
        self.request = request
        return LLMResult(
            text=json.dumps({"decision": self._decision.value, "confidence": 0.93}),
            provider_name="deepseek",
            model_name="deepseek-test",
            usage=ProviderUsage(
                provider_name="deepseek",
                model_name="deepseek-test",
                input_tokens=10,
                output_tokens=5,
                total_tokens=15,
                cached_input_tokens=0,
                image_count=0,
                usage_available=True,
            ),
            finish_reason="stop",
            duration_ms=1,
        )


class _ChatProvider(LLMProvider):
    def __init__(self, name: str, *, supports_images: bool = False) -> None:
        self.provider_name = name
        self.model_name = f"{name}-test"
        self.calls = 0
        self._capabilities = ProviderCapabilities(
            supports_text=True,
            supports_images=supports_images,
            max_images_per_request=4 if supports_images else None,
            supported_image_media_types=(
                frozenset({"image/jpeg"}) if supports_images else frozenset()
            ),
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    async def generate_request(self, request: LLMRequest) -> LLMResult:
        self.calls += 1
        return LLMResult(
            text="answer",
            provider_name=self.provider_name,
            model_name=self.model_name,
            usage=ProviderUsage(
                provider_name=self.provider_name,
                model_name=self.model_name,
                input_tokens=10,
                output_tokens=5,
                total_tokens=15,
                cached_input_tokens=0,
                image_count=len(request.images),
                usage_available=True,
            ),
            finish_reason="stop",
            duration_ms=1,
        )


class _RecordingShadowService:
    def __init__(self, delegate: ResonanceInterpersonalShadowService) -> None:
        self._delegate = delegate
        self.observations: list[InterpersonalShadowObservation] = []

    async def observe_completed_exchange(self, **kwargs: object) -> InterpersonalShadowObservation:
        observation = await self._delegate.observe_completed_exchange(**kwargs)  # type: ignore[arg-type]
        self.observations.append(observation)
        return observation


class _RecordingMutationService:
    """Runtime seam probe; semantic-to-policy behavior is tested separately."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def process_shadow_observation(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(
            confidence_gate_passed=False,
            signal_type=None,
            requested_delta=0,
            mutation_enabled=False,
            mutation_applied=False,
            reason=SimpleNamespace(value="mutation_disabled"),
            policy_status=None,
            policy_reason=None,
            signal_source=None,
        )


def _addressing(*sources: TriggerSource) -> AddressingContext:
    requester = AddressingParticipant(20, "ExampleUser", DiscordActorType.HUMAN)
    self_bot = AddressingParticipant(999, "AMaS", DiscordActorType.BOT_SELF)
    source_set = frozenset(sources)
    reply_target = (
        ReplyContext(
            message_id=77,
            author_id=999,
            author_display_name="AMaS",
            author_type=ReplyAuthorType.BOT_SELF,
            content="previous AMaS answer",
        )
        if TriggerSource.REPLY_TO_SELF in source_set
        else None
    )
    return AddressingContext(
        requester=requester,
        self_bot=self_bot,
        trigger_sources=tuple(sources),
        self_addressed=bool(
            source_set
            & {
                TriggerSource.DIRECT_SELF_TEXT_ALIAS,
                TriggerSource.DIRECT_SELF_MENTION,
                TriggerSource.REPLY_TO_SELF,
            }
        ),
        explicit_mentions=(self_bot,)
        if TriggerSource.DIRECT_SELF_MENTION in source_set
        else (),
        reply_target=reply_target,
    )


def _runtime_context(*, identity: IdentityType = IdentityType.HUMAN) -> TrustedRuntimeContext:
    is_creator = identity is IdentityType.CREATOR
    return TrustedRuntimeContext(
        identity=identity,
        resonance=100 if is_creator else 50,
        resonance_tier=ResonanceTier.ORIGIN if is_creator else ResonanceTier.OBSERVATION,
        preferred_address=(
            PreferredAddress.FATHER
            if is_creator
            else PreferredAddress.DISPLAY_NAME_OR_SECOND_PERSON
        ),
        temporary_emotion=TemporaryEmotion.CALM,
        safety_state=SafetyState.CLEAR,
        peer_ai_whitelisted=False,
        peer_ai_dialogue_enabled=False,
        peer_ai_session_id=None,
        ritual_verified=False,
        ritual_type=None,
        ritual_intensity=RitualIntensity.R0,
        memory_visibility=MemoryVisibility.PUBLIC_CHANNEL,
        current_local_date=date(2026, 8, 27),
        current_timezone=ZoneInfo("UTC"),
    )


def _shadow_service(
    decision: InterpersonalEventDecision = InterpersonalEventDecision.DIRECT_TARGETED_INSULT,
) -> tuple[ResonanceInterpersonalShadowService, _ShadowExecutor]:
    executor = _ShadowExecutor(decision)
    return (
        ResonanceInterpersonalShadowService(
            candidate_detector=InterpersonalCandidateDetector(_runtime_trigger_names()),
            evaluator=ResonanceInterpersonalEventEvaluator(executor),
        ),
        executor,
    )


def _runtime_trigger_names() -> tuple[str, ...]:
    root = Path(__file__).resolve().parents[1]
    return load_bot_settings(root / "config" / "bot_config.json").trigger.names


class ResonanceInterpersonalShadowServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_normal_and_untargeted_messages_skip_the_evaluator(self) -> None:
        service, executor = _shadow_service()
        for message, addressing, expected_reason in (
            ("AMaS 今天好累", _addressing(TriggerSource.DIRECT_SELF_TEXT_ALIAS), "NO_EVALUATION_MARKER"),
            ("你是不是智障", _addressing(), "NO_TARGET_HINT"),
        ):
            with self.subTest(message=message):
                observation = await service.observe_completed_exchange(
                    user_id=20,
                    current_user_message=message,
                    current_source_message_id=200,
                    addressing_context=addressing,
                    messages=(),
                )
                self.assertFalse(observation.candidate.candidate)
                self.assertEqual(observation.candidate.reason.value, expected_reason)
                self.assertFalse(observation.evaluator_invoked)
                self.assertEqual(observation.evaluation.decision, InterpersonalEventDecision.NONE)
        self.assertEqual(executor.calls, 0)

    async def test_direct_name_and_reply_targeted_insults_invoke_once_with_safe_output(self) -> None:
        for source, expected_target_source in (
            (TriggerSource.DIRECT_SELF_TEXT_ALIAS, InterpersonalTargetSource.DIRECT_NAME),
            (TriggerSource.DIRECT_SELF_MENTION, InterpersonalTargetSource.MENTION),
            (TriggerSource.REPLY_TO_SELF, InterpersonalTargetSource.REPLY),
        ):
            with self.subTest(source=source):
                service, executor = _shadow_service()
                observation = await service.observe_completed_exchange(
                    user_id=20,
                    current_user_message="你是不是智障，這都不會",
                    current_source_message_id=200,
                    addressing_context=_addressing(source),
                    messages=(),
                )
                self.assertTrue(observation.candidate.candidate)
                self.assertTrue(observation.evaluator_invoked)
                self.assertEqual(executor.calls, 1)
                self.assertEqual(observation.target_source, expected_target_source)
                self.assertEqual(
                    observation.evaluation.decision,
                    InterpersonalEventDecision.DIRECT_TARGETED_INSULT,
                )

    async def test_configured_ami_alias_propagates_to_direct_target_shadow_path(self) -> None:
        root = Path(__file__).resolve().parents[1]
        settings = load_bot_settings(root / "config" / "bot_config.json")
        matcher = MessageTrigger(
            settings.trigger.names,
            settings.trigger.mode,
            case_sensitive=settings.trigger.case_sensitive,
        )
        insult_match = matcher.match("阿米你是不是智障")

        assert insult_match is not None
        self.assertTrue(insult_match.is_direct_address)
        self.assertEqual(insult_match.cleaned_message, "你是不是智障")
        service, executor = _shadow_service()
        observation = await service.observe_completed_exchange(
            user_id=20,
            current_user_message=insult_match.cleaned_message,
            current_source_message_id=200,
            addressing_context=_addressing(TriggerSource.DIRECT_SELF_TEXT_ALIAS),
            messages=(),
        )

        self.assertTrue(observation.candidate.candidate)
        self.assertTrue(observation.candidate.direct_amas_reference)
        self.assertTrue(observation.evaluator_invoked)
        self.assertEqual(executor.calls, 1)
        self.assertEqual(observation.target_source, InterpersonalTargetSource.DIRECT_NAME)
        self.assertEqual(
            observation.evaluation.decision,
            InterpersonalEventDecision.DIRECT_TARGETED_INSULT,
        )

        thanks_match = matcher.match("謝謝阿米")
        assert thanks_match is not None
        self.assertFalse(thanks_match.is_direct_address)
        thanks_observation = await service.observe_completed_exchange(
            user_id=20,
            current_user_message=thanks_match.cleaned_message,
            current_source_message_id=201,
            addressing_context=_addressing(TriggerSource.LEGACY_CONTAINS_SELF_ALIAS),
            messages=(),
        )
        self.assertFalse(thanks_observation.candidate.candidate)
        self.assertFalse(thanks_observation.evaluator_invoked)
        self.assertEqual(executor.calls, 1)

    async def test_correction_and_code_profanity_remain_evaluator_none(self) -> None:
        for message in (
            "你剛剛是不是講錯了",
            "幹這破 code 到底誰寫的",
        ):
            with self.subTest(message=message):
                service, executor = _shadow_service(InterpersonalEventDecision.NONE)
                observation = await service.observe_completed_exchange(
                    user_id=20,
                    current_user_message=message,
                    current_source_message_id=200,
                    addressing_context=_addressing(TriggerSource.DIRECT_SELF_TEXT_ALIAS),
                    messages=(),
                )
                self.assertTrue(observation.candidate.candidate)
                self.assertTrue(observation.evaluator_invoked)
                self.assertEqual(executor.calls, 1)
                self.assertEqual(observation.evaluation.decision, InterpersonalEventDecision.NONE)

    async def test_current_amas_reply_and_other_users_never_enter_bounded_evidence(self) -> None:
        service, executor = _shadow_service()
        messages: list[ConversationMessage] = []
        for message_id in range(100, 105):
            messages.extend(
                (
                    ConversationMessage(
                        role="user",
                        content=f"user-{message_id}",
                        author_id=20,
                        source_message_id=message_id,
                    ),
                    ConversationMessage(role="assistant", content=f"amas-{message_id}"),
                )
            )
        messages.extend(
            (
                ConversationMessage(
                    role="user",
                    content="other-user-insult",
                    author_id=30,
                    source_message_id=150,
                ),
                ConversationMessage(role="assistant", content="other-user-answer"),
                ConversationMessage(
                    role="user",
                    content="current insult",
                    author_id=20,
                    source_message_id=200,
                ),
                ConversationMessage(
                    role="assistant", content="CURRENT AMAS RESPONSE MUST NOT APPEAR"
                ),
            )
        )

        await service.observe_completed_exchange(
            user_id=20,
            current_user_message="你是不是智障",
            current_source_message_id=200,
            addressing_context=_addressing(TriggerSource.DIRECT_SELF_TEXT_ALIAS),
            messages=tuple(messages),
        )

        assert executor.request is not None
        payload = json.loads(executor.request.user_text)
        self.assertEqual(
            [item["user_message_id"] for item in payload["preceding_exchanges"]],
            ["101", "102", "103", "104"],
        )
        self.assertNotIn("other-user-insult", executor.request.user_text)
        self.assertNotIn("CURRENT AMAS RESPONSE MUST NOT APPEAR", executor.request.user_text)


class ResonanceInterpersonalShadowRuntimeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.identity = DiscordUserIdentity(20, "ExampleUser", "<@20>")
        self.deepseek = _ChatProvider("deepseek")
        self.qwen = _ChatProvider("qwen_vision", supports_images=True)
        self.gpt = _ChatProvider("openai_gpt")

    def _chat_service(
        self,
        observer: _RecordingShadowService | None,
        mutation_service: _RecordingMutationService | None = None,
    ) -> tuple[ChatService, ContextManager]:
        context_manager = ContextManager(max_messages=20)
        root = Path(__file__).resolve().parents[1]
        persona = PersonaSettings(
            enabled=True,
            prompt_path=root / "prompts" / "amas_runtime_prompt_v1.7.md",
            prompt_version="amas-runtime-v1.7",
            creator_user_id=999,
            default_human_resonance=50,
        )
        service = ChatService(
            ProviderRouter(
                deepseek_provider=self.deepseek,
                qwen_vision_provider=self.qwen,
                openai_gpt_provider=self.gpt,
                openai_gpt_enabled=True,
            ),
            PromptBuilder(persona_settings=persona),
            context_manager,
            PromptBudgetManager(
                ContextSettings(20, 12_000, 2_000, 4_000, 6_000, 1_000, 6),
                ConservativeTokenEstimator(),
            ),
            None,
            ContextKeyFactory(ContextScope.CHANNEL),
            ConversationFormatter(),
            resonance_interpersonal_shadow_service=observer,  # type: ignore[arg-type]
            resonance_interpersonal_mutation_service=mutation_service,  # type: ignore[arg-type]
        )
        return service, context_manager

    def _request(
        self,
        service: ChatService,
        *,
        text: str,
        source_message_id: int,
        addressing_context: AddressingContext,
        images: tuple[ImageInput, ...] = (),
        search_override: SearchOverride = SearchOverride.DEFAULT,
        provider_intent: ProviderIntent = ProviderIntent.DEFAULT,
        identity: IdentityType = IdentityType.HUMAN,
    ) -> ChatRequest:
        return ChatRequest(
            conversation_key=service.context_key_factory.create(
                guild_id=10,
                channel_id=11,
                identity=self.identity,
            ),
            user_identity=self.identity,
            raw_user_message=text,
            source_message_id=source_message_id,
            images=images,
            search_override=search_override,
            provider_intent=provider_intent,
            trusted_runtime_context=_runtime_context(identity=identity),
            addressing_context=addressing_context,
        )

    async def test_disabled_runtime_has_no_interpersonal_evaluator_work_or_behavior_change(self) -> None:
        service, _ = self._chat_service(None)

        result = await service.chat(
            self._request(
                service,
                text="你是不是智障",
                source_message_id=200,
                addressing_context=_addressing(TriggerSource.DIRECT_SELF_TEXT_ALIAS),
            )
        )

        self.assertEqual(result.response_text, "answer")
        self.assertEqual(self.deepseek.calls, 1)

    async def test_shadow_runtime_observes_completed_direct_insult_without_response_effect(self) -> None:
        shadow, executor = _shadow_service()
        observer = _RecordingShadowService(shadow)
        service, _ = self._chat_service(observer)

        result = await service.chat(
            self._request(
                service,
                text="你是不是智障，這都不會",
                source_message_id=200,
                addressing_context=_addressing(TriggerSource.DIRECT_SELF_TEXT_ALIAS),
            )
        )

        self.assertEqual(result.response_text, "answer")
        self.assertEqual(executor.calls, 1)
        self.assertEqual(len(observer.observations), 1)
        self.assertEqual(
            observer.observations[0].evaluation.decision,
            InterpersonalEventDecision.DIRECT_TARGETED_INSULT,
        )
        assert executor.request is not None
        self.assertNotIn("answer", executor.request.user_text)

    async def test_shadow_runtime_routes_direct_insult_to_b3b_bridge_without_response_effect(self) -> None:
        shadow, executor = _shadow_service()
        observer = _RecordingShadowService(shadow)
        mutation_service = _RecordingMutationService()
        service, _ = self._chat_service(observer, mutation_service)

        result = await service.chat(
            self._request(
                service,
                text="你是不是智障，這都不會",
                source_message_id=200,
                addressing_context=_addressing(TriggerSource.DIRECT_SELF_TEXT_ALIAS),
            )
        )

        self.assertEqual(result.response_text, "answer")
        self.assertEqual(executor.calls, 1)
        self.assertEqual(len(mutation_service.calls), 1)
        routed = mutation_service.calls[0]
        self.assertEqual(
            (routed["guild_id"], routed["user_id"], routed["source_message_id"]),
            (10, 20, 200),
        )
        observation = routed["observation"]
        assert isinstance(observation, InterpersonalShadowObservation)
        self.assertEqual(
            observation.evaluation.decision,
            InterpersonalEventDecision.DIRECT_TARGETED_INSULT,
        )

    async def test_b3b_runtime_routes_shadow_result_through_policy_application_once(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            repository = SQLiteResonanceRepository(
                Path(temporary_directory) / "persona.sqlite3"
            )
            repository.initialize()
            try:
                policy_settings = ResonancePolicySettings(
                    enabled=True,
                    mode="apply",
                    positive_daily_cap=1,
                    negative_daily_cap=8,
                    positive_cooldown_seconds=259_200,
                    negative_cooldown_seconds=3_600,
                )
                mutation_service = ResonanceInterpersonalMutationService(
                    settings=ResonanceInterpersonalMutationSettings(enabled=True),
                    application_service=ResonancePolicyApplicationService(
                        creator_user_id="999",
                        default_human_resonance=50,
                        settings=policy_settings,
                        policy_engine=ResonancePolicyEngine(policy_settings),
                        repository=repository,
                    ),
                )
                shadow, evaluator = _shadow_service()
                observer = _RecordingShadowService(shadow)
                service, _ = self._chat_service(observer, mutation_service)  # type: ignore[arg-type]

                result = await service.chat(
                    self._request(
                        service,
                        text="你是不是智障，這都不會",
                        source_message_id=200,
                        addressing_context=_addressing(
                            TriggerSource.DIRECT_SELF_TEXT_ALIAS
                        ),
                    )
                )

                self.assertEqual(result.response_text, "answer")
                self.assertEqual(evaluator.calls, 1)
                profile = repository.get_profile("10", "20")
                assert profile is not None
                self.assertEqual(profile.resonance_value, 48)
                policy_events = tuple(
                    event
                    for event in repository.list_events(
                        guild_id="10", user_id="20", limit=20
                    )
                    if event.operation is ResonanceOperation.POLICY_ADJUSTMENT
                )
                self.assertEqual(len(policy_events), 1)
                self.assertEqual(
                    policy_events[0].new_value - policy_events[0].previous_value,
                    -2,
                )
            finally:
                repository.close()

    async def test_shadow_runtime_normal_message_records_no_candidate_without_provider_call(self) -> None:
        shadow, executor = _shadow_service()
        observer = _RecordingShadowService(shadow)
        service, _ = self._chat_service(observer)

        result = await service.chat(
            self._request(
                service,
                text="今天好累",
                source_message_id=200,
                addressing_context=_addressing(TriggerSource.DIRECT_SELF_TEXT_ALIAS),
            )
        )

        self.assertEqual(result.response_text, "answer")
        self.assertEqual(executor.calls, 0)
        self.assertEqual(len(observer.observations), 1)
        self.assertFalse(observer.observations[0].candidate.candidate)

    async def test_shadow_runtime_skips_non_human_identity(self) -> None:
        shadow, executor = _shadow_service()
        observer = _RecordingShadowService(shadow)
        service, _ = self._chat_service(observer)

        result = await service.chat(
            self._request(
                service,
                text="你是不是智障",
                source_message_id=200,
                addressing_context=_addressing(TriggerSource.DIRECT_SELF_TEXT_ALIAS),
                identity=IdentityType.CREATOR,
            )
        )

        self.assertEqual(result.response_text, "answer")
        self.assertEqual(executor.calls, 0)
        self.assertEqual(observer.observations, [])

    async def test_initial_contract_excludes_image_search_and_premium_routes(self) -> None:
        shadow, executor = _shadow_service()
        observer = _RecordingShadowService(shadow)
        service, _ = self._chat_service(observer)
        image = ImageInput(
            filename="fixture.jpg",
            media_type="image/jpeg",
            data=b"jpeg",
            source_message_id=201,
            source_author_id=20,
            source_attachment_id=1,
        )

        await service.chat(
            self._request(
                service,
                text="你是不是智障",
                source_message_id=201,
                addressing_context=_addressing(TriggerSource.DIRECT_SELF_TEXT_ALIAS),
                images=(image,),
            )
        )
        await service.chat(
            self._request(
                service,
                text="你是不是智障",
                source_message_id=202,
                addressing_context=_addressing(TriggerSource.DIRECT_SELF_TEXT_ALIAS),
                search_override=SearchOverride.FORCE_SEARCH,
            )
        )
        await service.chat(
            self._request(
                service,
                text="你是不是智障",
                source_message_id=203,
                addressing_context=_addressing(TriggerSource.DIRECT_SELF_TEXT_ALIAS),
                provider_intent=ProviderIntent.PREMIUM_GPT,
            )
        )

        self.assertEqual(executor.calls, 0)
        self.assertEqual(observer.observations, [])


if __name__ == "__main__":
    unittest.main()
