"""Proof that SC1-8B2 classifier infrastructure has no mutation reachability."""

from __future__ import annotations

from datetime import UTC, datetime
import inspect
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from services.addressing import (
    AddressingContext,
    AddressingParticipant,
    DiscordActorType,
    TriggerSource,
)
from services.persona.file_resonance_freeze_repository import (
    FileResonanceFreezeStateRepository,
)
from services.persona.resonance_freeze_service import ResonanceFreezeService
from services.persona.resonance_interpersonal_candidate import (
    InterpersonalCandidateDetector,
    InterpersonalCandidateInput,
)
from services.persona.resonance_interpersonal_evaluator import (
    ResonanceInterpersonalEventEvaluator,
)
from services.persona.resonance_interpersonal_models import (
    InterpersonalEvaluationInput,
)
from services.persona.resonance_interpersonal_shadow import (
    ResonanceInterpersonalShadowService,
)
from services.persona.sqlite_resonance_repository import SQLiteResonanceRepository
from services.llm.base import ConversationMessage
from services.transient_context import ReplyAuthorType, ReplyContext
from services.usage.models import LLMResult, ProviderUsage


class _Executor:
    async def generate(self, _request):  # type: ignore[no-untyped-def]
        return LLMResult(
            text='{"decision":"DIRECT_TARGETED_INSULT","confidence":0.99}',
            provider_name="deepseek",
            model_name="deepseek-v4-flash",
            usage=ProviderUsage(
                provider_name="deepseek",
                model_name="deepseek-v4-flash",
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


class InterpersonalNoMutationTests(unittest.IsolatedAsyncioTestCase):
    async def test_detector_and_evaluator_cannot_reach_persisted_resonance_or_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            repository = SQLiteResonanceRepository(directory / "persona.sqlite3")
            repository.initialize()
            try:
                profile = repository.get_or_create_human_profile("10", "20", 50)
                events = repository.list_events(guild_id="10", user_id="20", limit=10)
                freeze = ResonanceFreezeService(
                    FileResonanceFreezeStateRepository(
                        directory / "resonance_freeze_state.json"
                    )
                )
                freeze.freeze(
                    actor_user_id="999",
                    changed_at_utc=datetime(2026, 8, 27, tzinfo=UTC),
                )
                freeze_state = freeze.get_state()
                self.assertTrue(freeze_state.resonance_frozen)

                detector = InterpersonalCandidateDetector(("AMaS", "AMI"))
                candidate = detector.detect(
                    InterpersonalCandidateInput(
                        current_user_message="AMaS you are useless",
                        current_source_message_id="100",
                    )
                )
                self.assertTrue(candidate.candidate)

                with (
                    patch.object(
                        SQLiteResonanceRepository,
                        "set_human_resonance",
                        side_effect=AssertionError("manual mutation reached"),
                    ) as manual_mutation,
                    patch.object(
                        SQLiteResonanceRepository,
                        "apply_policy_signal",
                        side_effect=AssertionError("policy mutation reached"),
                    ) as policy_mutation,
                    patch.object(
                        FileResonanceFreezeStateRepository,
                        "save",
                        side_effect=AssertionError("freeze mutation reached"),
                    ) as freeze_mutation,
                ):
                    run = await ResonanceInterpersonalEventEvaluator(_Executor()).evaluate(
                        evaluation_input=InterpersonalEvaluationInput(
                            user_id="20",
                            current_user_message="AMaS you are useless",
                            current_source_message_id="100",
                            direct_amas_reference=True,
                            reply_to_amas=False,
                        )
                    )

                self.assertEqual(run.result.decision.value, "DIRECT_TARGETED_INSULT")
                manual_mutation.assert_not_called()
                policy_mutation.assert_not_called()
                freeze_mutation.assert_not_called()
                self.assertEqual(repository.get_profile("10", "20"), profile)
                self.assertEqual(
                    repository.list_events(guild_id="10", user_id="20", limit=10),
                    events,
                )
                self.assertEqual(freeze.get_state(), freeze_state)
            finally:
                repository.close()

    async def test_shadow_runtime_result_cannot_change_profile_events_freeze_or_manual_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            repository = SQLiteResonanceRepository(directory / "persona.sqlite3")
            repository.initialize()
            try:
                profile = repository.get_or_create_human_profile("10", "20", 50)
                events = repository.list_events(guild_id="10", user_id="20", limit=10)
                freeze = ResonanceFreezeService(
                    FileResonanceFreezeStateRepository(
                        directory / "resonance_freeze_state.json"
                    )
                )
                freeze.freeze(
                    actor_user_id="999",
                    changed_at_utc=datetime(2026, 8, 27, tzinfo=UTC),
                )
                freeze_state = freeze.get_state()
                self.assertTrue(freeze_state.resonance_frozen)
                self_bot = AddressingParticipant(999, "AMaS", DiscordActorType.BOT_SELF)
                addressing = AddressingContext(
                    requester=AddressingParticipant(20, "ExampleUser", DiscordActorType.HUMAN),
                    self_bot=self_bot,
                    trigger_sources=(TriggerSource.REPLY_TO_SELF,),
                    self_addressed=True,
                    reply_target=ReplyContext(
                        message_id=90,
                        author_id=999,
                        author_display_name="AMaS",
                        author_type=ReplyAuthorType.BOT_SELF,
                        content="Please keep this civil.",
                    ),
                )
                shadow = ResonanceInterpersonalShadowService(
                    candidate_detector=InterpersonalCandidateDetector(("AMaS", "AMI")),
                    evaluator=ResonanceInterpersonalEventEvaluator(_Executor()),
                )

                with (
                    patch.object(
                        SQLiteResonanceRepository,
                        "set_human_resonance",
                        side_effect=AssertionError("manual mutation reached"),
                    ) as manual_mutation,
                    patch.object(
                        SQLiteResonanceRepository,
                        "apply_policy_signal",
                        side_effect=AssertionError("policy mutation reached"),
                    ) as policy_mutation,
                    patch.object(
                        FileResonanceFreezeStateRepository,
                        "save",
                        side_effect=AssertionError("freeze mutation reached"),
                    ) as freeze_mutation,
                ):
                    observation = await shadow.observe_completed_exchange(
                        user_id=20,
                        current_user_message="你是不是智障",
                        current_source_message_id=100,
                        addressing_context=addressing,
                        messages=(
                            ConversationMessage(
                                role="user",
                                content="previous question",
                                author_id=20,
                                source_message_id=99,
                            ),
                            ConversationMessage(
                                role="assistant", content="previous AMaS answer"
                            ),
                            ConversationMessage(
                                role="user",
                                content="你是不是智障",
                                author_id=20,
                                source_message_id=100,
                            ),
                            ConversationMessage(
                                role="assistant", content="current AMaS response"
                            ),
                        ),
                    )

                self.assertEqual(observation.evaluation.decision.value, "DIRECT_TARGETED_INSULT")
                manual_mutation.assert_not_called()
                policy_mutation.assert_not_called()
                freeze_mutation.assert_not_called()
                self.assertEqual(repository.get_profile("10", "20"), profile)
                self.assertEqual(
                    repository.list_events(guild_id="10", user_id="20", limit=10),
                    events,
                )
                self.assertEqual(freeze.get_state(), freeze_state)
            finally:
                repository.close()

    def test_production_modules_have_no_mutation_dependencies_or_outputs(self) -> None:
        import services.persona.resonance_interpersonal_candidate as candidate_module
        import services.persona.resonance_interpersonal_evaluator as evaluator_module
        import services.persona.resonance_interpersonal_models as models_module
        import services.persona.resonance_interpersonal_shadow as shadow_module

        source = "\n".join(
            inspect.getsource(module)
            for module in (
                candidate_module,
                evaluator_module,
                models_module,
                shadow_module,
            )
        )
        for forbidden in (
            "ResonancePolicyApplicationService",
            "SQLiteResonanceRepository",
            "apply_policy_signal",
            "set_human_resonance",
            "resonance_profiles",
            "resonance_events",
            "ResonanceFreezeService",
        ):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, source)

        result_fields = tuple(
            models_module.InterpersonalEventEvaluationResult.__dataclass_fields__
        )
        self.assertEqual(
            result_fields,
            ("decision", "confidence", "source_message_id"),
        )
        candidate_fields = tuple(
            candidate_module.InterpersonalCandidateResult.__dataclass_fields__
        )
        self.assertEqual(
            candidate_fields,
            (
                "candidate",
                "reason",
                "direct_amas_reference",
                "reply_to_amas",
                "source_message_id",
            ),
        )
        self.assertTrue(
            all(
                isinstance(decision.value, str)
                for decision in models_module.InterpersonalEventDecision
            )
        )
