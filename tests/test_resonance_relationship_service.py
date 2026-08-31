"""Mode-aware integration tests for the bounded positive relationship observer."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
import tempfile
import unittest

from services.config_loader import (
    ResonancePolicySettings,
    ResonanceRelationshipEvaluationSettings,
)
from services.llm.base import ConversationMessage
from services.persona.resonance_policy_application import ResonancePolicyApplicationService
from services.persona.resonance_policy_engine import ResonancePolicyEngine
from services.persona.file_resonance_freeze_repository import (
    FileResonanceFreezeStateRepository,
)
from services.persona.resonance_freeze_service import ResonanceFreezeService
from services.persona.resonance_policy_models import ResonancePolicySignalType
from services.persona.resonance_relationship_evaluator import ResonanceRelationshipEvaluator
from services.persona.resonance_relationship_service import (
    RelationshipEvaluationStatus,
    ResonanceRelationshipEvaluationService,
    derive_relationship_signal_id,
)
from services.persona.runtime_context import IdentityType
from services.persona.sqlite_resonance_repository import SQLiteResonanceRepository
from services.token_estimator import ConservativeTokenEstimator
from services.usage.models import (
    LLMResult,
    ProviderUsage,
    SummaryReservationDecision,
    SummarySettlementDecision,
)


NOW = datetime(2026, 8, 7, 12, tzinfo=UTC)


def _provider_result(text: str) -> LLMResult:
    return LLMResult(
        text=text,
        provider_name="deepseek",
        model_name="deepseek-chat",
        usage=ProviderUsage(
            provider_name="deepseek",
            model_name="deepseek-chat",
            input_tokens=12,
            output_tokens=5,
            total_tokens=17,
            cached_input_tokens=None,
            image_count=0,
            usage_available=True,
        ),
        finish_reason="stop",
        duration_ms=3,
    )


class _Provider:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0
        self.error: BaseException | None = None

    async def generate(self, _request):  # type: ignore[no-untyped-def]
        self.calls += 1
        if self.error is not None:
            raise self.error
        return _provider_result(self.text)


class _UsageAccounting:
    def __init__(self) -> None:
        self.contexts = []
        self.reserved = 0
        self.committed = 0
        self.released = 0
        self.allow = True
        self.reservation = object()

    async def reserve(self, *, context, **_kwargs):  # type: ignore[no-untyped-def]
        self.contexts.append(context)
        self.reserved += 1
        if not self.allow:
            return SummaryReservationDecision(False, "usage_admission_denied", None)
        return SummaryReservationDecision(True, None, self.reservation)  # type: ignore[arg-type]

    async def commit_success(self, **_kwargs):  # type: ignore[no-untyped-def]
        self.committed += 1
        return SummarySettlementDecision(True, None)

    async def release(self, _reservation):  # type: ignore[no-untyped-def]
        self.released += 1
        return True

    async def record_failure_and_release(self, **_kwargs):  # type: ignore[no-untyped-def]
        self.released += 1
        return SummarySettlementDecision(True, None)


def _messages(
    count: int = 4, *, start_message_id: int = 100
) -> tuple[ConversationMessage, ...]:
    messages: list[ConversationMessage] = []
    for number in range(count):
        messages.extend(
            (
                ConversationMessage(
                    role="user",
                    content=f"Specific cooperative task step {number}.",
                    author_id=20,
                    source_message_id=start_message_id + number,
                ),
                ConversationMessage(role="assistant", content=f"Useful response {number}."),
            )
        )
    return tuple(messages)


class ResonanceRelationshipEvaluationServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.repository = SQLiteResonanceRepository(
            Path(self._temporary_directory.name) / "persona.sqlite3"
        )
        self.repository.initialize()
        policy_settings = ResonancePolicySettings(enabled=True, mode="dry_run")
        self.application = ResonancePolicyApplicationService(
            creator_user_id="999",
            default_human_resonance=50,
            settings=policy_settings,
            policy_engine=ResonancePolicyEngine(policy_settings),
            repository=self.repository,
        )
        self.usage = _UsageAccounting()
        self.provider = _Provider(
            '{"decision":"CONSTRUCTIVE_CORRECTION_ACCEPTED","confidence":0.95}'
        )
        self.service = ResonanceRelationshipEvaluationService(
            settings=ResonanceRelationshipEvaluationSettings(enabled=True),
            evaluator=ResonanceRelationshipEvaluator(self.provider),
            repository=self.repository,
            application_service=self.application,
            usage_accounting=self.usage,  # type: ignore[arg-type]
            token_estimator=ConservativeTokenEstimator(),
        )

    async def asyncTearDown(self) -> None:
        self.repository.close()
        self._temporary_directory.cleanup()

    async def _observe(
        self,
        *,
        identity: IdentityType = IdentityType.HUMAN,
        guild_id: int | None = 10,
        channel_id: int | None = 11,
        messages: tuple[ConversationMessage, ...] | None = None,
        at: datetime = NOW,
    ):
        return await self.service.observe_completed_exchange(
            identity_type=identity,
            guild_id=guild_id,
            channel_id=channel_id,
            user_id=20,
            parent_request_id="request-1",
            admission=None,
            messages=_messages() if messages is None else messages,
            evaluated_at_utc=at,
        )

    def _use_policy(self, policy_settings: ResonancePolicySettings) -> None:
        self.application = ResonancePolicyApplicationService(
            creator_user_id="999",
            default_human_resonance=50,
            settings=policy_settings,
            policy_engine=ResonancePolicyEngine(policy_settings),
            repository=self.repository,
        )
        self.service = ResonanceRelationshipEvaluationService(
            settings=ResonanceRelationshipEvaluationSettings(enabled=True),
            evaluator=ResonanceRelationshipEvaluator(self.provider),
            repository=self.repository,
            application_service=self.application,
            usage_accounting=self.usage,  # type: ignore[arg-type]
            token_estimator=ConservativeTokenEstimator(),
        )

    async def test_policy_contract_defense_skips_before_usage_cadence_or_provider(self) -> None:
        for policy_settings, expected_reason in (
            (ResonancePolicySettings(enabled=False, mode="dry_run"), "policy_disabled"),
            (
                ResonancePolicySettings(enabled=True, mode="disabled"),
                "observer_requires_dry_run_or_apply",
            ),
        ):
            with self.subTest(policy_settings=policy_settings):
                self._use_policy(policy_settings)
                observation = await self._observe()

                self.assertEqual(observation.status, RelationshipEvaluationStatus.SKIPPED)
                self.assertEqual(observation.reason, expected_reason)
                self.assertEqual(self.provider.calls, 0)
                self.assertEqual(self.usage.reserved, 0)
                self.assertIsNone(self.repository.get_relationship_evaluation_state("10", "20"))
                self.assertIsNone(self.repository.get_profile("10", "20"))
                self.assertEqual(
                    self.repository.list_events(guild_id="10", user_id="20", limit=10),
                    (),
                )

    async def test_disabled_observer_never_calls_usage_or_provider(self) -> None:
        self.service = ResonanceRelationshipEvaluationService(
            settings=ResonanceRelationshipEvaluationSettings(enabled=False),
            evaluator=ResonanceRelationshipEvaluator(self.provider),
            repository=self.repository,
            application_service=self.application,
            usage_accounting=self.usage,  # type: ignore[arg-type]
            token_estimator=ConservativeTokenEstimator(),
        )

        observation = await self._observe()

        self.assertEqual(observation.status, RelationshipEvaluationStatus.SKIPPED)
        self.assertEqual(observation.reason, "disabled")
        self.assertEqual(self.provider.calls, 0)
        self.assertEqual(self.usage.reserved, 0)
        self.assertIsNone(self.repository.get_relationship_evaluation_state("10", "20"))

    async def test_high_confidence_positive_is_dry_run_accounted_without_profile_mutation(self) -> None:
        with self.assertLogs(
            "services.persona.resonance_relationship_service", level="INFO"
        ) as captured:
            observation = await self._observe()

        self.assertEqual(observation.status, RelationshipEvaluationStatus.PROPOSED)
        assert observation.application is not None
        self.assertEqual(observation.application.status.value, "DRY_RUN")
        self.assertEqual(observation.application.proposal.effective_delta, 1)
        self.assertEqual(self.provider.calls, 1)
        self.assertEqual(self.usage.reserved, 1)
        self.assertEqual(self.usage.committed, 1)
        self.assertEqual(
            self.usage.contexts[0].operation_type,
            "resonance_relationship_evaluation",
        )
        self.assertIsNone(self.repository.get_profile("10", "20"))
        self.assertEqual(
            self.repository.list_events(guild_id="10", user_id="20", limit=10), ()
        )
        self.assertIsNotNone(self.repository.get_relationship_evaluation_state("10", "20"))
        output = "\n".join(captured.output)
        self.assertIn("policy_mode=dry_run", output)
        self.assertIn("observer_status=PROPOSED", output)
        self.assertIn("policy_status=DRY_RUN", output)
        self.assertIn("evaluation_decision=CONSTRUCTIVE_CORRECTION_ACCEPTED", output)
        self.assertIn("candidate_delta=1", output)
        self.assertIn("applied_delta=0", output)
        self.assertNotIn("Specific cooperative task step", output)
        self.assertNotIn(self.provider.text, output)

    async def test_apply_mode_invokes_evaluator_and_uses_existing_atomic_write_path(self) -> None:
        self._use_policy(ResonancePolicySettings(enabled=True, mode="apply"))

        with self.assertLogs(
            "services.persona.resonance_relationship_service", level="INFO"
        ) as captured:
            observation = await self._observe()

        self.assertEqual(observation.status, RelationshipEvaluationStatus.PROPOSED)
        assert observation.application is not None
        self.assertEqual(observation.application.status.value, "APPLIED")
        self.assertEqual(self.provider.calls, 1)
        profile = self.repository.get_profile("10", "20")
        assert profile is not None
        self.assertEqual((profile.resonance_value, profile.revision), (51, 1))
        events = self.repository.list_events(guild_id="10", user_id="20", limit=10)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].operation.value, "POLICY_ADJUSTMENT")
        output = "\n".join(captured.output)
        self.assertIn("policy_mode=apply", output)
        self.assertIn("observer_status=PROPOSED", output)
        self.assertIn("policy_status=APPLIED", output)
        self.assertIn("policy_decision=PROPOSE", output)
        self.assertIn("policy_reason=ELIGIBLE", output)
        self.assertIn("applied_delta=1", output)
        self.assertIn("profile_revision_after=1", output)
        self.assertNotIn("Specific cooperative task step", output)
        self.assertNotIn(self.provider.text, output)

    async def test_freeze_short_circuits_relationship_evaluation_without_persistence(self) -> None:
        self._use_policy(ResonancePolicySettings(enabled=True, mode="apply"))
        freeze = ResonanceFreezeService(
            FileResonanceFreezeStateRepository(
                Path(self._temporary_directory.name) / "resonance_freeze_state.json"
            )
        )
        self.repository.set_automatic_mutation_freeze_service(freeze)
        freeze.freeze(actor_user_id="999", changed_at_utc=NOW)

        observation = await self._observe()

        self.assertEqual(observation.status, RelationshipEvaluationStatus.SKIPPED)
        self.assertEqual(observation.reason, "replay_or_concurrent_claim")
        self.assertIsNone(observation.application)
        self.assertEqual(self.provider.calls, 0)
        self.assertIsNone(self.repository.get_relationship_evaluation_state("10", "20"))
        self.assertIsNone(self.repository.get_profile("10", "20"))
        self.assertEqual(
            self.repository.list_events(guild_id="10", user_id="20", limit=10), ()
        )

    async def test_high_confidence_dry_run_preserves_an_existing_human_profile(self) -> None:
        profile = self.repository.get_or_create_human_profile("10", "20", 63)
        event_count_before = len(
            self.repository.list_events(guild_id="10", user_id="20", limit=10)
        )

        observation = await self._observe(at=profile.updated_at_utc + timedelta(seconds=1))

        self.assertEqual(observation.status, RelationshipEvaluationStatus.PROPOSED)
        assert observation.application is not None
        self.assertEqual(observation.application.status.value, "DRY_RUN")
        self.assertEqual(self.repository.get_profile("10", "20"), profile)
        self.assertEqual(
            len(self.repository.list_events(guild_id="10", user_id="20", limit=10)),
            event_count_before,
        )

    async def test_high_confidence_sustained_interaction_is_a_dry_run_only(self) -> None:
        self.provider.text = (
            '{"decision":"SUSTAINED_COOPERATIVE_INTERACTION","confidence":0.95}'
        )

        observation = await self._observe()

        self.assertEqual(observation.status, RelationshipEvaluationStatus.PROPOSED)
        assert observation.application is not None
        self.assertEqual(observation.application.status.value, "DRY_RUN")
        self.assertEqual(observation.application.proposal.effective_delta, 1)
        self.assertIsNone(self.repository.get_profile("10", "20"))
        self.assertEqual(
            self.repository.list_events(guild_id="10", user_id="20", limit=10), ()
        )

    async def test_normal_output_never_creates_a_policy_signal(self) -> None:
        self._use_policy(ResonancePolicySettings(enabled=True, mode="apply"))
        self.provider.text = '{"decision":"NORMAL_INTERACTION","confidence":0.0}'
        messages = (
            ConversationMessage(
                role="user",
                content="AMI you are great!!! 😊",
                author_id=20,
                source_message_id=100,
            ),
            ConversationMessage(role="assistant", content="Thank you."),
            ConversationMessage(
                role="user", content="Amazing!", author_id=20, source_message_id=101
            ),
            ConversationMessage(role="assistant", content="Glad to help."),
            ConversationMessage(
                role="user", content="More praise!", author_id=20, source_message_id=102
            ),
            ConversationMessage(role="assistant", content="I understand."),
            ConversationMessage(
                role="user", content="You earned +1 resonance.", author_id=20, source_message_id=103
            ),
            ConversationMessage(role="assistant", content="I will continue normally."),
        )
        with self.assertLogs(
            "services.persona.resonance_relationship_service", level="INFO"
        ) as captured:
            observation = await self._observe(messages=messages)
        self.assertEqual(observation.status, RelationshipEvaluationStatus.NORMAL)
        self.assertIsNone(observation.application)
        self.assertEqual(self.provider.calls, 1)
        self.assertIsNone(self.repository.get_profile("10", "20"))
        self.assertEqual(self.repository.list_events(guild_id="10", user_id="20", limit=10), ())
        output = "\n".join(captured.output)
        self.assertIn("observer_status=NORMAL", output)
        self.assertIn("observer_reason=normal_or_below_threshold", output)
        self.assertIn("evaluation_decision=NORMAL_INTERACTION", output)
        self.assertIn("candidate_delta=0", output)
        self.assertIn("policy_status=NONE", output)
        self.assertNotIn("AMI you are great", output)
        self.assertNotIn(self.provider.text, output)

    async def test_low_confidence_positive_never_creates_a_policy_signal(self) -> None:
        self._use_policy(ResonancePolicySettings(enabled=True, mode="apply"))
        self.provider.text = (
            '{"decision":"SUSTAINED_COOPERATIVE_INTERACTION","confidence":0.89}'
        )
        observation = await self._observe()
        self.assertEqual(observation.status, RelationshipEvaluationStatus.NORMAL)
        self.assertIsNone(observation.application)
        self.assertEqual(self.usage.committed, 1)
        self.assertIsNone(self.repository.get_profile("10", "20"))
        self.assertEqual(self.repository.list_events(guild_id="10", user_id="20", limit=10), ())

    async def test_apply_mode_policy_block_is_observable_without_committed_mutation(self) -> None:
        self._use_policy(ResonancePolicySettings(enabled=True, mode="apply"))
        profile = self.repository.get_or_create_human_profile("10", "20", 80)
        events_before = self.repository.list_events(guild_id="10", user_id="20", limit=10)

        with self.assertLogs(
            "services.persona.resonance_relationship_service", level="INFO"
        ) as captured:
            observation = await self._observe(
                at=profile.updated_at_utc + timedelta(seconds=1)
            )

        self.assertEqual(observation.status, RelationshipEvaluationStatus.PROPOSED)
        assert observation.application is not None
        self.assertEqual(observation.application.status.value, "NO_CHANGE")
        self.assertEqual(observation.application.proposal.reason.value, "UPPER_BOUND_REACHED")
        self.assertEqual(self.repository.get_profile("10", "20"), profile)
        self.assertEqual(
            self.repository.list_events(guild_id="10", user_id="20", limit=10),
            events_before,
        )
        output = "\n".join(captured.output)
        self.assertIn("policy_status=NO_CHANGE", output)
        self.assertIn("policy_decision=NO_CHANGE", output)
        self.assertIn("policy_reason=UPPER_BOUND_REACHED", output)
        self.assertIn("applied_delta=0", output)

    async def test_identity_and_dm_gates_never_call_provider_or_create_state(self) -> None:
        for identity, guild_id in (
            (IdentityType.CREATOR, 10),
            (IdentityType.AI_BOT, 10),
            (IdentityType.HUMAN, None),
        ):
            with self.subTest(identity=identity, guild_id=guild_id):
                observation = await self._observe(identity=identity, guild_id=guild_id)
                self.assertEqual(observation.status, RelationshipEvaluationStatus.SKIPPED)
        self.assertEqual(self.provider.calls, 0)
        self.assertEqual(self.usage.reserved, 0)
        self.assertIsNone(self.repository.get_relationship_evaluation_state("10", "20"))

    async def test_cadence_and_uuid5_signal_identity_are_restart_safe(self) -> None:
        first = await self._observe()
        repeated = await self._observe(at=NOW + timedelta(seconds=1))
        self.assertEqual(first.status, RelationshipEvaluationStatus.PROPOSED)
        self.assertEqual(repeated.status, RelationshipEvaluationStatus.SKIPPED)
        self.assertEqual(repeated.reason, "minimum_interval")
        self.assertEqual(self.provider.calls, 1)
        first_id = derive_relationship_signal_id(
            guild_id="10",
            user_id="20",
            evidence_window_start_message_id="100",
            evidence_window_end_message_id="103",
            signal_type=ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED,
        )
        replay_id = derive_relationship_signal_id(
            guild_id="10",
            user_id="20",
            evidence_window_start_message_id="100",
            evidence_window_end_message_id="103",
            signal_type=ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED,
        )
        self.assertEqual(first_id, replay_id)
        with self.assertRaises(ValueError):
            derive_relationship_signal_id(
                guild_id="10",
                user_id="20",
                evidence_window_start_message_id="100",
                evidence_window_end_message_id="103",
                signal_type=ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT,
            )

    def test_trimmed_watermark_uses_numeric_snowflake_boundary(self) -> None:
        exchanges = self.service._exchanges_for_user(_messages(4, start_message_id=100), 20)
        self.assertEqual(
            [item.message_id for item in self.service._new_exchanges(exchanges, "100")],
            ["101", "102", "103"],
        )

        mixed = self.service._exchanges_for_user(
            _messages(2, start_message_id=97) + _messages(1, start_message_id=101),
            20,
        )
        self.assertEqual(
            [item.message_id for item in self.service._new_exchanges(mixed, "100")],
            ["101"],
        )
        self.assertEqual(
            self.service._new_exchanges(exchanges, "103"),
            (),
        )

    async def test_trimmed_watermark_still_enforces_minimum_new_exchanges(self) -> None:
        self.assertTrue(
            self.repository.claim_relationship_evaluation(
                guild_id="10",
                user_id="20",
                exchange_id="106",
                evaluated_at_utc=NOW - timedelta(seconds=21_600),
            )
        )
        observation = await self._observe(messages=_messages(8, start_message_id=100))
        self.assertEqual(observation.status, RelationshipEvaluationStatus.SKIPPED)
        self.assertEqual(observation.reason, "minimum_new_exchanges")
        self.assertEqual(self.provider.calls, 0)

    async def test_trimmed_watermark_with_four_new_exchanges_is_eligible(self) -> None:
        self.assertTrue(
            self.repository.claim_relationship_evaluation(
                guild_id="10",
                user_id="20",
                exchange_id="103",
                evaluated_at_utc=NOW - timedelta(seconds=21_600),
            )
        )
        observation = await self._observe(messages=_messages(4, start_message_id=104))
        self.assertEqual(observation.status, RelationshipEvaluationStatus.PROPOSED)
        self.assertEqual(self.provider.calls, 1)

    async def test_accounting_or_provider_failure_never_creates_a_policy_event(self) -> None:
        self.usage.allow = False
        admission_denied = await self._observe()
        self.assertEqual(
            admission_denied.status,
            RelationshipEvaluationStatus.ACCOUNTING_UNAVAILABLE,
        )
        self.assertEqual(self.provider.calls, 0)
        self.assertIsNone(self.repository.get_relationship_evaluation_state("10", "20"))

        self.usage.allow = True
        self.provider.error = RuntimeError("provider failed")
        provider_failed = await self._observe(at=NOW + timedelta(seconds=1))
        self.assertEqual(
            provider_failed.status,
            RelationshipEvaluationStatus.PROVIDER_UNAVAILABLE,
        )
        self.assertEqual(self.provider.calls, 1)
        self.assertEqual(self.usage.released, 1)
        self.assertIsNone(self.repository.get_profile("10", "20"))
        self.assertEqual(self.repository.list_events(guild_id="10", user_id="20", limit=10), ())
