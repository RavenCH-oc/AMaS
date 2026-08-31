"""Deterministic B3B semantic-to-policy mutation bridge tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
import tempfile
import unittest

from services.config_loader import (
    ResonanceInterpersonalMutationSettings,
    ResonancePolicySettings,
)
from services.persona.file_resonance_freeze_repository import (
    FileResonanceFreezeStateRepository,
)
from services.persona.resonance_freeze_service import ResonanceFreezeService
from services.persona.resonance_interpersonal_candidate import (
    InterpersonalCandidateReason,
    InterpersonalCandidateResult,
)
from services.persona.resonance_interpersonal_models import (
    InterpersonalEventDecision,
    InterpersonalEventEvaluationResult,
)
from services.persona.resonance_interpersonal_mutation import (
    InterpersonalMutationReason,
    ResonanceInterpersonalMutationService,
    derive_interpersonal_signal_id,
)
from services.persona.resonance_interpersonal_shadow import (
    InterpersonalShadowObservation,
    InterpersonalTargetSource,
)
from services.persona.resonance_policy_application import (
    ResonancePolicyApplicationService,
    ResonancePolicyApplicationStatus,
    ResonancePolicyCreatorTargetError,
)
from services.persona.resonance_policy_engine import ResonancePolicyEngine
from services.persona.resonance_policy_models import (
    ResonancePolicyDecisionReason,
    ResonancePolicySignalType,
)
from services.persona.resonance_models import ResonanceAdminReasonCode
from services.persona.sqlite_resonance_repository import SQLiteResonanceRepository


NOW = datetime(2026, 8, 27, 0, 0, tzinfo=UTC)


def _policy_settings(**overrides: object) -> ResonancePolicySettings:
    values: dict[str, object] = {
        "enabled": True,
        "mode": "apply",
        "positive_daily_cap": 1,
        "negative_daily_cap": 8,
        "positive_cooldown_seconds": 259_200,
        "negative_cooldown_seconds": 3_600,
    }
    values.update(overrides)
    return ResonancePolicySettings(**values)  # type: ignore[arg-type]


def _observation(
    decision: InterpersonalEventDecision,
    confidence: float,
    *,
    source_message_id: int,
) -> InterpersonalShadowObservation:
    source = str(source_message_id)
    return InterpersonalShadowObservation(
        candidate=InterpersonalCandidateResult(
            candidate=True,
            reason=InterpersonalCandidateReason.TARGETED_HOSTILE_MARKER,
            direct_amas_reference=True,
            reply_to_amas=False,
            source_message_id=source,
        ),
        target_source=InterpersonalTargetSource.DIRECT_NAME,
        evaluator_invoked=True,
        evaluation=InterpersonalEventEvaluationResult(
            decision=decision,
            confidence=confidence,
            source_message_id=source,
        ),
    )


class ResonanceInterpersonalMutationServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self._directory = Path(self._temporary_directory.name)
        self.repository = SQLiteResonanceRepository(self._directory / "persona.sqlite3")
        self.repository.initialize()

    def tearDown(self) -> None:
        self.repository.close()
        self._temporary_directory.cleanup()

    def _application(
        self, settings: ResonancePolicySettings | None = None
    ) -> ResonancePolicyApplicationService:
        policy_settings = settings or _policy_settings()
        return ResonancePolicyApplicationService(
            creator_user_id="99",
            default_human_resonance=50,
            settings=policy_settings,
            policy_engine=ResonancePolicyEngine(policy_settings),
            repository=self.repository,
        )

    def _service(
        self,
        *,
        enabled: bool = True,
        settings: ResonancePolicySettings | None = None,
    ) -> ResonanceInterpersonalMutationService:
        return ResonanceInterpersonalMutationService(
            settings=ResonanceInterpersonalMutationSettings(enabled=enabled),
            application_service=self._application(settings) if enabled else None,
        )

    def _process(
        self,
        service: ResonanceInterpersonalMutationService,
        *,
        decision: InterpersonalEventDecision,
        confidence: float,
        source_message_id: int,
        evaluated_at_utc: datetime = NOW,
        user_id: int = 20,
        guild_id: int | None = 10,
    ):
        return service.process_shadow_observation(
            guild_id=guild_id,
            user_id=user_id,
            source_message_id=source_message_id,
            observation=_observation(
                decision, confidence, source_message_id=source_message_id
            ),
            occurred_at_utc=evaluated_at_utc,
            evaluated_at_utc=evaluated_at_utc,
        )

    def _event_count(self, *, user_id: int) -> int:
        return len(self.repository.list_events(guild_id="10", user_id=str(user_id), limit=20))

    def test_fixed_semantic_mapping_applies_only_exact_policy_deltas(self) -> None:
        service = self._service()
        cases = (
            (InterpersonalEventDecision.TARGETED_DISRESPECT, 0.80, -1, 49),
            (InterpersonalEventDecision.DIRECT_TARGETED_INSULT, 0.82, -2, 48),
            (InterpersonalEventDecision.SUSTAINED_TARGETED_HOSTILITY, 0.80, -4, 46),
            (InterpersonalEventDecision.REPEATED_BOUNDARY_VIOLATION, 0.80, -4, 46),
            (InterpersonalEventDecision.SEVERE_TARGETED_ABUSE, 0.90, -6, 44),
        )
        for offset, (decision, confidence, delta, expected_value) in enumerate(cases):
            with self.subTest(decision=decision):
                user_id = 20 + offset
                result = self._process(
                    service,
                    decision=decision,
                    confidence=confidence,
                    source_message_id=100 + offset,
                    evaluated_at_utc=NOW + timedelta(hours=offset),
                    user_id=user_id,
                )
                self.assertTrue(result.confidence_gate_passed)
                self.assertTrue(result.mutation_applied)
                self.assertEqual(result.requested_delta, delta)
                self.assertEqual(result.application.status, ResonancePolicyApplicationStatus.APPLIED)
                self.assertEqual(result.application.proposal.effective_delta, delta)
                self.assertEqual(result.application.profile.resonance_value, expected_value)

    def test_none_and_below_threshold_results_remain_observable_without_mutation(self) -> None:
        service = self._service()
        none = self._process(
            service,
            decision=InterpersonalEventDecision.NONE,
            confidence=0.0,
            source_message_id=100,
        )
        direct_low = self._process(
            service,
            decision=InterpersonalEventDecision.DIRECT_TARGETED_INSULT,
            confidence=0.79,
            source_message_id=101,
        )
        severe_low = self._process(
            service,
            decision=InterpersonalEventDecision.SEVERE_TARGETED_ABUSE,
            confidence=0.89,
            source_message_id=102,
        )

        self.assertEqual(none.reason, InterpersonalMutationReason.SEMANTIC_NONE)
        self.assertIsNone(none.confidence_gate_passed)
        for result in (direct_low, severe_low):
            with self.subTest(result=result.decision):
                self.assertEqual(
                    result.reason,
                    InterpersonalMutationReason.BELOW_CONFIDENCE_THRESHOLD,
                )
                self.assertFalse(result.confidence_gate_passed)
                self.assertEqual(result.requested_delta, 0)
                self.assertIsNone(result.application)
                self.assertFalse(result.mutation_applied)
        self.assertIsNone(self.repository.get_profile("10", "20"))
        self.assertEqual(self._event_count(user_id=20), 0)

    def test_direct_targeted_insult_at_point_eight_two_is_exactly_minus_two(self) -> None:
        result = self._process(
            self._service(),
            decision=InterpersonalEventDecision.DIRECT_TARGETED_INSULT,
            confidence=0.82,
            source_message_id=100,
        )

        self.assertEqual(result.signal_type, ResonancePolicySignalType.INTERPERSONAL_DIRECT_TARGETED_INSULT)
        self.assertEqual(result.requested_delta, -2)
        self.assertEqual(result.application.proposal.effective_delta, -2)
        self.assertEqual(result.application.profile.resonance_value, 48)

    def test_disabled_default_gate_preserves_shadow_observability_without_writes(self) -> None:
        result = self._process(
            self._service(enabled=False),
            decision=InterpersonalEventDecision.SEVERE_TARGETED_ABUSE,
            confidence=1.0,
            source_message_id=100,
        )

        self.assertEqual(result.reason, InterpersonalMutationReason.MUTATION_DISABLED)
        self.assertFalse(result.mutation_enabled)
        self.assertFalse(result.mutation_applied)
        self.assertIsNone(result.signal_type)
        self.assertIsNone(self.repository.get_profile("10", "20"))
        self.assertEqual(self._event_count(user_id=20), 0)

    def test_negative_cooldown_has_exact_boundaries_and_daily_cap_is_bounded(self) -> None:
        service = self._service()
        first = self._process(
            service,
            decision=InterpersonalEventDecision.SEVERE_TARGETED_ABUSE,
            confidence=0.90,
            source_message_id=100,
        )
        half_hour = self._process(
            service,
            decision=InterpersonalEventDecision.DIRECT_TARGETED_INSULT,
            confidence=0.82,
            source_message_id=101,
            evaluated_at_utc=NOW + timedelta(minutes=30),
        )
        hour = self._process(
            service,
            decision=InterpersonalEventDecision.DIRECT_TARGETED_INSULT,
            confidence=0.82,
            source_message_id=102,
            evaluated_at_utc=NOW + timedelta(hours=1),
        )
        cap = self._process(
            service,
            decision=InterpersonalEventDecision.TARGETED_DISRESPECT,
            confidence=0.80,
            source_message_id=103,
            evaluated_at_utc=NOW + timedelta(hours=2),
        )

        self.assertEqual(first.application.profile.resonance_value, 44)
        self.assertEqual(half_hour.application.status, ResonancePolicyApplicationStatus.NO_CHANGE)
        self.assertEqual(
            half_hour.policy_reason, ResonancePolicyDecisionReason.NEGATIVE_COOLDOWN
        )
        self.assertEqual(hour.application.status, ResonancePolicyApplicationStatus.APPLIED)
        self.assertEqual(hour.application.profile.resonance_value, 42)
        self.assertEqual(cap.application.status, ResonancePolicyApplicationStatus.NO_CHANGE)
        self.assertEqual(cap.policy_reason, ResonancePolicyDecisionReason.NEGATIVE_DAILY_CAP)
        self.assertEqual(self._event_count(user_id=20), 2)

    def test_negative_daily_cap_partial_and_next_day_sequences_remain_deterministic(self) -> None:
        service = self._service()
        severe = self._process(
            service,
            decision=InterpersonalEventDecision.SEVERE_TARGETED_ABUSE,
            confidence=0.90,
            source_message_id=100,
            user_id=21,
        )
        partial = self._process(
            service,
            decision=InterpersonalEventDecision.SUSTAINED_TARGETED_HOSTILITY,
            confidence=0.80,
            source_message_id=101,
            evaluated_at_utc=NOW + timedelta(hours=1),
            user_id=21,
        )
        self.assertEqual(severe.application.proposal.effective_delta, -6)
        self.assertEqual(partial.application.proposal.requested_delta, -4)
        self.assertEqual(partial.application.proposal.effective_delta, -2)
        self.assertEqual(partial.application.profile.resonance_value, 42)

        four_then_four = self._process(
            service,
            decision=InterpersonalEventDecision.SUSTAINED_TARGETED_HOSTILITY,
            confidence=0.80,
            source_message_id=200,
            user_id=22,
        )
        second_four = self._process(
            service,
            decision=InterpersonalEventDecision.REPEATED_BOUNDARY_VIOLATION,
            confidence=0.80,
            source_message_id=201,
            evaluated_at_utc=NOW + timedelta(hours=1),
            user_id=22,
        )
        self.assertEqual(four_then_four.application.profile.resonance_value, 46)
        self.assertEqual(second_four.application.profile.resonance_value, 42)

        for index in range(4):
            result = self._process(
                service,
                decision=InterpersonalEventDecision.DIRECT_TARGETED_INSULT,
                confidence=0.82,
                source_message_id=300 + index,
                evaluated_at_utc=NOW + timedelta(hours=index),
                user_id=23,
            )
            self.assertEqual(result.application.status, ResonancePolicyApplicationStatus.APPLIED)
        next_day = self._process(
            service,
            decision=InterpersonalEventDecision.DIRECT_TARGETED_INSULT,
            confidence=0.82,
            source_message_id=304,
            evaluated_at_utc=NOW + timedelta(days=1),
            user_id=23,
        )
        self.assertEqual(next_day.application.status, ResonancePolicyApplicationStatus.APPLIED)
        self.assertEqual(next_day.application.profile.resonance_value, 40)

    def test_one_source_message_has_one_replay_protected_signal_identity(self) -> None:
        service = self._service()
        first = self._process(
            service,
            decision=InterpersonalEventDecision.DIRECT_TARGETED_INSULT,
            confidence=0.82,
            source_message_id=100,
        )
        replay = self._process(
            service,
            decision=InterpersonalEventDecision.DIRECT_TARGETED_INSULT,
            confidence=0.99,
            source_message_id=100,
        )

        self.assertEqual(first.application.status, ResonancePolicyApplicationStatus.APPLIED)
        self.assertEqual(replay.application.status, ResonancePolicyApplicationStatus.ALREADY_APPLIED)
        self.assertEqual(self._event_count(user_id=20), 1)
        self.assertEqual(
            derive_interpersonal_signal_id(
                guild_id="10", user_id="20", source_message_id="100"
            ),
            first.application.event.event_id,
        )

    def test_freeze_blocks_bridge_mutation_while_manual_set_remains_available(self) -> None:
        initial_profile = self.repository.get_or_create_human_profile("10", "20", 50)
        events_before_freeze = self._event_count(user_id=20)
        freeze = ResonanceFreezeService(
            FileResonanceFreezeStateRepository(self._directory / "freeze.json")
        )
        self.repository.set_automatic_mutation_freeze_service(freeze)
        frozen_at = datetime.now(UTC)
        freeze.freeze(actor_user_id="99", changed_at_utc=frozen_at)

        blocked = self._process(
            self._service(),
            decision=InterpersonalEventDecision.DIRECT_TARGETED_INSULT,
            confidence=0.82,
            source_message_id=100,
            evaluated_at_utc=frozen_at + timedelta(seconds=1),
        )
        self.assertEqual(blocked.application.status, ResonancePolicyApplicationStatus.FROZEN)
        self.assertFalse(blocked.mutation_applied)
        self.assertEqual(self._event_count(user_id=20), events_before_freeze)

        manual = self.repository.set_human_resonance(
            guild_id="10",
            user_id="20",
            new_value=55,
            expected_revision=initial_profile.revision,
            actor_user_id="99",
            reason_code=ResonanceAdminReasonCode.CREATOR_REVIEW,
        )
        self.assertEqual(
            (manual.profile.resonance_value, manual.profile.revision),
            (55, initial_profile.revision + 1),
        )

    def test_creator_is_not_an_interpersonal_mutation_target(self) -> None:
        with self.assertRaises(ResonancePolicyCreatorTargetError):
            self._process(
                self._service(),
                decision=InterpersonalEventDecision.DIRECT_TARGETED_INSULT,
                confidence=0.82,
                source_message_id=100,
                user_id=99,
            )
        self.assertIsNone(self.repository.get_profile("10", "99"))


if __name__ == "__main__":
    unittest.main()
