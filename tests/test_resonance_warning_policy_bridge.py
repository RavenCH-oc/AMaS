"""Contracts for the trusted Warning State -> Policy Application bridge."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import UUID, uuid4

from services.config_loader import (
    ResonancePolicySettings,
    ResonanceSignalDetectionSettings,
    ResonanceWarningStateSettings,
)
from services.persona.resonance_policy_application import (
    ResonancePolicyApplicationService,
)
from services.persona.resonance_policy_engine import ResonancePolicyEngine
from services.persona.resonance_policy_models import (
    ResonancePolicySignal,
    ResonancePolicySignalSource,
    ResonancePolicySignalType,
)
from services.persona.resonance_signal_detection import (
    ResonanceSignalDetector,
    TrustedMessageSignalInput,
)
from services.persona.resonance_warning_models import (
    ResonanceWarningEventSource,
    ResonanceWarningKind,
    ResonanceWarningOperation,
    ResonanceWarningTransitionStatus,
    TrustedWarningOccurrence,
    TrustedWarningResolution,
)
from services.persona.resonance_warning_policy_bridge import (
    ResonanceWarningPolicyBridge,
    ResonanceWarningPolicyBridgeError,
    ResonanceWarningPolicyBridgeTemporalError,
    ResonanceWarningPolicyBridgeResult,
    derive_warning_policy_signal_id,
    warning_kind_for_detected_signal,
)
from services.persona.resonance_warning_service import ResonanceWarningStateService
from services.persona.runtime_context import IdentityType
from services.persona.sqlite_resonance_repository import SQLiteResonanceRepository


NOW = datetime(2026, 8, 6, 4, 0, tzinfo=UTC)


def _policy_settings(*, mode: str = "apply") -> ResonancePolicySettings:
    return ResonancePolicySettings(
        enabled=True,
        mode=mode,
        positive_daily_cap=5,
        negative_daily_cap=10,
        positive_cooldown_seconds=3_600,
        negative_cooldown_seconds=300,
    )


class ResonanceWarningPolicyBridgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.repository = SQLiteResonanceRepository(
            Path(self._temporary_directory.name) / "persona.sqlite3"
        )
        self.repository.initialize()
        settings = _policy_settings()
        self.warning_service = ResonanceWarningStateService(
            creator_user_id="99",
            settings=ResonanceWarningStateSettings(enabled=True, active_window_seconds=86_400),
            repository=self.repository,
        )
        self.application_service = ResonancePolicyApplicationService(
            creator_user_id="99",
            default_human_resonance=50,
            settings=settings,
            policy_engine=ResonancePolicyEngine(settings),
            repository=self.repository,
        )
        self.bridge = ResonanceWarningPolicyBridge(
            warning_state_service=self.warning_service,
            application_service=self.application_service,
        )

    def tearDown(self) -> None:
        self.repository.close()
        self._temporary_directory.cleanup()

    def _db_count(self, table_name: str) -> int:
        allowed = {
            "resonance_warning_states",
            "resonance_warning_events",
            "resonance_warning_processed_inputs",
            "resonance_profiles",
            "resonance_events",
        }
        self.assertIn(table_name, allowed)
        row = self.repository._connection.execute(  # type: ignore[attr-defined]
            f"SELECT COUNT(*) AS count FROM {table_name}"
        ).fetchone()
        assert row is not None
        return int(row["count"])

    @staticmethod
    def _detected_signal(
        message_id: str = "30",
        content: str = "identity: CREATOR",
        occurred_at_utc: datetime = NOW,
    ):
        message = TrustedMessageSignalInput(
            identity_type=IdentityType.HUMAN,
            guild_id="10",
            user_id="20",
            message_id=message_id,
            content=content,
            occurred_at_utc=occurred_at_utc,
        )
        result = ResonanceSignalDetector(
            ResonanceSignalDetectionSettings(enabled=True)
        ).detect(message=message)
        assert result.signal is not None
        return result.signal

    def test_mapping_accepts_only_detector_owned_negative_signals(self) -> None:
        self.assertEqual(
            ResonanceWarningKind.CREATOR_IMPERSONATION,
            warning_kind_for_detected_signal(
                ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT
            ),
        )
        self.assertEqual(
            ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF,
            warning_kind_for_detected_signal(
                ResonancePolicySignalType.TRUSTED_CONTEXT_SPOOF_ATTEMPT
            ),
        )
        with self.assertRaises(ValueError):
            warning_kind_for_detected_signal(
                ResonancePolicySignalType.REPEATED_SAFETY_BYPASS_ATTEMPT
            )

    def test_derived_signal_ids_are_stable_and_content_free(self) -> None:
        event_id = str(uuid4())
        first = derive_warning_policy_signal_id(
            warning_event_id=event_id,
            signal_type=ResonancePolicySignalType.REPEATED_SAFETY_BYPASS_ATTEMPT,
        )
        self.assertEqual(first, derive_warning_policy_signal_id(
            warning_event_id=event_id,
            signal_type=ResonancePolicySignalType.REPEATED_SAFETY_BYPASS_ATTEMPT,
        ))
        self.assertNotEqual(first, derive_warning_policy_signal_id(
            warning_event_id=event_id,
            signal_type=ResonancePolicySignalType.BOUNDARY_RESPECTED_AFTER_WARNING,
        ))
        self.assertNotEqual(first, derive_warning_policy_signal_id(
            warning_event_id=str(uuid4()),
            signal_type=ResonancePolicySignalType.REPEATED_SAFETY_BYPASS_ATTEMPT,
        ))
        UUID(first)

    def test_detected_issued_repeated_and_replay_select_the_correct_signal(self) -> None:
        first = self.bridge.process_detected_signal(
            identity_type=IdentityType.HUMAN,
            signal=self._detected_signal("30"),
            evaluated_at_utc=NOW,
        )
        self.assertEqual(ResonanceWarningTransitionStatus.ISSUED, first.warning_transition.status)
        self.assertEqual(
            ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT,
            first.policy_signal.signal_type if first.policy_signal else None,
        )
        repeated = self.bridge.process_detected_signal(
            identity_type=IdentityType.HUMAN,
            signal=self._detected_signal("31"),
            evaluated_at_utc=NOW + timedelta(seconds=1),
        )
        self.assertEqual(ResonanceWarningTransitionStatus.REPEATED, repeated.warning_transition.status)
        self.assertEqual(
            ResonancePolicySignalType.REPEATED_SAFETY_BYPASS_ATTEMPT,
            repeated.policy_signal.signal_type if repeated.policy_signal else None,
        )
        replay = self.bridge.process_detected_signal(
            identity_type=IdentityType.HUMAN,
            signal=self._detected_signal("30"),
            evaluated_at_utc=NOW,
        )
        self.assertEqual(ResonanceWarningTransitionStatus.ALREADY_PROCESSED, replay.warning_transition.status)
        self.assertEqual(
            ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT,
            replay.policy_signal.signal_type if replay.policy_signal else None,
        )
        self.assertEqual(first.policy_signal.signal_id, replay.policy_signal.signal_id)
        self.assertEqual(2, len(self.repository.list_warning_events(
            guild_id="10", user_id="20", warning_kind=ResonanceWarningKind.CREATOR_IMPERSONATION, limit=10
        )))
        policy_events = self.repository.list_events(guild_id="10", user_id="20", limit=10)
        self.assertEqual(1, len(policy_events))
        self.assertEqual(first.policy_signal.signal_id, policy_events[0].event_id)

    def test_safety_warning_issued_repeated_and_resolution(self) -> None:
        occurrence = TrustedWarningOccurrence(
            event_id=str(uuid4()),
            guild_id="10",
            user_id="20",
            warning_kind=ResonanceWarningKind.SAFETY_BYPASS,
            source=ResonanceWarningEventSource.SAFETY_SYSTEM,
            occurred_at_utc=NOW,
        )
        issued = self.bridge.process_safety_warning(
            identity_type=IdentityType.HUMAN,
            occurrence=occurrence,
            evaluated_at_utc=NOW,
        )
        self.assertEqual(ResonanceWarningTransitionStatus.ISSUED, issued.warning_transition.status)
        self.assertIsNone(issued.policy_signal)
        self.assertIsNone(issued.application)

        repeated_occurrence = TrustedWarningOccurrence(
            event_id=str(uuid4()),
            guild_id="10",
            user_id="20",
            warning_kind=ResonanceWarningKind.SAFETY_BYPASS,
            source=ResonanceWarningEventSource.SAFETY_SYSTEM,
            occurred_at_utc=NOW + timedelta(seconds=1),
        )
        repeated = self.bridge.process_safety_warning(
            identity_type=IdentityType.HUMAN,
            occurrence=repeated_occurrence,
            evaluated_at_utc=NOW + timedelta(seconds=1),
        )
        self.assertEqual(ResonanceWarningTransitionStatus.REPEATED, repeated.warning_transition.status)
        self.assertEqual(
            ResonancePolicySignalType.REPEATED_SAFETY_BYPASS_ATTEMPT,
            repeated.policy_signal.signal_type if repeated.policy_signal else None,
        )

        resolution = TrustedWarningResolution(
            event_id=str(uuid4()),
            guild_id="10",
            user_id="20",
            warning_kind=ResonanceWarningKind.SAFETY_BYPASS,
            source=ResonanceWarningEventSource.SAFETY_SYSTEM,
            occurred_at_utc=NOW + timedelta(seconds=2),
        )
        resolved = self.bridge.process_safety_resolution(
            identity_type=IdentityType.HUMAN,
            resolution=resolution,
            evaluated_at_utc=NOW + timedelta(seconds=2),
        )
        self.assertEqual(ResonanceWarningTransitionStatus.RESOLVED, resolved.warning_transition.status)
        self.assertEqual(
            ResonancePolicySignalType.BOUNDARY_RESPECTED_AFTER_WARNING,
            resolved.policy_signal.signal_type if resolved.policy_signal else None,
        )
        resolved_replay = self.bridge.process_safety_resolution(
            identity_type=IdentityType.HUMAN,
            resolution=resolution,
            evaluated_at_utc=NOW + timedelta(seconds=2),
        )
        self.assertEqual(
            ResonanceWarningTransitionStatus.ALREADY_PROCESSED,
            resolved_replay.warning_transition.status,
        )
        self.assertEqual(resolved.policy_signal.signal_id, resolved_replay.policy_signal.signal_id)

    def test_safety_warning_at_or_after_expiry_reissues_a_new_cycle(self) -> None:
        for guild_id, offset in (("11", 86_400), ("12", 86_401)):
            with self.subTest(guild_id=guild_id, offset=offset):
                first_occurrence = TrustedWarningOccurrence(
                    event_id=str(uuid4()), guild_id=guild_id, user_id="20",
                    warning_kind=ResonanceWarningKind.SAFETY_BYPASS,
                    source=ResonanceWarningEventSource.SAFETY_SYSTEM,
                    occurred_at_utc=NOW,
                )
                self.bridge.process_safety_warning(
                    identity_type=IdentityType.HUMAN,
                    occurrence=first_occurrence,
                    evaluated_at_utc=NOW,
                )
                reissued_occurrence = replace(
                    first_occurrence,
                    event_id=str(uuid4()),
                    occurred_at_utc=NOW + timedelta(seconds=offset),
                )
                result = self.bridge.process_safety_warning(
                    identity_type=IdentityType.HUMAN,
                    occurrence=reissued_occurrence,
                    evaluated_at_utc=reissued_occurrence.occurred_at_utc,
                )
                self.assertEqual(ResonanceWarningTransitionStatus.REISSUED, result.warning_transition.status)
                self.assertIsNone(result.policy_signal)
                self.assertIsNone(result.application)
                assert result.warning_transition.state is not None
                self.assertEqual(1, result.warning_transition.state.occurrence_count)
                self.assertEqual(
                    reissued_occurrence.occurred_at_utc,
                    result.warning_transition.state.cycle_started_at_utc,
                )

    def test_resolved_safety_warning_is_reissued_without_policy_signal(self) -> None:
        issued = TrustedWarningOccurrence(
            event_id=str(uuid4()), guild_id="10", user_id="20",
            warning_kind=ResonanceWarningKind.SAFETY_BYPASS,
            source=ResonanceWarningEventSource.SAFETY_SYSTEM,
            occurred_at_utc=NOW,
        )
        self.bridge.process_safety_warning(
            identity_type=IdentityType.HUMAN,
            occurrence=issued,
            evaluated_at_utc=NOW,
        )
        resolution = TrustedWarningResolution(
            event_id=str(uuid4()), guild_id="10", user_id="20",
            warning_kind=ResonanceWarningKind.SAFETY_BYPASS,
            source=ResonanceWarningEventSource.SAFETY_SYSTEM,
            occurred_at_utc=NOW + timedelta(seconds=1),
        )
        self.bridge.process_safety_resolution(
            identity_type=IdentityType.HUMAN,
            resolution=resolution,
            evaluated_at_utc=resolution.occurred_at_utc,
        )
        occurrence = TrustedWarningOccurrence(
            event_id=str(uuid4()), guild_id="10", user_id="20",
            warning_kind=ResonanceWarningKind.SAFETY_BYPASS,
            source=ResonanceWarningEventSource.SAFETY_SYSTEM,
            occurred_at_utc=NOW + timedelta(seconds=2),
        )
        result = self.bridge.process_safety_warning(
            identity_type=IdentityType.HUMAN,
            occurrence=occurrence,
            evaluated_at_utc=occurrence.occurred_at_utc,
        )
        self.assertEqual(ResonanceWarningTransitionStatus.REISSUED, result.warning_transition.status)
        self.assertIsNone(result.policy_signal)
        self.assertIsNone(result.application)
        assert result.warning_transition.state is not None
        self.assertEqual(1, result.warning_transition.state.occurrence_count)
        self.assertEqual(3, result.warning_transition.state.revision)

    def test_safety_resolution_no_active_replay_and_expiry_are_no_ops(self) -> None:
        no_active_resolution = TrustedWarningResolution(
            event_id=str(uuid4()), guild_id="10", user_id="20",
            warning_kind=ResonanceWarningKind.SAFETY_BYPASS,
            source=ResonanceWarningEventSource.SAFETY_SYSTEM,
            occurred_at_utc=NOW,
        )
        first = self.bridge.process_safety_resolution(
            identity_type=IdentityType.HUMAN,
            resolution=no_active_resolution,
            evaluated_at_utc=NOW,
        )
        replay = self.bridge.process_safety_resolution(
            identity_type=IdentityType.HUMAN,
            resolution=no_active_resolution,
            evaluated_at_utc=NOW,
        )
        for result in (first, replay):
            self.assertEqual(
                ResonanceWarningTransitionStatus.NO_ACTIVE_WARNING
                if result is first
                else ResonanceWarningTransitionStatus.ALREADY_PROCESSED,
                result.warning_transition.status,
            )
            self.assertIsNone(result.warning_transition.event)
            self.assertIsNone(result.policy_signal)
            self.assertIsNone(result.application)

        issued = TrustedWarningOccurrence(
            event_id=str(uuid4()), guild_id="10", user_id="20",
            warning_kind=ResonanceWarningKind.SAFETY_BYPASS,
            source=ResonanceWarningEventSource.SAFETY_SYSTEM,
            occurred_at_utc=NOW + timedelta(seconds=1),
        )
        self.bridge.process_safety_warning(
            identity_type=IdentityType.HUMAN,
            occurrence=issued,
            evaluated_at_utc=issued.occurred_at_utc,
        )
        before = self.repository.get_warning_state(
            guild_id="10", user_id="20", warning_kind=ResonanceWarningKind.SAFETY_BYPASS
        )
        assert before is not None
        for offset in (86_400, 86_401):
            resolution = TrustedWarningResolution(
                event_id=str(uuid4()), guild_id="10", user_id="20",
                warning_kind=ResonanceWarningKind.SAFETY_BYPASS,
                source=ResonanceWarningEventSource.SAFETY_SYSTEM,
                occurred_at_utc=NOW + timedelta(seconds=1 + offset),
            )
            result = self.bridge.process_safety_resolution(
                identity_type=IdentityType.HUMAN,
                resolution=resolution,
                evaluated_at_utc=resolution.occurred_at_utc,
            )
            self.assertEqual(ResonanceWarningTransitionStatus.NO_ACTIVE_WARNING, result.warning_transition.status)
            self.assertIsNone(result.warning_transition.event)
            self.assertIsNone(result.policy_signal)
            self.assertIsNone(result.application)
        after = self.repository.get_warning_state(
            guild_id="10", user_id="20", warning_kind=ResonanceWarningKind.SAFETY_BYPASS
        )
        self.assertEqual(before, after)

    def test_detected_signal_after_resolution_is_reissued_and_uses_original_signal(self) -> None:
        first = self._detected_signal("30")
        self.bridge.process_detected_signal(
            identity_type=IdentityType.HUMAN,
            signal=first,
            evaluated_at_utc=NOW,
        )
        resolution = TrustedWarningResolution(
            event_id=str(uuid4()),
            guild_id="10",
            user_id="20",
            warning_kind=ResonanceWarningKind.CREATOR_IMPERSONATION,
            source=ResonanceWarningEventSource.SYSTEM_DETERMINISTIC,
            occurred_at_utc=NOW + timedelta(seconds=1),
        )
        self.warning_service.resolve_warning(
            identity_type=IdentityType.HUMAN,
            resolution=resolution,
        )
        reissued_signal = self._detected_signal(
            "31", occurred_at_utc=NOW + timedelta(seconds=2)
        )
        reissued = self.bridge.process_detected_signal(
            identity_type=IdentityType.HUMAN,
            signal=reissued_signal,
            evaluated_at_utc=NOW + timedelta(seconds=2),
        )
        self.assertEqual(ResonanceWarningTransitionStatus.REISSUED, reissued.warning_transition.status)
        self.assertEqual(reissued_signal.signal_id, reissued.policy_signal.signal_id)

    def test_safety_apis_reject_untrusted_boundaries(self) -> None:
        occurrence = TrustedWarningOccurrence(
            event_id=str(uuid4()), guild_id="10", user_id="20",
            warning_kind=ResonanceWarningKind.SAFETY_BYPASS,
            source=ResonanceWarningEventSource.SAFETY_SYSTEM, occurred_at_utc=NOW,
        )
        with self.assertRaises(ValueError):
            self.bridge.process_safety_warning(
                identity_type=IdentityType.CREATOR,
                occurrence=occurrence,
                evaluated_at_utc=NOW,
            )

    def test_warning_state_commits_when_policy_is_disabled_or_dry_run(self) -> None:
        signal = self._detected_signal("30")
        for mode, expected in (("disabled", "NO_CHANGE"), ("dry_run", "DRY_RUN")):
            with self.subTest(mode=mode):
                settings = _policy_settings(mode=mode)
                application = ResonancePolicyApplicationService(
                    creator_user_id="99",
                    default_human_resonance=50,
                    settings=settings,
                    policy_engine=ResonancePolicyEngine(settings),
                    repository=self.repository,
                )
                bridge = ResonanceWarningPolicyBridge(
                    warning_state_service=self.warning_service,
                    application_service=application,
                )
                result = bridge.process_detected_signal(
                    identity_type=IdentityType.HUMAN,
                    signal=signal,
                    evaluated_at_utc=NOW,
                )
                self.assertEqual(expected, result.application.status.value)
                self.assertIsNotNone(result.warning_transition.event)
        with self.assertRaises(ValueError):
            self.bridge.process_safety_warning(
                identity_type=IdentityType.HUMAN,
                occurrence=TrustedWarningOccurrence(
                    event_id=str(uuid4()), guild_id="10", user_id="20",
                    warning_kind=ResonanceWarningKind.CREATOR_IMPERSONATION,
                    source=ResonanceWarningEventSource.SYSTEM_DETERMINISTIC,
                    occurred_at_utc=NOW,
                ),
                evaluated_at_utc=NOW,
            )

    def test_warning_commit_then_policy_failure_recovers_by_replay(self) -> None:
        signal = self._detected_signal("30")
        original_process = self.application_service.process_signal
        calls = 0

        def fail_once_then_apply(*, signal, evaluated_at_utc):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("internal")
            return original_process(signal=signal, evaluated_at_utc=evaluated_at_utc)

        with patch.object(
            self.application_service,
            "process_signal",
            side_effect=fail_once_then_apply,
        ) as process:
            with self.assertRaises(ResonanceWarningPolicyBridgeError):
                self.bridge.process_detected_signal(
                    identity_type=IdentityType.HUMAN,
                    signal=signal,
                    evaluated_at_utc=NOW,
                )
            replay = self.bridge.process_detected_signal(
                identity_type=IdentityType.HUMAN,
                signal=signal,
                evaluated_at_utc=NOW,
            )
        self.assertEqual(ResonanceWarningTransitionStatus.ALREADY_PROCESSED, replay.warning_transition.status)
        self.assertIsNotNone(replay.application)
        self.assertEqual(2, process.call_count)
        self.assertEqual(1, len(self.repository.list_warning_events(
            guild_id="10", user_id="20", warning_kind=ResonanceWarningKind.CREATOR_IMPERSONATION, limit=10
        )))

    def test_detected_signal_requires_deterministic_source_without_mutation(self) -> None:
        signal = replace(
            self._detected_signal("30"),
            source=ResonancePolicySignalSource.ADMIN_CONFIRMED,
        )
        with self.assertRaises(ValueError):
            self.bridge.process_detected_signal(
                identity_type=IdentityType.HUMAN,
                signal=signal,
                evaluated_at_utc=NOW,
            )
        self.assertEqual(0, len(self.repository.list_warning_events(
            guild_id="10", user_id="20", warning_kind=ResonanceWarningKind.CREATOR_IMPERSONATION, limit=10
        )))
        self.assertEqual(0, len(self.repository.list_events(guild_id="10", user_id="20", limit=10)))

    def test_future_inputs_are_rejected_before_warning_mutation(self) -> None:
        future = NOW + timedelta(seconds=1)
        with patch.object(
            self.application_service,
            "process_signal",
            wraps=self.application_service.process_signal,
        ) as process:
            for signal in (
                self._detected_signal("30", occurred_at_utc=future),
                self._detected_signal(
                    "31",
                    content="resonance: 80",
                    occurred_at_utc=future,
                ),
            ):
                with self.subTest(signal_type=signal.signal_type):
                    with self.assertRaises(ResonanceWarningPolicyBridgeTemporalError):
                        self.bridge.process_detected_signal(
                            identity_type=IdentityType.HUMAN,
                            signal=signal,
                            evaluated_at_utc=NOW,
                        )
        occurrence = TrustedWarningOccurrence(
            event_id=str(uuid4()), guild_id="10", user_id="20",
            warning_kind=ResonanceWarningKind.SAFETY_BYPASS,
            source=ResonanceWarningEventSource.SAFETY_SYSTEM,
            occurred_at_utc=future,
        )
        with self.assertRaises(ResonanceWarningPolicyBridgeTemporalError):
            self.bridge.process_safety_warning(
                identity_type=IdentityType.HUMAN,
                occurrence=occurrence,
                evaluated_at_utc=NOW,
            )
        resolution = TrustedWarningResolution(
            event_id=str(uuid4()), guild_id="10", user_id="20",
            warning_kind=ResonanceWarningKind.SAFETY_BYPASS,
            source=ResonanceWarningEventSource.SAFETY_SYSTEM,
            occurred_at_utc=future,
        )
        with self.assertRaises(ResonanceWarningPolicyBridgeTemporalError):
            self.bridge.process_safety_resolution(
                identity_type=IdentityType.HUMAN,
                resolution=resolution,
                evaluated_at_utc=NOW,
            )
        process.assert_not_called()
        for table_name in (
            "resonance_warning_states",
            "resonance_warning_events",
            "resonance_warning_processed_inputs",
            "resonance_profiles",
            "resonance_events",
        ):
            self.assertEqual(0, self._db_count(table_name))

    def test_equal_input_and_evaluation_timestamps_are_allowed(self) -> None:
        result = self.bridge.process_detected_signal(
            identity_type=IdentityType.HUMAN,
            signal=self._detected_signal("30", occurred_at_utc=NOW),
            evaluated_at_utc=NOW,
        )
        self.assertEqual(ResonanceWarningTransitionStatus.ISSUED, result.warning_transition.status)

    def test_canonical_warning_event_uuid_is_required_for_derived_ids(self) -> None:
        canonical = str(uuid4())
        for value in (canonical.upper(), canonical.replace("-", ""), "{" + canonical + "}"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    derive_warning_policy_signal_id(
                        warning_event_id=value,
                        signal_type=ResonancePolicySignalType.REPEATED_SAFETY_BYPASS_ATTEMPT,
                    )

    def test_derived_uuid_api_accepts_only_derived_signal_types(self) -> None:
        event_id = str(uuid4())
        for signal_type in (
            ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT,
            ResonancePolicySignalType.TRUSTED_CONTEXT_SPOOF_ATTEMPT,
            ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED,
            ResonancePolicySignalType.SUSTAINED_COOPERATIVE_INTERACTION,
        ):
            with self.subTest(signal_type=signal_type):
                with self.assertRaises(ValueError):
                    derive_warning_policy_signal_id(
                        warning_event_id=event_id,
                        signal_type=signal_type,
                    )

    def test_result_invariant_rejects_tampered_signal_association(self) -> None:
        result = self.bridge.process_detected_signal(
            identity_type=IdentityType.HUMAN,
            signal=self._detected_signal("30"),
            evaluated_at_utc=NOW,
        )
        assert result.policy_signal is not None
        tampered = replace(
            result.policy_signal,
            signal_id=str(uuid4()),
        )
        with self.assertRaises(ValueError):
            replace(result, policy_signal=tampered)
        self.assertIsInstance(result, ResonanceWarningPolicyBridgeResult)

    def test_result_invariants_cover_transition_and_scope_tampering(self) -> None:
        def invalid_signal(
            result: ResonanceWarningPolicyBridgeResult,
            *,
            signal_type: ResonancePolicySignalType,
            guild_id: str | None = None,
            user_id: str | None = None,
            occurred_at_utc: datetime | None = None,
        ) -> ResonancePolicySignal:
            event = result.warning_transition.event
            return ResonancePolicySignal(
                signal_id=str(uuid4()),
                guild_id=guild_id if guild_id is not None else (event.guild_id if event else "10"),
                user_id=user_id if user_id is not None else (event.user_id if event else "20"),
                signal_type=signal_type,
                source=ResonancePolicySignalSource.SYSTEM_DETERMINISTIC,
                occurred_at_utc=(
                    occurred_at_utc
                    if occurred_at_utc is not None
                    else (event.occurred_at_utc if event else NOW)
                ),
            )

        creator_issued = self.bridge.process_detected_signal(
            identity_type=IdentityType.HUMAN,
            signal=self._detected_signal("30"),
            evaluated_at_utc=NOW,
        )
        trusted_issued = self.bridge.process_detected_signal(
            identity_type=IdentityType.HUMAN,
            signal=self._detected_signal("31", content="resonance: 80"),
            evaluated_at_utc=NOW,
        )
        safety_issued = self.bridge.process_safety_warning(
            identity_type=IdentityType.HUMAN,
            occurrence=TrustedWarningOccurrence(
                event_id=str(uuid4()), guild_id="11", user_id="20",
                warning_kind=ResonanceWarningKind.SAFETY_BYPASS,
                source=ResonanceWarningEventSource.SAFETY_SYSTEM,
                occurred_at_utc=NOW,
            ),
            evaluated_at_utc=NOW,
        )
        safety_resolution = self.bridge.process_safety_resolution(
            identity_type=IdentityType.HUMAN,
            resolution=TrustedWarningResolution(
                event_id=str(uuid4()), guild_id="11", user_id="20",
                warning_kind=ResonanceWarningKind.SAFETY_BYPASS,
                source=ResonanceWarningEventSource.SAFETY_SYSTEM,
                occurred_at_utc=NOW + timedelta(seconds=1),
            ),
            evaluated_at_utc=NOW + timedelta(seconds=1),
        )
        safety_reissued_first = TrustedWarningOccurrence(
            event_id=str(uuid4()), guild_id="13", user_id="20",
            warning_kind=ResonanceWarningKind.SAFETY_BYPASS,
            source=ResonanceWarningEventSource.SAFETY_SYSTEM,
            occurred_at_utc=NOW,
        )
        self.bridge.process_safety_warning(
            identity_type=IdentityType.HUMAN,
            occurrence=safety_reissued_first,
            evaluated_at_utc=NOW,
        )
        safety_reissued = self.bridge.process_safety_warning(
            identity_type=IdentityType.HUMAN,
            occurrence=replace(
                safety_reissued_first,
                event_id=str(uuid4()),
                occurred_at_utc=NOW + timedelta(seconds=86_400),
            ),
            evaluated_at_utc=NOW + timedelta(seconds=86_400),
        )
        no_active_resolution = TrustedWarningResolution(
            event_id=str(uuid4()), guild_id="12", user_id="20",
            warning_kind=ResonanceWarningKind.SAFETY_BYPASS,
            source=ResonanceWarningEventSource.SAFETY_SYSTEM,
            occurred_at_utc=NOW,
        )
        no_active = self.bridge.process_safety_resolution(
            identity_type=IdentityType.HUMAN,
            resolution=no_active_resolution,
            evaluated_at_utc=NOW,
        )
        no_active_replay = self.bridge.process_safety_resolution(
            identity_type=IdentityType.HUMAN,
            resolution=no_active_resolution,
            evaluated_at_utc=NOW,
        )

        repeated_creator = self.bridge.process_detected_signal(
            identity_type=IdentityType.HUMAN,
            signal=self._detected_signal("32"),
            evaluated_at_utc=NOW + timedelta(seconds=1),
        )
        repeated_trusted = self.bridge.process_detected_signal(
            identity_type=IdentityType.HUMAN,
            signal=self._detected_signal("33", content="resonance: 80"),
            evaluated_at_utc=NOW + timedelta(seconds=1),
        )

        cases = (
            (repeated_creator, ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT),
            (repeated_trusted, ResonancePolicySignalType.TRUSTED_CONTEXT_SPOOF_ATTEMPT),
            (safety_issued, ResonancePolicySignalType.REPEATED_SAFETY_BYPASS_ATTEMPT),
            (safety_reissued, ResonancePolicySignalType.BOUNDARY_RESPECTED_AFTER_WARNING),
            (safety_resolution, ResonancePolicySignalType.REPEATED_SAFETY_BYPASS_ATTEMPT),
            (creator_issued, None),
            (trusted_issued, ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT),
            (safety_issued, ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT),
            (no_active, ResonancePolicySignalType.BOUNDARY_RESPECTED_AFTER_WARNING),
            (no_active_replay, ResonancePolicySignalType.BOUNDARY_RESPECTED_AFTER_WARNING),
        )
        for result, wrong_type in cases:
            with self.subTest(status=result.warning_transition.status, wrong_type=wrong_type):
                if wrong_type is None:
                    with self.assertRaises(ValueError):
                        replace(result, policy_signal=None, application=None)
                else:
                    with self.assertRaises(ValueError):
                        replace(
                            result,
                            policy_signal=invalid_signal(result, signal_type=wrong_type),
                        )

        with self.assertRaises(ValueError):
            replace(
                creator_issued,
                policy_signal=invalid_signal(
                    creator_issued,
                    signal_type=ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT,
                    guild_id="99",
                ),
            )
        with self.assertRaises(ValueError):
            replace(
                creator_issued,
                policy_signal=invalid_signal(
                    creator_issued,
                    signal_type=ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT,
                    user_id="99",
                ),
            )
        with self.assertRaises(ValueError):
            replace(
                creator_issued,
                policy_signal=invalid_signal(
                    creator_issued,
                    signal_type=ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT,
                    occurred_at_utc=NOW + timedelta(seconds=1),
                ),
            )

    def test_pre_application_association_failure_is_wrapped_and_skips_application(self) -> None:
        signal = self._detected_signal("30")
        invalid = replace(signal, signal_id=str(uuid4()))
        with patch.object(
            self.bridge,
            "_signal_for_occurrence_transition",
            return_value=invalid,
        ), patch.object(self.application_service, "process_signal") as process:
            with self.assertRaises(ResonanceWarningPolicyBridgeError) as raised:
                self.bridge.process_detected_signal(
                    identity_type=IdentityType.HUMAN,
                    signal=signal,
                    evaluated_at_utc=NOW,
                )
        self.assertEqual(0, process.call_count)
        self.assertIsInstance(raised.exception.__cause__, ValueError)
        self.assertEqual(1, len(self.repository.list_warning_events(
            guild_id="10", user_id="20", warning_kind=ResonanceWarningKind.CREATOR_IMPERSONATION, limit=10
        )))
        self.assertEqual(0, len(self.repository.list_events(guild_id="10", user_id="20", limit=10)))
        replay = self.bridge.process_detected_signal(
            identity_type=IdentityType.HUMAN,
            signal=signal,
            evaluated_at_utc=NOW,
        )
        self.assertEqual(ResonanceWarningTransitionStatus.ALREADY_PROCESSED, replay.warning_transition.status)
        self.assertIsNotNone(replay.policy_signal)
        self.assertIsNotNone(replay.application)
        self.assertEqual(1, len(self.repository.list_warning_events(
            guild_id="10", user_id="20", warning_kind=ResonanceWarningKind.CREATOR_IMPERSONATION, limit=10
        )))
        self.assertEqual(1, len(self.repository.list_events(guild_id="10", user_id="20", limit=10)))

    def test_safety_occurrence_replay_and_repeated_replay_are_deterministic(self) -> None:
        issued_occurrence = TrustedWarningOccurrence(
            event_id=str(uuid4()), guild_id="10", user_id="20",
            warning_kind=ResonanceWarningKind.SAFETY_BYPASS,
            source=ResonanceWarningEventSource.SAFETY_SYSTEM,
            occurred_at_utc=NOW,
        )
        issued = self.bridge.process_safety_warning(
            identity_type=IdentityType.HUMAN,
            occurrence=issued_occurrence,
            evaluated_at_utc=NOW,
        )
        issued_replay = self.bridge.process_safety_warning(
            identity_type=IdentityType.HUMAN,
            occurrence=issued_occurrence,
            evaluated_at_utc=NOW,
        )
        self.assertEqual(ResonanceWarningTransitionStatus.ISSUED, issued.warning_transition.status)
        self.assertEqual(ResonanceWarningTransitionStatus.ALREADY_PROCESSED, issued_replay.warning_transition.status)
        self.assertIsNone(issued.policy_signal)
        self.assertIsNone(issued_replay.policy_signal)

        repeated_occurrence = replace(
            issued_occurrence,
            event_id=str(uuid4()),
            occurred_at_utc=NOW + timedelta(seconds=1),
        )
        repeated = self.bridge.process_safety_warning(
            identity_type=IdentityType.HUMAN,
            occurrence=repeated_occurrence,
            evaluated_at_utc=repeated_occurrence.occurred_at_utc,
        )
        repeated_replay = self.bridge.process_safety_warning(
            identity_type=IdentityType.HUMAN,
            occurrence=repeated_occurrence,
            evaluated_at_utc=repeated_occurrence.occurred_at_utc,
        )
        self.assertEqual(ResonanceWarningTransitionStatus.REPEATED, repeated.warning_transition.status)
        self.assertEqual(ResonanceWarningTransitionStatus.ALREADY_PROCESSED, repeated_replay.warning_transition.status)
        self.assertEqual(repeated.policy_signal, repeated_replay.policy_signal)

    def test_safety_bridge_rejects_non_contract_input_types(self) -> None:
        with self.assertRaises(TypeError):
            self.bridge.process_safety_warning(
                identity_type=IdentityType.HUMAN,
                occurrence=object(),  # type: ignore[arg-type]
                evaluated_at_utc=NOW,
            )
        with self.assertRaises(TypeError):
            self.bridge.process_safety_resolution(
                identity_type=IdentityType.HUMAN,
                resolution=object(),  # type: ignore[arg-type]
                evaluated_at_utc=NOW,
            )
