"""Atomic, content-free application tests for trusted resonance policy signals."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
import inspect
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from services.config_loader import ResonancePolicySettings
from services.persona.resonance_policy_application import (
    ResonancePolicyApplicationResult,
    ResonancePolicyApplicationService,
    ResonancePolicyApplicationStatus,
    ResonancePolicyCreatorTargetError,
    ResonancePolicyTemporalConflictError,
)
from services.persona.resonance_policy_engine import ResonancePolicyEngine
from services.persona.file_resonance_freeze_repository import (
    FileResonanceFreezeStateRepository,
)
from services.persona.resonance_freeze_service import ResonanceFreezeService
from services.persona.resonance_policy_models import (
    ResonancePolicySignal,
    ResonancePolicySignalSource,
    ResonancePolicySignalType,
    ResonancePolicyHistory,
)
from services.persona.resonance_policy_reason_codec import (
    decode_policy_reason_code,
    encode_policy_reason_code,
)
from services.persona.runtime_context import IdentityType
from services.persona.resonance_models import (
    ResonanceActorType,
    ResonanceAdminReasonCode,
    ResonanceEvent,
    ResonanceOperation,
)
from services.persona.sqlite_resonance_repository import (
    ResonanceIdentityMismatchError,
    ResonancePolicySignalCollisionError,
    ResonanceRepositoryError,
    SQLiteResonanceRepository,
)


NOW = datetime(2026, 8, 6, 4, 0, tzinfo=UTC)


def _settings(**overrides: object) -> ResonancePolicySettings:
    values: dict[str, object] = {
        "enabled": True,
        "mode": "apply",
        "positive_daily_cap": 5,
        "negative_daily_cap": 8,
        "positive_cooldown_seconds": 3_600,
        "negative_cooldown_seconds": 300,
    }
    values.update(overrides)
    return ResonancePolicySettings(**values)  # type: ignore[arg-type]


def _signal(
    signal_type: ResonancePolicySignalType = ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED,
    *,
    signal_id: str | None = None,
    guild_id: str | None = "10",
    user_id: str = "20",
    source: ResonancePolicySignalSource = ResonancePolicySignalSource.SYSTEM_DETERMINISTIC,
    occurred_at_utc: datetime = NOW,
) -> ResonancePolicySignal:
    return ResonancePolicySignal(
        signal_id=signal_id or str(uuid4()),
        guild_id=guild_id,
        user_id=user_id,
        signal_type=signal_type,
        source=source,
        occurred_at_utc=occurred_at_utc,
    )


class ResonancePolicyApplicationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self._temporary_directory.name) / "persona.sqlite3"
        self.repository = SQLiteResonanceRepository(self.database_path)
        self.repository.initialize()

    def tearDown(self) -> None:
        self.repository.close()
        self._temporary_directory.cleanup()

    def _service(
        self, settings: ResonancePolicySettings | None = None
    ) -> ResonancePolicyApplicationService:
        policy_settings = settings or _settings()
        return ResonancePolicyApplicationService(
            creator_user_id="99",
            default_human_resonance=50,
            settings=policy_settings,
            policy_engine=ResonancePolicyEngine(policy_settings),
            repository=self.repository,
        )

    def _event_count(self) -> int:
        connection = sqlite3.connect(self.database_path)
        try:
            return int(connection.execute("SELECT COUNT(*) FROM resonance_events").fetchone()[0])
        finally:
            connection.close()

    def test_policy_reason_codec_is_exact_and_round_trips_fixed_enums(self) -> None:
        for source in ResonancePolicySignalSource:
            for signal_type in ResonancePolicySignalType:
                with self.subTest(source=source, signal_type=signal_type):
                    encoded = encode_policy_reason_code(source, signal_type)
                    self.assertEqual(decode_policy_reason_code(encoded), (source, signal_type))
        for invalid in (
            "POLICY::TYPE",
            "POLICY:SYSTEM_DETERMINISTIC:UNKNOWN",
            "POLICY:SYSTEM_DETERMINISTIC:TRUSTED_CONTEXT_SPOOF_ATTEMPT:EXTRA",
            " POLICY:SYSTEM_DETERMINISTIC:TRUSTED_CONTEXT_SPOOF_ATTEMPT",
            "free text",
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                decode_policy_reason_code(invalid)

    def test_dry_run_proposes_without_creating_a_profile_or_event(self) -> None:
        service = self._service(_settings(mode="dry_run"))
        result = service.process_signal(signal=_signal(), evaluated_at_utc=NOW)

        self.assertEqual(result.status, ResonancePolicyApplicationStatus.DRY_RUN)
        self.assertIsNone(result.profile)
        self.assertIsNone(result.event)
        self.assertIsNone(self.repository.get_profile("10", "20"))
        self.assertEqual(self._event_count(), 0)

    def test_repository_uses_the_engine_settings_without_a_caller_apply_override(self) -> None:
        self.assertNotIn(
            "allow_apply",
            inspect.signature(SQLiteResonanceRepository.apply_policy_signal).parameters,
        )
        settings = _settings(mode="dry_run")
        result = self.repository.apply_policy_signal(
            signal=_signal(),
            evaluated_at_utc=NOW,
            default_human_resonance=50,
            policy_engine=ResonancePolicyEngine(settings),
        )
        self.assertEqual(result.status, ResonancePolicyApplicationStatus.DRY_RUN)
        self.assertIsNone(self.repository.get_profile("10", "20"))

    def test_service_rejects_settings_that_do_not_match_its_engine(self) -> None:
        with self.assertRaises(ValueError):
            ResonancePolicyApplicationService(
                creator_user_id="99",
                default_human_resonance=50,
                settings=_settings(mode="dry_run"),
                policy_engine=ResonancePolicyEngine(_settings(mode="apply")),
                repository=self.repository,
            )

    def test_disabled_policy_remains_no_change_even_when_mode_is_apply(self) -> None:
        service = self._service(_settings(enabled=False, mode="apply"))
        result = service.process_signal(signal=_signal(), evaluated_at_utc=NOW)

        self.assertEqual(result.status, ResonancePolicyApplicationStatus.NO_CHANGE)
        self.assertIsNone(self.repository.get_profile("10", "20"))
        self.assertEqual(self._event_count(), 0)

    def test_historical_evaluation_rejects_a_future_profile_without_mutation(self) -> None:
        service = self._service()
        future = NOW + timedelta(hours=1)
        applied = service.process_signal(signal=_signal(occurred_at_utc=future), evaluated_at_utc=future)
        before_profile = self.repository.get_profile("10", "20")
        before_event_count = self._event_count()

        with self.assertRaises(ResonancePolicyTemporalConflictError):
            service.process_signal(signal=_signal(), evaluated_at_utc=NOW)

        self.assertEqual(self.repository.get_profile("10", "20"), before_profile)
        self.assertEqual(self._event_count(), before_event_count)
        self.assertEqual(applied.status, ResonancePolicyApplicationStatus.APPLIED)

    def test_historical_evaluation_rejects_a_future_admin_profile_without_mutation(self) -> None:
        future = NOW + timedelta(hours=1)
        with patch("services.persona.sqlite_resonance_repository._utc_now", return_value=future):
            self.repository.set_human_resonance(
                guild_id="10", user_id="20", new_value=68, expected_revision=0,
                actor_user_id="99", reason_code="CREATOR_REVIEW",
            )
        before_profile = self.repository.get_profile("10", "20")
        before_event_count = self._event_count()

        with self.assertRaises(ResonancePolicyTemporalConflictError):
            self._service().process_signal(signal=_signal(), evaluated_at_utc=NOW)

        self.assertEqual(self.repository.get_profile("10", "20"), before_profile)
        self.assertEqual(self._event_count(), before_event_count)

    def test_historical_evaluation_rejects_a_future_policy_event_without_mutation(self) -> None:
        service = self._service()
        future = NOW + timedelta(hours=1)
        service.process_signal(signal=_signal(occurred_at_utc=future), evaluated_at_utc=future)
        self.repository._connection.execute(  # type: ignore[union-attr]
            "UPDATE resonance_profiles SET updated_at_utc = ? WHERE guild_id = ? AND user_id = ?",
            (NOW.isoformat(), "10", "20"),
        )
        before_profile = self.repository.get_profile("10", "20")
        before_event_count = self._event_count()

        with self.assertRaises(ResonancePolicyTemporalConflictError):
            service.process_signal(signal=_signal(), evaluated_at_utc=NOW)

        self.assertEqual(self.repository.get_profile("10", "20"), before_profile)
        self.assertEqual(self._event_count(), before_event_count)

    def test_first_and_following_apply_create_only_policy_events(self) -> None:
        service = self._service()
        first = service.process_signal(signal=_signal(), evaluated_at_utc=NOW)
        second = service.process_signal(
            signal=_signal(
                ResonancePolicySignalType.TRUSTED_CONTEXT_SPOOF_ATTEMPT,
                occurred_at_utc=NOW + timedelta(seconds=301),
            ),
            evaluated_at_utc=NOW + timedelta(seconds=301),
        )

        self.assertEqual(first.status, ResonancePolicyApplicationStatus.APPLIED)
        self.assertEqual((first.profile.resonance_value, first.profile.revision), (51, 1))
        self.assertEqual((first.event.previous_value, first.event.new_value), (50, 51))
        self.assertEqual(second.status, ResonancePolicyApplicationStatus.APPLIED)
        self.assertEqual((second.profile.resonance_value, second.profile.revision), (49, 2))
        self.assertEqual((second.event.previous_value, second.event.new_value), (51, 49))
        self.assertEqual(self._event_count(), 2)

    def test_positive_mutations_require_a_full_72_hour_cooldown_before_reapplying(self) -> None:
        settings = _settings(positive_daily_cap=1, positive_cooldown_seconds=259_200)
        service = self._service(settings)

        first = service.process_signal(signal=_signal(), evaluated_at_utc=NOW)
        self.assertEqual(first.status, ResonancePolicyApplicationStatus.APPLIED)
        self.assertEqual(
            (first.profile.resonance_value, first.event.previous_value, first.event.new_value),
            (51, 50, 51),
        )

        for signal_type, evaluated_at in (
            (
                ResonancePolicySignalType.SUSTAINED_COOPERATIVE_INTERACTION,
                NOW + timedelta(hours=24),
            ),
            (
                ResonancePolicySignalType.BOUNDARY_RESPECTED_AFTER_WARNING,
                NOW + timedelta(hours=71, minutes=59),
            ),
        ):
            with self.subTest(evaluated_at=evaluated_at):
                blocked = service.process_signal(
                    signal=_signal(signal_type, occurred_at_utc=evaluated_at),
                    evaluated_at_utc=evaluated_at,
                )
                self.assertEqual(blocked.status, ResonancePolicyApplicationStatus.NO_CHANGE)
                self.assertEqual(blocked.proposal.reason.value, "POSITIVE_COOLDOWN")
                self.assertIsNone(blocked.event)

        eligible_at = NOW + timedelta(hours=72)
        eligible = service.process_signal(
            signal=_signal(occurred_at_utc=eligible_at), evaluated_at_utc=eligible_at
        )
        self.assertEqual(eligible.status, ResonancePolicyApplicationStatus.APPLIED)
        self.assertEqual(
            (
                eligible.profile.resonance_value,
                eligible.event.previous_value,
                eligible.event.new_value,
            ),
            (52, 51, 52),
        )
        self.assertEqual(self._event_count(), 2)

    def test_freeze_blocks_positive_and_negative_automatic_mutations_but_not_manual_set(self) -> None:
        freeze = ResonanceFreezeService(
            FileResonanceFreezeStateRepository(
                Path(self._temporary_directory.name) / "resonance_freeze_state.json"
            )
        )
        self.repository.set_automatic_mutation_freeze_service(freeze)
        service = self._service()

        positive = service.process_signal(signal=_signal(), evaluated_at_utc=NOW)
        negative_at = NOW + timedelta(seconds=301)
        negative = service.process_signal(
            signal=_signal(
                ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT,
                occurred_at_utc=negative_at,
            ),
            evaluated_at_utc=negative_at,
        )
        self.assertEqual(positive.status, ResonancePolicyApplicationStatus.APPLIED)
        self.assertEqual(negative.status, ResonancePolicyApplicationStatus.APPLIED)
        self.assertEqual((negative.profile.resonance_value, negative.profile.revision), (47, 2))

        freeze.freeze(actor_user_id="99", changed_at_utc=NOW)
        blocked_positive = service.process_signal(
            signal=_signal(user_id="21"), evaluated_at_utc=NOW
        )
        blocked_negative = service.process_signal(
            signal=_signal(
                ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT,
                user_id="22",
            ),
            evaluated_at_utc=NOW,
        )
        self.assertEqual(blocked_positive.status, ResonancePolicyApplicationStatus.FROZEN)
        self.assertEqual(blocked_negative.status, ResonancePolicyApplicationStatus.FROZEN)
        self.assertIsNone(blocked_positive.event)
        self.assertIsNone(blocked_negative.event)
        self.assertIsNone(self.repository.get_profile("10", "21"))
        self.assertIsNone(self.repository.get_profile("10", "22"))
        self.assertEqual(self._event_count(), 2)

        manual = self.repository.set_human_resonance(
            guild_id="10",
            user_id="30",
            new_value=35,
            expected_revision=0,
            actor_user_id="99",
            reason_code="CREATOR_REVIEW",
        )
        manual_blocked_at = manual.profile.updated_at_utc + timedelta(seconds=1)
        manual_blocked = service.process_signal(
            signal=_signal(
                ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT,
                user_id="30",
                occurred_at_utc=manual_blocked_at,
            ),
            evaluated_at_utc=manual_blocked_at,
        )
        self.assertEqual(manual_blocked.status, ResonancePolicyApplicationStatus.FROZEN)
        self.assertEqual(self.repository.get_profile("10", "30"), manual.profile)

    def test_restarted_freeze_service_remains_the_repository_write_interlock(self) -> None:
        state_path = Path(self._temporary_directory.name) / "resonance_freeze_state.json"
        first = ResonanceFreezeService(FileResonanceFreezeStateRepository(state_path))
        first.freeze(actor_user_id="99", changed_at_utc=NOW)
        restarted = ResonanceFreezeService(FileResonanceFreezeStateRepository(state_path))
        self.repository.set_automatic_mutation_freeze_service(restarted)

        result = self._service().process_signal(signal=_signal(), evaluated_at_utc=NOW)

        self.assertEqual(result.status, ResonancePolicyApplicationStatus.FROZEN)
        self.assertIsNone(self.repository.get_profile("10", "20"))
        self.assertEqual(self._event_count(), 0)

    def test_freeze_preserves_creator_immutable_resonance(self) -> None:
        freeze = ResonanceFreezeService(
            FileResonanceFreezeStateRepository(
                Path(self._temporary_directory.name) / "resonance_freeze_state.json"
            )
        )
        self.repository.set_automatic_mutation_freeze_service(freeze)
        freeze.freeze(actor_user_id="99", changed_at_utc=NOW)

        with self.assertRaises(ResonancePolicyCreatorTargetError):
            self._service().process_signal(
                signal=_signal(user_id="99"), evaluated_at_utc=NOW
            )

        self.assertIsNone(self.repository.get_profile("10", "99"))
        self.assertEqual(self._event_count(), 0)

    def test_application_result_enforces_applied_and_replay_snapshot_identity(self) -> None:
        service = self._service()
        applied = service.process_signal(signal=_signal(), evaluated_at_utc=NOW)
        assert applied.profile is not None
        assert applied.event is not None
        mismatched_profile = replace(applied.profile, guild_id="11")
        with self.assertRaises(ValueError):
            replace(applied, profile=mismatched_profile)
        with self.assertRaises(ValueError):
            replace(applied, profile=replace(applied.profile, revision=2))
        with self.assertRaises(ValueError):
            replace(applied, event=replace(applied.event, created_at_utc=NOW + timedelta(seconds=1)))

        replay = service.process_signal(signal=_signal(signal_id=applied.event.event_id), evaluated_at_utc=NOW)
        self.assertEqual(replay.status, ResonancePolicyApplicationStatus.ALREADY_APPLIED)
        advanced_profile = replace(
            replay.profile,
            resonance_value=52,
            revision=2,
            updated_at_utc=NOW + timedelta(seconds=1),
        )
        self.assertEqual(replace(replay, profile=advanced_profile).profile, advanced_profile)
        with self.assertRaises(ValueError):
            replace(replay, profile=replace(replay.profile, resonance_value=52))
        with self.assertRaises(ValueError):
            replace(
                replay,
                profile=replace(replay.profile, updated_at_utc=NOW - timedelta(seconds=1)),
            )
        with self.assertRaises(ValueError):
            ResonancePolicyApplicationResult(
                status=ResonancePolicyApplicationStatus.ALREADY_APPLIED,
                proposal=replace(replay.proposal, current_revision=1),
                profile=replay.profile,
                event=replace(replay.event, revision=2),
            )

        admin_event = ResonanceEvent(
            event_id=applied.proposal.signal_id,
            guild_id=applied.proposal.guild_id or "",
            user_id=applied.proposal.user_id,
            identity_type=IdentityType.HUMAN,
            operation=ResonanceOperation.ADMIN_SET,
            previous_value=applied.proposal.current_value,
            new_value=applied.proposal.proposed_value,
            revision=2,
            actor_type=ResonanceActorType.ADMIN,
            actor_user_id="99",
            reason_code=ResonanceAdminReasonCode.CREATOR_REVIEW,
            created_at_utc=applied.proposal.evaluated_at_utc,
        )
        with self.assertRaises(ValueError):
            ResonancePolicyApplicationResult(
                status=ResonancePolicyApplicationStatus.ALREADY_APPLIED,
                proposal=applied.proposal,
                profile=applied.profile,
                event=admin_event,
            )

    def test_partial_negative_delta_is_recorded_as_the_actual_applied_delta(self) -> None:
        self.repository.set_human_resonance(
            guild_id="10", user_id="20", new_value=16, expected_revision=0,
            actor_user_id="99", reason_code="CREATOR_REVIEW",
        )
        evaluated_at = datetime.now(UTC) + timedelta(minutes=1)
        result = self._service().process_signal(
            signal=_signal(
                ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT,
                occurred_at_utc=evaluated_at,
            ),
            evaluated_at_utc=evaluated_at,
        )

        self.assertEqual(result.status, ResonancePolicyApplicationStatus.APPLIED)
        self.assertEqual((result.profile.resonance_value, result.event.previous_value, result.event.new_value), (15, 16, 15))

    def test_replay_is_idempotent_and_signal_collisions_fail_closed(self) -> None:
        service = self._service()
        signal = _signal()
        first = service.process_signal(signal=signal, evaluated_at_utc=NOW)
        replay = service.process_signal(signal=signal, evaluated_at_utc=NOW + timedelta(days=1))

        self.assertEqual(first.status, ResonancePolicyApplicationStatus.APPLIED)
        self.assertEqual(replay.status, ResonancePolicyApplicationStatus.ALREADY_APPLIED)
        self.assertEqual(self._event_count(), 1)
        profile = self.repository.get_profile("10", "20")
        self.assertEqual(profile, first.profile)
        with self.assertRaises(ResonancePolicySignalCollisionError):
            service.process_signal(
                signal=_signal(signal_id=signal.signal_id, user_id="21"),
                evaluated_at_utc=NOW,
            )
        with self.assertRaises(ResonancePolicySignalCollisionError):
            service.process_signal(
                signal=_signal(
                    signal_id=signal.signal_id,
                    signal_type=ResonancePolicySignalType.TRUSTED_CONTEXT_SPOOF_ATTEMPT,
                ),
                evaluated_at_utc=NOW,
            )
        self.assertEqual(self._event_count(), 1)

    def test_admin_event_with_a_signal_identifier_is_a_fail_closed_collision(self) -> None:
        signal = _signal()
        self.repository.set_human_resonance(
            guild_id="10", user_id="20", new_value=50, expected_revision=0,
            actor_user_id="99", reason_code="CREATOR_REVIEW",
        )
        self.repository._connection.execute(  # type: ignore[union-attr]
            "UPDATE resonance_events SET event_id = ? WHERE guild_id = ? AND user_id = ?",
            (signal.signal_id, "10", "20"),
        )
        with self.assertRaises(ResonancePolicySignalCollisionError):
            self._service().process_signal(signal=signal, evaluated_at_utc=NOW)
        self.assertEqual(self._event_count(), 1)

    def test_creator_and_ai_bot_targets_are_rejected_without_mutation(self) -> None:
        service = self._service()
        with self.assertRaises(ResonancePolicyCreatorTargetError):
            service.process_signal(signal=_signal(user_id="99"), evaluated_at_utc=NOW)
        self.assertEqual(self._event_count(), 0)

        self.repository._connection.execute(  # type: ignore[union-attr]
            "INSERT INTO resonance_profiles VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("10", "20", "AI_BOT", 7, 1, NOW.isoformat(), NOW.isoformat()),
        )
        with self.assertRaises(ResonanceIdentityMismatchError):
            service.process_signal(signal=_signal(), evaluated_at_utc=NOW)
        self.assertEqual(self._event_count(), 0)

    def test_policy_history_ignores_admin_and_previous_day_for_daily_cap_but_not_cooldown(self) -> None:
        settings = _settings(positive_daily_cap=1, positive_cooldown_seconds=3_600)
        service = self._service(settings)
        # The admin repository persists a real UTC timestamp.  Anchor the
        # policy history to the same current local-usage day, otherwise a
        # fixed historical fixture would cross the daily-cap boundary before
        # the later mutation is evaluated.
        anchor = datetime.now(UTC)
        first_at = anchor - timedelta(days=1, seconds=7_202)
        next_day_at = anchor - timedelta(seconds=3_601)
        first = service.process_signal(
            signal=_signal(occurred_at_utc=first_at),
            evaluated_at_utc=first_at,
        )
        self.assertEqual(first.status, ResonancePolicyApplicationStatus.APPLIED)
        next_day = service.process_signal(
            signal=_signal(occurred_at_utc=next_day_at), evaluated_at_utc=next_day_at
        )
        self.assertEqual(next_day.status, ResonancePolicyApplicationStatus.APPLIED)

        admin_result = self.repository.set_human_resonance(
            guild_id="10", user_id="20", new_value=60, expected_revision=2,
            actor_user_id="99", reason_code="DATA_CORRECTION",
        )
        evaluated_at = admin_result.profile.updated_at_utc + timedelta(seconds=1)
        after_admin = service.process_signal(
            signal=_signal(occurred_at_utc=evaluated_at),
            evaluated_at_utc=evaluated_at,
        )
        self.assertEqual(after_admin.status, ResonancePolicyApplicationStatus.NO_CHANGE)
        self.assertEqual(after_admin.proposal.reason.value, "POSITIVE_DAILY_CAP")

    def test_application_re_reads_current_profile_instead_of_using_an_external_stale_proposal(self) -> None:
        settings = _settings()
        engine = ResonancePolicyEngine(settings)
        evaluated_at = NOW
        signal = _signal(occurred_at_utc=evaluated_at)
        stale = engine.evaluate(
            identity_type=IdentityType.HUMAN,
            current_value=50,
            current_revision=0,
            signal=signal,
            history=ResonancePolicyHistory(0, 0, None, None),
            evaluated_at_utc=evaluated_at,
        )
        self.assertEqual(stale.proposed_value, 51)
        admin_result = self.repository.set_human_resonance(
            guild_id="10", user_id="20", new_value=68, expected_revision=0,
            actor_user_id="99", reason_code="CREATOR_REVIEW",
        )
        evaluated_at = admin_result.profile.updated_at_utc + timedelta(seconds=1)

        result = self._service(settings).process_signal(
            signal=signal,
            evaluated_at_utc=evaluated_at,
        )

        self.assertEqual(result.status, ResonancePolicyApplicationStatus.APPLIED)
        self.assertEqual(
            (
                result.profile.resonance_value,
                result.profile.revision,
                result.event.previous_value,
                result.event.new_value,
            ),
            (69, 2, 68, 69),
        )

    def test_same_signal_in_two_repositories_commits_once(self) -> None:
        self.repository.close()
        first_repository = SQLiteResonanceRepository(self.database_path)
        second_repository = SQLiteResonanceRepository(self.database_path)
        first_repository.initialize()
        second_repository.initialize()
        settings = _settings()
        signal = _signal()

        def process(repository: SQLiteResonanceRepository):
            return ResonancePolicyApplicationService(
                creator_user_id="99", default_human_resonance=50, settings=settings,
                policy_engine=ResonancePolicyEngine(settings), repository=repository,
            ).process_signal(signal=signal, evaluated_at_utc=NOW)

        try:
            with ThreadPoolExecutor(max_workers=2) as executor:
                results = tuple(executor.map(process, (first_repository, second_repository)))
            self.assertEqual(
                {result.status for result in results},
                {
                    ResonancePolicyApplicationStatus.APPLIED,
                    ResonancePolicyApplicationStatus.ALREADY_APPLIED,
                },
            )
            self.assertEqual(self._event_count(), 1)
        finally:
            first_repository.close()
            second_repository.close()

    def test_replay_after_a_later_profile_mutation_remains_idempotent(self) -> None:
        settings = _settings(positive_daily_cap=5)
        service = self._service(settings)
        signal = _signal()
        first = service.process_signal(signal=signal, evaluated_at_utc=NOW)
        later = service.process_signal(
            signal=_signal(occurred_at_utc=NOW + timedelta(hours=1)),
            evaluated_at_utc=NOW + timedelta(hours=1),
        )
        before_profile = self.repository.get_profile("10", "20")
        before_event_count = self._event_count()
        assert before_profile is not None

        replay = service.process_signal(signal=signal, evaluated_at_utc=NOW + timedelta(hours=2))

        self.assertEqual(replay.status, ResonancePolicyApplicationStatus.ALREADY_APPLIED)
        self.assertEqual(replay.event, first.event)
        self.assertEqual(replay.profile, before_profile)
        self.assertEqual(replay.profile.revision, 2)
        self.assertNotEqual(replay.profile.resonance_value, first.event.new_value)
        self.assertEqual(later.profile, before_profile)
        self.assertEqual(self.repository.get_profile("10", "20"), before_profile)
        self.assertEqual(self._event_count(), before_event_count)

    def test_utc_midnight_counts_today_while_previous_day_only_contributes_cooldown(self) -> None:
        midnight = NOW.replace(hour=0, minute=0, second=0, microsecond=0)
        settings = _settings(positive_daily_cap=1, positive_cooldown_seconds=3_600)
        service = self._service(settings)
        service.process_signal(
            signal=_signal(occurred_at_utc=midnight), evaluated_at_utc=midnight
        )
        same_day = service.process_signal(
            signal=_signal(occurred_at_utc=midnight + timedelta(hours=1)),
            evaluated_at_utc=midnight + timedelta(hours=1),
        )
        self.assertEqual(same_day.status, ResonancePolicyApplicationStatus.NO_CHANGE)
        self.assertEqual(same_day.proposal.reason.value, "POSITIVE_DAILY_CAP")

        self.repository.close()
        self._temporary_directory.cleanup()
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self._temporary_directory.name) / "persona.sqlite3"
        self.repository = SQLiteResonanceRepository(self.database_path)
        self.repository.initialize()
        service = self._service(settings)
        prior_day = midnight - timedelta(seconds=1)
        service.process_signal(signal=_signal(occurred_at_utc=prior_day), evaluated_at_utc=prior_day)
        next_day = service.process_signal(
            signal=_signal(occurred_at_utc=midnight + timedelta(hours=1)),
            evaluated_at_utc=midnight + timedelta(hours=1),
        )
        self.assertEqual(next_day.status, ResonancePolicyApplicationStatus.APPLIED)

    def test_different_signals_are_serialized_against_current_history(self) -> None:
        settings = _settings(positive_daily_cap=1, positive_cooldown_seconds=3_600)
        signals = (_signal(), _signal())

        def process(signal: ResonancePolicySignal):
            return self._service(settings).process_signal(signal=signal, evaluated_at_utc=NOW)

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = tuple(executor.map(process, signals))
        self.assertEqual(
            {result.status for result in results},
            {
                ResonancePolicyApplicationStatus.APPLIED,
                ResonancePolicyApplicationStatus.NO_CHANGE,
            },
        )
        profile = self.repository.get_profile("10", "20")
        assert profile is not None
        self.assertEqual((profile.resonance_value, profile.revision, self._event_count()), (51, 1, 1))

    def test_event_insert_failure_rolls_back_profile_creation(self) -> None:
        self.repository._connection.execute(  # type: ignore[union-attr]
            "CREATE TRIGGER fail_policy_event BEFORE INSERT ON resonance_events "
            "WHEN NEW.operation = 'POLICY_ADJUSTMENT' BEGIN SELECT RAISE(ABORT, 'blocked'); END"
        )
        with self.assertRaises(ResonanceRepositoryError):
            self._service().process_signal(signal=_signal(), evaluated_at_utc=NOW)
        self.assertIsNone(self.repository.get_profile("10", "20"))
        self.assertEqual(self._event_count(), 0)

    def test_result_validation_failure_rolls_back_profile_and_event(self) -> None:
        with patch(
            "services.persona.sqlite_resonance_repository.ResonancePolicyApplicationResult",
            side_effect=ValueError("forced result failure"),
        ):
            with self.assertRaises(ResonanceRepositoryError):
                self._service().process_signal(signal=_signal(), evaluated_at_utc=NOW)
        self.assertIsNone(self.repository.get_profile("10", "20"))
        self.assertEqual(self._event_count(), 0)
