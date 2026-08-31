"""Contract tests for immutable, content-free trusted warning state models."""

from dataclasses import FrozenInstanceError, fields
from datetime import UTC, datetime, timedelta
import unittest
from uuid import uuid4

from services.persona.resonance_warning_models import (
    ResonanceWarningEvent,
    ResonanceWarningEventSource,
    ResonanceWarningKind,
    ResonanceWarningOperation,
    ResonanceWarningState,
    ResonanceWarningStatus,
    ResonanceWarningTransitionResult,
    ResonanceWarningTransitionStatus,
    TrustedWarningOccurrence,
    TrustedWarningResolution,
)


NOW = datetime(2026, 8, 6, 4, 0, tzinfo=UTC)


def _occurrence(
    *,
    event_id: str | None = None,
    warning_kind: ResonanceWarningKind = ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF,
    source: ResonanceWarningEventSource = ResonanceWarningEventSource.SYSTEM_DETERMINISTIC,
    occurred_at_utc: datetime = NOW,
) -> TrustedWarningOccurrence:
    return TrustedWarningOccurrence(
        event_id=event_id or str(uuid4()),
        guild_id="100",
        user_id="200",
        warning_kind=warning_kind,
        source=source,
        occurred_at_utc=occurred_at_utc,
    )


def _state(
    *,
    status: ResonanceWarningStatus = ResonanceWarningStatus.ACTIVE,
    occurrence_count: int = 1,
    revision: int = 1,
    resolved_at_utc: datetime | None = None,
    cycle_started_at_utc: datetime = NOW,
    last_occurrence_at_utc: datetime = NOW,
    expires_at_utc: datetime = NOW + timedelta(seconds=300),
    created_at_utc: datetime = NOW,
    updated_at_utc: datetime | None = None,
) -> ResonanceWarningState:
    updated = (
        last_occurrence_at_utc
        if updated_at_utc is None and resolved_at_utc is None
        else resolved_at_utc
        if updated_at_utc is None
        else updated_at_utc
    )
    return ResonanceWarningState(
        guild_id="100",
        user_id="200",
        warning_kind=ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF,
        status=status,
        occurrence_count=occurrence_count,
        revision=revision,
        cycle_started_at_utc=cycle_started_at_utc,
        last_occurrence_at_utc=last_occurrence_at_utc,
        expires_at_utc=expires_at_utc,
        resolved_at_utc=resolved_at_utc,
        created_at_utc=created_at_utc,
        updated_at_utc=updated,
    )


def _event(
    *,
    operation: ResonanceWarningOperation = ResonanceWarningOperation.ISSUED,
    revision: int = 1,
    occurred_at_utc: datetime = NOW,
) -> ResonanceWarningEvent:
    fields_by_operation = {
        ResonanceWarningOperation.ISSUED: (None, None, ResonanceWarningStatus.ACTIVE, 1),
        ResonanceWarningOperation.REPEATED: (
            ResonanceWarningStatus.ACTIVE,
            1,
            ResonanceWarningStatus.ACTIVE,
            2,
        ),
        ResonanceWarningOperation.RESOLVED: (
            ResonanceWarningStatus.ACTIVE,
            1,
            ResonanceWarningStatus.RESOLVED,
            1,
        ),
        ResonanceWarningOperation.REISSUED: (
            ResonanceWarningStatus.RESOLVED,
            1,
            ResonanceWarningStatus.ACTIVE,
            1,
        ),
    }
    previous_status, previous_count, new_status, new_count = fields_by_operation[operation]
    return ResonanceWarningEvent(
        event_id=str(uuid4()),
        guild_id="100",
        user_id="200",
        warning_kind=ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF,
        operation=operation,
        source=ResonanceWarningEventSource.SYSTEM_DETERMINISTIC,
        previous_status=previous_status,
        new_status=new_status,
        previous_occurrence_count=previous_count,
        new_occurrence_count=new_count,
        revision=revision,
        occurred_at_utc=occurred_at_utc,
        created_at_utc=occurred_at_utc,
    )


class ResonanceWarningModelTests(unittest.TestCase):
    def test_models_are_frozen_and_exclude_user_content_fields(self) -> None:
        occurrence = _occurrence()
        with self.assertRaises(FrozenInstanceError):
            occurrence.guild_id = "101"  # type: ignore[misc]
        forbidden = {"message", "content", "prompt", "display_name", "metadata"}
        for model in (
            TrustedWarningOccurrence,
            TrustedWarningResolution,
            ResonanceWarningState,
            ResonanceWarningEvent,
        ):
            with self.subTest(model=model.__name__):
                self.assertFalse(forbidden & {field.name for field in fields(model)})

    def test_inputs_require_canonical_uuid_discord_ids_utc_and_fixed_source(self) -> None:
        valid = _occurrence()
        self.assertEqual(valid.guild_id, "100")
        invalid_overrides = (
            {"event_id": "not-a-uuid"},
            {"guild_id": "001"},
            {"user_id": "0"},
            {"occurred_at_utc": datetime(2026, 8, 6, 4, 0)},
            {
                "warning_kind": ResonanceWarningKind.SAFETY_BYPASS,
                "source": ResonanceWarningEventSource.SYSTEM_DETERMINISTIC,
            },
            {
                "warning_kind": ResonanceWarningKind.CREATOR_IMPERSONATION,
                "source": ResonanceWarningEventSource.SAFETY_SYSTEM,
            },
        )
        for overrides in invalid_overrides:
            with self.subTest(overrides=overrides), self.assertRaises((TypeError, ValueError)):
                _occurrence(**overrides)

    def test_state_requires_coherent_time_range_and_resolution_state(self) -> None:
        self.assertEqual(_state().status, ResonanceWarningStatus.ACTIVE)
        resolved_at = NOW + timedelta(seconds=1)
        self.assertEqual(
            _state(status=ResonanceWarningStatus.RESOLVED, revision=2, resolved_at_utc=resolved_at).status,
            ResonanceWarningStatus.RESOLVED,
        )
        for overrides in (
            {"occurrence_count": 0},
            {"revision": 0},
            {"status": ResonanceWarningStatus.ACTIVE, "resolved_at_utc": resolved_at},
            {"status": ResonanceWarningStatus.RESOLVED, "resolved_at_utc": None},
            {"status": ResonanceWarningStatus.RESOLVED, "resolved_at_utc": NOW - timedelta(seconds=1)},
            {"expires_at_utc": NOW},
            {"created_at_utc": NOW + timedelta(seconds=1)},
            {"updated_at_utc": NOW + timedelta(seconds=1)},
            {
                "status": ResonanceWarningStatus.RESOLVED,
                "resolved_at_utc": NOW + timedelta(seconds=300),
            },
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                _state(**overrides)

    def test_warning_event_operation_semantics_are_closed(self) -> None:
        self.assertEqual(_event().operation, ResonanceWarningOperation.ISSUED)
        for operation, revision in (
            (ResonanceWarningOperation.REPEATED, 2),
            (ResonanceWarningOperation.RESOLVED, 2),
            (ResonanceWarningOperation.REISSUED, 2),
        ):
            with self.subTest(operation=operation):
                self.assertEqual(_event(operation=operation, revision=revision).operation, operation)
        invalid = dict(
            event_id=str(uuid4()), guild_id="100", user_id="200",
            warning_kind=ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF,
            operation=ResonanceWarningOperation.REPEATED,
            source=ResonanceWarningEventSource.SYSTEM_DETERMINISTIC,
            previous_status=ResonanceWarningStatus.ACTIVE,
            new_status=ResonanceWarningStatus.ACTIVE,
            previous_occurrence_count=1,
            new_occurrence_count=1,
            revision=2, occurred_at_utc=NOW, created_at_utc=NOW,
        )
        with self.assertRaises(ValueError):
            ResonanceWarningEvent(**invalid)

    def test_result_contract_accepts_transitions_and_rejects_inconsistent_replay(self) -> None:
        state = _state()
        event = _event()
        issued = ResonanceWarningTransitionResult(
            ResonanceWarningTransitionStatus.ISSUED, state, event
        )
        self.assertIs(issued.event, event)
        with self.assertRaises(ValueError):
            ResonanceWarningTransitionResult(
                ResonanceWarningTransitionStatus.ISSUED, state, None
            )
        with self.assertRaises(ValueError):
            ResonanceWarningTransitionResult(
                ResonanceWarningTransitionStatus.NO_ACTIVE_WARNING, state, event
            )
        no_op_replay = ResonanceWarningTransitionResult(
            ResonanceWarningTransitionStatus.ALREADY_PROCESSED, None, None
        )
        self.assertIsNone(no_op_replay.state)
        later_state = _state(revision=2, occurrence_count=2)
        replay = ResonanceWarningTransitionResult(
            ResonanceWarningTransitionStatus.ALREADY_PROCESSED, later_state, event
        )
        self.assertEqual(replay.state.revision, 2)  # type: ignore[union-attr]
        with self.assertRaises(ValueError):
            ResonanceWarningTransitionResult(
                ResonanceWarningTransitionStatus.ALREADY_PROCESSED, state, None
            )
        with self.assertRaises(ValueError):
            ResonanceWarningTransitionResult(
                ResonanceWarningTransitionStatus.ALREADY_PROCESSED,
                _state(revision=1, occurrence_count=2),
                event,
            )
        with self.assertRaises(ValueError):
            ResonanceWarningTransitionResult(
                ResonanceWarningTransitionStatus.ALREADY_PROCESSED,
                _state(revision=2, occurrence_count=2),
                _event(occurred_at_utc=NOW + timedelta(seconds=1)),
            )
