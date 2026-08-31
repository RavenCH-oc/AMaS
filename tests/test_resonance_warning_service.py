"""Authorization tests for the detached warning-state service."""

from datetime import UTC, datetime
import unittest
from uuid import uuid4

from services.config_loader import ResonanceWarningStateSettings
from services.persona.resonance_warning_models import (
    ResonanceWarningEventSource,
    ResonanceWarningKind,
    ResonanceWarningTransitionResult,
    ResonanceWarningTransitionStatus,
    TrustedWarningOccurrence,
)
from services.persona.resonance_warning_service import ResonanceWarningStateService
from services.persona.runtime_context import IdentityType


NOW = datetime(2026, 8, 6, 4, 0, tzinfo=UTC)


class _CountingRepository:
    def __init__(self) -> None:
        self.calls = 0

    def get_warning_state(self, **_: object) -> None:
        return None

    def record_occurrence(self, **_: object) -> ResonanceWarningTransitionResult:
        self.calls += 1
        return ResonanceWarningTransitionResult(
            ResonanceWarningTransitionStatus.NO_ACTIVE_WARNING, None, None
        )

    def resolve_warning(self, **_: object) -> ResonanceWarningTransitionResult:
        self.calls += 1
        return ResonanceWarningTransitionResult(
            ResonanceWarningTransitionStatus.NO_ACTIVE_WARNING, None, None
        )

    def list_warning_events(self, **_: object) -> tuple[object, ...]:
        return ()

    def close(self) -> None:
        pass


def _occurrence(*, user_id: str = "200") -> TrustedWarningOccurrence:
    return TrustedWarningOccurrence(
        event_id=str(uuid4()),
        guild_id="100",
        user_id=user_id,
        warning_kind=ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF,
        source=ResonanceWarningEventSource.SYSTEM_DETERMINISTIC,
        occurred_at_utc=NOW,
    )


class ResonanceWarningStateServiceTests(unittest.TestCase):
    def test_disabled_service_does_not_call_repository(self) -> None:
        repository = _CountingRepository()
        service = ResonanceWarningStateService(
            creator_user_id="999",
            settings=ResonanceWarningStateSettings(enabled=False),
            repository=repository,
        )
        result = service.record_occurrence(
            identity_type=IdentityType.HUMAN, occurrence=_occurrence()
        )
        self.assertEqual(result.status, ResonanceWarningTransitionStatus.DISABLED)
        self.assertEqual(repository.calls, 0)

    def test_creator_ai_bot_and_non_human_do_not_call_repository(self) -> None:
        repository = _CountingRepository()
        service = ResonanceWarningStateService(
            creator_user_id="999",
            settings=ResonanceWarningStateSettings(enabled=True),
            repository=repository,
        )
        for identity, occurrence in (
            (IdentityType.CREATOR, _occurrence(user_id="999")),
            (IdentityType.AI_BOT, _occurrence()),
            (IdentityType.CREATOR, _occurrence()),
        ):
            with self.subTest(identity=identity):
                result = service.record_occurrence(identity_type=identity, occurrence=occurrence)
                self.assertEqual(result.status, ResonanceWarningTransitionStatus.UNSUPPORTED_IDENTITY)
        self.assertEqual(repository.calls, 0)

    def test_enabled_human_delegates_only_structured_event(self) -> None:
        repository = _CountingRepository()
        service = ResonanceWarningStateService(
            creator_user_id="999",
            settings=ResonanceWarningStateSettings(enabled=True, active_window_seconds=300),
            repository=repository,
        )
        service.record_occurrence(identity_type=IdentityType.HUMAN, occurrence=_occurrence())
        self.assertEqual(repository.calls, 1)
