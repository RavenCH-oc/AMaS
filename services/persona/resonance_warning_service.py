"""Authorization boundary for the optional, trusted warning-state machine."""

from __future__ import annotations

from services.config_loader import ResonanceWarningStateSettings
from services.persona.resonance_models import validate_discord_decimal_id
from services.persona.resonance_warning_models import (
    ResonanceWarningTransitionResult,
    ResonanceWarningTransitionStatus,
    TrustedWarningOccurrence,
    TrustedWarningResolution,
)
from services.persona.resonance_warning_repository import ResonanceWarningRepository
from services.persona.runtime_context import IdentityType


class ResonanceWarningStateService:
    """Permit only enabled, guild-scoped HUMAN warning transitions."""

    def __init__(
        self,
        *,
        creator_user_id: str,
        settings: ResonanceWarningStateSettings,
        repository: ResonanceWarningRepository,
    ) -> None:
        self._creator_user_id = validate_discord_decimal_id(
            creator_user_id,
            field_name="creator_user_id",
        )
        if not isinstance(settings, ResonanceWarningStateSettings):
            raise TypeError("settings must be ResonanceWarningStateSettings.")
        if not isinstance(repository, ResonanceWarningRepository):
            raise TypeError("repository must implement ResonanceWarningRepository.")
        self._settings = settings
        self._repository = repository

    def record_occurrence(
        self,
        *,
        identity_type: IdentityType,
        occurrence: TrustedWarningOccurrence,
    ) -> ResonanceWarningTransitionResult:
        blocked = self._preflight(identity_type=identity_type, user_id=occurrence.user_id)
        if blocked is not None:
            return blocked
        return self._repository.record_occurrence(
            occurrence=occurrence,
            active_window_seconds=self._settings.active_window_seconds,
        )

    def resolve_warning(
        self,
        *,
        identity_type: IdentityType,
        resolution: TrustedWarningResolution,
    ) -> ResonanceWarningTransitionResult:
        blocked = self._preflight(identity_type=identity_type, user_id=resolution.user_id)
        if blocked is not None:
            return blocked
        return self._repository.resolve_warning(resolution=resolution)

    def _preflight(
        self,
        *,
        identity_type: IdentityType,
        user_id: str,
    ) -> ResonanceWarningTransitionResult | None:
        if not self._settings.enabled:
            return ResonanceWarningTransitionResult(
                ResonanceWarningTransitionStatus.DISABLED,
                None,
                None,
            )
        if identity_type is not IdentityType.HUMAN or user_id == self._creator_user_id:
            return ResonanceWarningTransitionResult(
                ResonanceWarningTransitionStatus.UNSUPPORTED_IDENTITY,
                None,
                None,
            )
        return None
