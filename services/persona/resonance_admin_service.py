"""Creator-only, content-free administration of guild HUMAN resonance profiles."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from services.config_loader import PersonaSettings
from services.persona.resonance_models import (
    ResonanceAdminReasonCode,
    ResonanceEvent,
    ResonanceMutationResult,
    ResonanceOperation,
    ResonanceProfile,
    validate_discord_decimal_id,
)
from services.persona.resonance_repository import ResonanceRepository
from services.persona.runtime_context import IdentityType, ResonanceTier, resonance_tier_for


class ResonanceAdminAuthorizationError(PermissionError):
    """Raised before repository access when the actor is not the configured Creator."""


class ResonanceAdminScopeError(ValueError):
    """Raised when an administrative operation is outside a Discord guild scope."""


class ResonanceImmutableIdentityError(ValueError):
    """Raised when an operation attempts to mutate the configured Creator."""


class ResonanceAdminTargetError(ValueError):
    """Raised when a bot or non-HUMAN target cannot be administered safely."""


@dataclass(frozen=True, slots=True)
class ResonanceAdminAuditEntry:
    """One safe audit view that never exposes a raw actor Discord identifier."""

    event_id: str
    revision: int
    operation: str
    previous_value: int | None
    new_value: int
    actor: str
    reason_code: str
    created_at_utc: datetime


@dataclass(frozen=True, slots=True)
class ResonanceAdminInspection:
    """Content-free profile, event, and existing cadence state for administration."""

    guild_id: str
    user_id: str
    identity_type: IdentityType
    resonance_value: int
    resonance_tier: ResonanceTier
    revision: int | None
    stored: bool
    mutable: bool
    created_at_utc: datetime | None
    updated_at_utc: datetime | None
    most_recent_policy_event: ResonanceAdminAuditEntry | None
    last_relationship_evaluated_at_utc: datetime | None
    last_relationship_evaluated_exchange_id: str | None


@dataclass(frozen=True, slots=True)
class ResonanceAdminMutation:
    """Content-free summary of one committed Creator ADMIN_SET action."""

    guild_id: str
    user_id: str
    previous_value: int | None
    previous_tier: ResonanceTier | None
    new_value: int
    new_tier: ResonanceTier
    revision: int
    reason_code: ResonanceAdminReasonCode
    event_id: str
    updated_at_utc: datetime


@dataclass(frozen=True, slots=True)
class ResonanceAdminHistory:
    """Bounded audit entries plus the immutable-Creator history marker."""

    guild_id: str
    user_id: str
    immutable_identity: bool
    entries: tuple[ResonanceAdminAuditEntry, ...]


class ResonanceAdminService:
    """Re-authorize every Creator mutation before using the narrow repository API."""

    def __init__(self, *, persona: PersonaSettings, repository: ResonanceRepository) -> None:
        if persona.creator_user_id is None:
            raise ValueError("Resonance administration requires a configured Creator user ID.")
        self._persona = persona
        self._repository = repository
        self._creator_user_id = str(persona.creator_user_id)

    def is_configured_creator(self, actor_user_id: str) -> bool:
        """Return false for malformed IDs without leaking configured identity data."""
        try:
            return (
                validate_discord_decimal_id(actor_user_id, field_name="actor_user_id")
                == self._creator_user_id
            )
        except (TypeError, ValueError):
            return False

    def inspect_target(
        self,
        *,
        actor_user_id: str,
        guild_id: str | None,
        target_user_id: str,
        target_is_bot: bool,
    ) -> ResonanceAdminInspection:
        """Read one target without creating a profile or audit event."""
        guild_id, target_user_id = self._authorize_and_validate(
            actor_user_id=actor_user_id,
            guild_id=guild_id,
            target_user_id=target_user_id,
            target_is_bot=target_is_bot,
        )
        if target_user_id == self._creator_user_id:
            return ResonanceAdminInspection(
                guild_id=guild_id,
                user_id=target_user_id,
                identity_type=IdentityType.CREATOR,
                resonance_value=100,
                resonance_tier=resonance_tier_for(IdentityType.CREATOR, 100),
                revision=None,
                stored=False,
                mutable=False,
                created_at_utc=None,
                updated_at_utc=None,
                most_recent_policy_event=None,
                last_relationship_evaluated_at_utc=None,
                last_relationship_evaluated_exchange_id=None,
            )
        relationship_state = self._repository.get_relationship_evaluation_state(
            guild_id, target_user_id
        )
        events = self._repository.list_events(
            guild_id=guild_id, user_id=target_user_id, limit=20
        )
        policy_event = next(
            (
                item
                for item in events
                if item.operation is ResonanceOperation.POLICY_ADJUSTMENT
            ),
            None,
        )
        most_recent_policy_event = (
            self._audit_entry(policy_event) if policy_event is not None else None
        )
        profile = self._repository.get_profile(guild_id, target_user_id)
        if profile is None:
            return ResonanceAdminInspection(
                guild_id=guild_id,
                user_id=target_user_id,
                identity_type=IdentityType.HUMAN,
                resonance_value=self._persona.default_human_resonance,
                resonance_tier=resonance_tier_for(
                    IdentityType.HUMAN, self._persona.default_human_resonance
                ),
                revision=0,
                stored=False,
                mutable=True,
                created_at_utc=None,
                updated_at_utc=None,
                most_recent_policy_event=most_recent_policy_event,
                last_relationship_evaluated_at_utc=(
                    relationship_state.last_evaluated_at_utc
                    if relationship_state is not None
                    else None
                ),
                last_relationship_evaluated_exchange_id=(
                    relationship_state.last_evaluated_exchange_id
                    if relationship_state is not None
                    else None
                ),
            )
        self._require_human_profile(profile)
        return self._inspection_from_profile(
            profile,
            most_recent_policy_event=most_recent_policy_event,
            last_relationship_evaluated_at_utc=(
                relationship_state.last_evaluated_at_utc
                if relationship_state is not None
                else None
            ),
            last_relationship_evaluated_exchange_id=(
                relationship_state.last_evaluated_exchange_id
                if relationship_state is not None
                else None
            ),
        )

    def set_target_resonance(
        self,
        *,
        actor_user_id: str,
        guild_id: str | None,
        target_user_id: str,
        target_is_bot: bool,
        new_value: int,
        expected_revision: int,
        reason_code: ResonanceAdminReasonCode | str,
    ) -> ResonanceAdminMutation:
        """Apply exactly one revisioned HUMAN ADMIN_SET operation."""
        guild_id, target_user_id = self._authorize_and_validate(
            actor_user_id=actor_user_id,
            guild_id=guild_id,
            target_user_id=target_user_id,
            target_is_bot=target_is_bot,
        )
        if target_user_id == self._creator_user_id:
            raise ResonanceImmutableIdentityError("The configured Creator resonance is immutable.")
        if type(new_value) is not int or not 15 <= new_value <= 80:
            raise ValueError("new_value must be a HUMAN resonance integer from 15 through 80.")
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError("expected_revision must be a non-negative integer.")
        try:
            normalized_reason = ResonanceAdminReasonCode(reason_code)
        except (TypeError, ValueError) as error:
            raise ValueError("reason_code must be an approved resonance admin reason code.") from error

        existing = self._repository.get_profile(guild_id, target_user_id)
        if existing is not None:
            self._require_human_profile(existing)
        mutation = self._repository.set_human_resonance(
            guild_id=guild_id,
            user_id=target_user_id,
            new_value=new_value,
            expected_revision=expected_revision,
            actor_user_id=self._creator_user_id,
            reason_code=normalized_reason.value,
        )
        return self._mutation_from_result(mutation)

    def list_target_events(
        self,
        *,
        actor_user_id: str,
        guild_id: str | None,
        target_user_id: str,
        target_is_bot: bool,
        limit: int = 10,
    ) -> ResonanceAdminHistory:
        """Return bounded target history with actor IDs replaced by safe labels."""
        guild_id, target_user_id = self._authorize_and_validate(
            actor_user_id=actor_user_id,
            guild_id=guild_id,
            target_user_id=target_user_id,
            target_is_bot=target_is_bot,
        )
        if type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError("limit must be an integer from 1 through 20.")
        if target_user_id == self._creator_user_id:
            return ResonanceAdminHistory(
                guild_id=guild_id,
                user_id=target_user_id,
                immutable_identity=True,
                entries=(),
            )
        profile = self._repository.get_profile(guild_id, target_user_id)
        if profile is not None:
            self._require_human_profile(profile)
        return ResonanceAdminHistory(
            guild_id=guild_id,
            user_id=target_user_id,
            immutable_identity=False,
            entries=tuple(
                self._audit_entry(event)
                for event in self._repository.list_events(
                    guild_id=guild_id,
                    user_id=target_user_id,
                    limit=limit,
                )
            ),
        )

    def _authorize_and_validate(
        self,
        *,
        actor_user_id: str,
        guild_id: str | None,
        target_user_id: str,
        target_is_bot: bool,
    ) -> tuple[str, str]:
        actor_user_id = validate_discord_decimal_id(actor_user_id, field_name="actor_user_id")
        if actor_user_id != self._creator_user_id:
            raise ResonanceAdminAuthorizationError(
                "Only the configured Creator may administer resonance."
            )
        if guild_id is None:
            raise ResonanceAdminScopeError("Resonance administration requires a guild scope.")
        guild_id = validate_discord_decimal_id(guild_id, field_name="guild_id")
        target_user_id = validate_discord_decimal_id(target_user_id, field_name="target_user_id")
        if target_is_bot:
            raise ResonanceAdminTargetError("Bot targets cannot be administered as HUMAN profiles.")
        return guild_id, target_user_id

    @staticmethod
    def _require_human_profile(profile: ResonanceProfile) -> None:
        if profile.identity_type is not IdentityType.HUMAN:
            raise ResonanceAdminTargetError("Only HUMAN resonance profiles can be administered.")

    @staticmethod
    def _inspection_from_profile(
        profile: ResonanceProfile,
        *,
        most_recent_policy_event: ResonanceAdminAuditEntry | None,
        last_relationship_evaluated_at_utc: datetime | None,
        last_relationship_evaluated_exchange_id: str | None,
    ) -> ResonanceAdminInspection:
        return ResonanceAdminInspection(
            guild_id=profile.guild_id,
            user_id=profile.user_id,
            identity_type=profile.identity_type,
            resonance_value=profile.resonance_value,
            resonance_tier=resonance_tier_for(profile.identity_type, profile.resonance_value),
            revision=profile.revision,
            stored=True,
            mutable=True,
            created_at_utc=profile.created_at_utc,
            updated_at_utc=profile.updated_at_utc,
            most_recent_policy_event=most_recent_policy_event,
            last_relationship_evaluated_at_utc=last_relationship_evaluated_at_utc,
            last_relationship_evaluated_exchange_id=last_relationship_evaluated_exchange_id,
        )

    @staticmethod
    def _mutation_from_result(mutation: ResonanceMutationResult) -> ResonanceAdminMutation:
        event = mutation.event
        return ResonanceAdminMutation(
            guild_id=mutation.profile.guild_id,
            user_id=mutation.profile.user_id,
            previous_value=event.previous_value,
            previous_tier=(
                resonance_tier_for(IdentityType.HUMAN, event.previous_value)
                if event.previous_value is not None
                else None
            ),
            new_value=mutation.profile.resonance_value,
            new_tier=resonance_tier_for(
                IdentityType.HUMAN, mutation.profile.resonance_value
            ),
            revision=mutation.profile.revision,
            reason_code=ResonanceAdminReasonCode(event.reason_code),
            event_id=event.event_id,
            updated_at_utc=mutation.profile.updated_at_utc,
        )

    def _audit_entry(self, event: ResonanceEvent) -> ResonanceAdminAuditEntry:
        return ResonanceAdminAuditEntry(
            event_id=event.event_id,
            revision=event.revision,
            operation=event.operation.value,
            previous_value=event.previous_value,
            new_value=event.new_value,
            actor=("CREATOR" if event.actor_user_id == self._creator_user_id else event.actor_type.value),
            reason_code=(
                event.reason_code.value
                if isinstance(event.reason_code, ResonanceAdminReasonCode)
                else event.reason_code
            ),
            created_at_utc=event.created_at_utc,
        )
