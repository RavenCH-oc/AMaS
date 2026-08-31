"""Read-only, self-scoped public resonance inspection."""

from __future__ import annotations

from dataclasses import dataclass
import logging

from services.config_loader import PersonaSettings
from services.persona.resonance_models import validate_discord_decimal_id
from services.persona.resonance_repository import ResonanceRepository
from services.persona.runtime_context import IdentityType, ResonanceTier, resonance_tier_for


logger = logging.getLogger(__name__)


class ResonancePublicScopeError(ValueError):
    """Raised when a public self-query is outside a guild scope."""


class ResonancePublicActorError(ValueError):
    """Raised when a bot actor cannot safely use the HUMAN public route."""


class ResonancePublicUnavailableError(RuntimeError):
    """Raised when a trusted read-only resonance lookup cannot complete."""


@dataclass(frozen=True, slots=True)
class ResonancePublicInspection:
    """Minimal self-only data safe to present to an interaction requester."""

    identity_type: IdentityType
    resonance_value: int
    resonance_tier: ResonanceTier


class ResonancePublicService:
    """Read one existing guild HUMAN profile without creating durable state."""

    def __init__(self, *, persona: PersonaSettings, repository: ResonanceRepository) -> None:
        if persona.creator_user_id is None:
            raise ValueError("Public resonance queries require a configured Creator user ID.")
        if not persona.resonance_persistence.enabled:
            raise ValueError("Public resonance queries require enabled resonance persistence.")
        self._persona = persona
        self._repository = repository
        self._creator_user_id = str(persona.creator_user_id)

    def inspect_self(
        self,
        *,
        guild_id: str | None,
        user_id: str,
        user_is_bot: bool,
    ) -> ResonancePublicInspection:
        """Return effective self state using a non-mutating repository lookup."""
        if guild_id is None:
            raise ResonancePublicScopeError("Public resonance queries require a guild.")
        try:
            guild_id = validate_discord_decimal_id(guild_id, field_name="guild_id")
            user_id = validate_discord_decimal_id(user_id, field_name="user_id")
        except (TypeError, ValueError) as error:
            raise ResonancePublicScopeError("Public resonance query identity is invalid.") from error
        if type(user_is_bot) is not bool:
            raise TypeError("user_is_bot must be a boolean.")
        if user_is_bot:
            raise ResonancePublicActorError("Bot actors cannot use the HUMAN public route.")
        if user_id == self._creator_user_id:
            return ResonancePublicInspection(
                identity_type=IdentityType.CREATOR,
                resonance_value=100,
                resonance_tier=resonance_tier_for(IdentityType.CREATOR, 100),
            )
        try:
            profile = self._repository.get_profile(guild_id, user_id)
        except Exception as error:
            logger.error(
                "Public resonance lookup failed error_type=%s.", type(error).__name__
            )
            raise ResonancePublicUnavailableError(
                "Public resonance lookup is unavailable."
            ) from error
        if profile is None:
            value = self._persona.default_human_resonance
            return ResonancePublicInspection(
                identity_type=IdentityType.HUMAN,
                resonance_value=value,
                resonance_tier=resonance_tier_for(IdentityType.HUMAN, value),
            )
        if profile.identity_type is not IdentityType.HUMAN:
            logger.error("Public resonance lookup returned a non-HUMAN profile.")
            raise ResonancePublicUnavailableError(
                "Public resonance lookup returned an invalid identity."
            )
        return ResonancePublicInspection(
            identity_type=IdentityType.HUMAN,
            resonance_value=profile.resonance_value,
            resonance_tier=resonance_tier_for(IdentityType.HUMAN, profile.resonance_value),
        )
