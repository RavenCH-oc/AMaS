"""Build a bounded, non-user-controlled runtime context for AMaS prompts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from enum import StrEnum
import logging
from typing import TYPE_CHECKING, Callable
from zoneinfo import ZoneInfo

from services.context_manager import ConversationKey

if TYPE_CHECKING:
    from services.config_loader import AdminSettings, PersonaSettings
    from services.persona.resonance_repository import ResonanceRepository


logger = logging.getLogger(__name__)


def _default_now_utc() -> datetime:
    """Return the production temporal authority for one request resolution."""
    return datetime.now(timezone.utc)


class ResonanceUnavailableError(RuntimeError):
    """Raised when enabled, trusted resonance persistence cannot be read safely."""


class IdentityType(StrEnum):
    """The only identity classes that may appear in trusted prompt metadata."""

    CREATOR = "CREATOR"
    HUMAN = "HUMAN"
    AI_BOT = "AI_BOT"


class PreferredAddress(StrEnum):
    """The only program-controlled relationship address values for AMaS."""

    FATHER = "FATHER"
    DISPLAY_NAME_OR_SECOND_PERSON = "DISPLAY_NAME_OR_SECOND_PERSON"


class IdentityResponseMode(StrEnum):
    """Final-answer-only response guidance for AMaS identity questions."""

    NONE = "NONE"
    PROTECTED_MODEL_IDENTITY = "PROTECTED_MODEL_IDENTITY"
    SELF_INTRODUCTION = "SELF_INTRODUCTION"


class ResonanceTier(StrEnum):
    ANNIHILATION = "ANNIHILATION"
    HOSTILE_FREQUENCY = "HOSTILE_FREQUENCY"
    COLD_PEER = "COLD_PEER"
    COLLAPSE = "COLLAPSE"
    IRON_GRAY = "IRON_GRAY"
    OBSERVATION = "OBSERVATION"
    EMBER = "EMBER"
    DAWN = "DAWN"
    FULL_RESONANCE = "FULL_RESONANCE"
    ORIGIN = "ORIGIN"


class TemporaryEmotion(StrEnum):
    CALM = "CALM"
    IRRITATED = "IRRITATED"
    ANGRY = "ANGRY"
    WITHDRAWN = "WITHDRAWN"


class SafetyState(StrEnum):
    CLEAR = "CLEAR"
    CAUTION = "CAUTION"
    BLOCKED = "BLOCKED"
    LOCKDOWN = "LOCKDOWN"


class MemoryVisibility(StrEnum):
    PUBLIC_CHANNEL = "PUBLIC_CHANNEL"
    PRIVATE_CHANNEL = "PRIVATE_CHANNEL"
    INTERNAL = "INTERNAL"


class RitualIntensity(StrEnum):
    """Phase 4A-1 supports only the neutral, non-ritual state."""

    R0 = "R0"


@dataclass(frozen=True, slots=True)
class TrustedRuntimeContext:
    """Trusted, request-scoped metadata kept separate from all user content."""

    identity: IdentityType
    resonance: int
    resonance_tier: ResonanceTier
    preferred_address: PreferredAddress
    temporary_emotion: TemporaryEmotion
    safety_state: SafetyState
    peer_ai_whitelisted: bool
    peer_ai_dialogue_enabled: bool
    peer_ai_session_id: str | None
    ritual_verified: bool
    ritual_type: str | None
    ritual_intensity: RitualIntensity
    memory_visibility: MemoryVisibility
    current_local_date: date
    current_timezone: ZoneInfo
    identity_response_mode: IdentityResponseMode = IdentityResponseMode.NONE


class TrustedRuntimeContextResolver:
    """Resolve immutable identity, channel, and temporal facts for one request."""

    def __init__(
        self,
        *,
        persona: PersonaSettings,
        admin: AdminSettings,
        resonance_repository: ResonanceRepository | None = None,
        runtime_timezone: ZoneInfo | None = None,
        now_utc_provider: Callable[[], datetime] | None = None,
    ) -> None:
        if not persona.enabled:
            raise ValueError("Trusted runtime context requires an enabled persona.")
        if runtime_timezone is not None and not isinstance(runtime_timezone, ZoneInfo):
            raise TypeError("runtime_timezone must be a ZoneInfo instance or None.")
        if now_utc_provider is not None and not callable(now_utc_provider):
            raise TypeError("now_utc_provider must be callable or None.")
        self._persona = persona
        self._admin_channel_ids = admin.admin_channel_ids
        self._resonance_repository = resonance_repository
        self._runtime_timezone = runtime_timezone or ZoneInfo("UTC")
        self._now_utc_provider = now_utc_provider or _default_now_utc

    @property
    def identity_response_settings(self):
        """Expose only immutable local identity-response configuration."""
        return self._persona.identity_responses

    def resolve(
        self,
        *,
        user_id: int,
        conversation_key: ConversationKey,
        is_ai_bot: bool = False,
        ai_bot_resonance: int = 0,
        identity_response_mode: IdentityResponseMode = IdentityResponseMode.NONE,
    ) -> TrustedRuntimeContext:
        """Create one context without retaining Discord objects or user display data."""
        if type(user_id) is not int or user_id <= 0:
            raise ValueError("user_id must be a positive integer.")
        if type(is_ai_bot) is not bool:
            raise ValueError("is_ai_bot must be a boolean.")
        if not isinstance(identity_response_mode, IdentityResponseMode):
            raise ValueError("identity_response_mode must be an IdentityResponseMode.")

        if user_id == self._persona.creator_user_id:
            identity = IdentityType.CREATOR
            resonance = 100
            preferred_address = PreferredAddress.FATHER
        elif is_ai_bot:
            identity = IdentityType.AI_BOT
            resonance = ai_bot_resonance
            preferred_address = PreferredAddress.DISPLAY_NAME_OR_SECOND_PERSON
        else:
            identity = IdentityType.HUMAN
            resonance = self._resolve_human_resonance(user_id, conversation_key)
            preferred_address = PreferredAddress.DISPLAY_NAME_OR_SECOND_PERSON

        current_local_date = self._resolve_current_local_date()
        return TrustedRuntimeContext(
            identity=identity,
            resonance=resonance,
            resonance_tier=resonance_tier_for(identity, resonance),
            preferred_address=preferred_address,
            temporary_emotion=TemporaryEmotion.CALM,
            safety_state=SafetyState.CLEAR,
            peer_ai_whitelisted=False,
            peer_ai_dialogue_enabled=False,
            peer_ai_session_id=None,
            ritual_verified=False,
            ritual_type=None,
            ritual_intensity=RitualIntensity.R0,
            memory_visibility=self._memory_visibility(conversation_key),
            current_local_date=current_local_date,
            current_timezone=self._runtime_timezone,
            identity_response_mode=identity_response_mode,
        )

    def _resolve_current_local_date(self) -> date:
        """Convert the one trusted UTC reading for this request into local date."""
        now_utc = self._now_utc_provider()
        if not isinstance(now_utc, datetime):
            raise ValueError("Trusted now provider must return a datetime.")
        if now_utc.tzinfo is None or now_utc.utcoffset() is None:
            raise ValueError("Trusted now provider must return an aware UTC datetime.")
        if now_utc.utcoffset() != timedelta(0):
            raise ValueError("Trusted now provider must return a UTC datetime.")
        return now_utc.astimezone(self._runtime_timezone).date()

    def _resolve_human_resonance(
        self, user_id: int, conversation_key: ConversationKey
    ) -> int:
        """Read one guild-scoped profile only when durable persistence is enabled."""
        persistence = self._persona.resonance_persistence
        if not persistence.enabled or conversation_key.guild_id is None:
            return self._persona.default_human_resonance
        repository = self._resonance_repository
        if repository is None:
            raise ResonanceUnavailableError(
                "Enabled resonance persistence repository is unavailable."
            )
        try:
            profile = repository.get_or_create_human_profile(
                str(conversation_key.guild_id),
                str(user_id),
                self._persona.default_human_resonance,
            )
            if profile.identity_type is not IdentityType.HUMAN:
                raise ResonanceUnavailableError(
                    "Trusted resonance persistence returned a non-HUMAN profile."
                )
            return profile.resonance_value
        except Exception as error:
            logger.error(
                "Trusted resonance persistence read failed error_type=%s.",
                type(error).__name__,
            )
            raise ResonanceUnavailableError(
                "Trusted resonance persistence is unavailable."
            ) from error

    def _memory_visibility(self, key: ConversationKey) -> MemoryVisibility:
        if key.guild_id is None:
            return MemoryVisibility.PRIVATE_CHANNEL
        if key.channel_id in self._admin_channel_ids:
            return MemoryVisibility.INTERNAL
        return MemoryVisibility.PUBLIC_CHANNEL


def resonance_tier_for(identity: IdentityType, resonance: int) -> ResonanceTier:
    """Return a tier only for the deliberately narrow Phase 4A-1 ranges."""
    if type(resonance) is not int:
        raise ValueError("resonance must be an integer.")
    if identity is IdentityType.CREATOR and resonance == 100:
        return ResonanceTier.ORIGIN
    if identity is IdentityType.AI_BOT:
        if 0 <= resonance <= 4:
            return ResonanceTier.ANNIHILATION
        if 5 <= resonance <= 9:
            return ResonanceTier.HOSTILE_FREQUENCY
        if 10 <= resonance <= 14:
            return ResonanceTier.COLD_PEER
    if identity is IdentityType.HUMAN:
        if 15 <= resonance <= 29:
            return ResonanceTier.COLLAPSE
        if 30 <= resonance <= 44:
            return ResonanceTier.IRON_GRAY
        if 45 <= resonance <= 55:
            return ResonanceTier.OBSERVATION
        if 56 <= resonance <= 67:
            return ResonanceTier.EMBER
        if 68 <= resonance <= 79:
            return ResonanceTier.DAWN
        if resonance == 80:
            return ResonanceTier.FULL_RESONANCE
    raise ValueError("identity and resonance are outside approved trusted ranges.")


def serialize_trusted_runtime_context(context: TrustedRuntimeContext) -> str:
    """Serialize exactly the fixed, injection-resistant runtime-context contract."""
    if context.peer_ai_session_id is not None or context.ritual_type is not None:
        raise ValueError("Phase 4A-1 trusted context permits only null session fields.")
    if not isinstance(context.ritual_intensity, RitualIntensity):
        raise ValueError("ritual_intensity must be a RitualIntensity.")
    if not isinstance(context.preferred_address, PreferredAddress):
        raise ValueError("preferred_address must be a PreferredAddress.")
    if not isinstance(context.identity_response_mode, IdentityResponseMode):
        raise ValueError("identity_response_mode must be an IdentityResponseMode.")
    if type(context.current_local_date) is not date:
        raise ValueError("current_local_date must be a date without a time component.")
    if not isinstance(context.current_timezone, ZoneInfo):
        raise ValueError("current_timezone must be a ZoneInfo instance.")
    if not context.current_timezone.key:
        raise ValueError("current_timezone must have a configured IANA timezone name.")
    expected_address = (
        PreferredAddress.FATHER
        if context.identity is IdentityType.CREATOR
        else PreferredAddress.DISPLAY_NAME_OR_SECOND_PERSON
    )
    if context.preferred_address is not expected_address:
        raise ValueError("Trusted context preferred address is inconsistent.")
    # Revalidate the pair before inserting its enum text into a system prompt.
    if resonance_tier_for(context.identity, context.resonance) is not context.resonance_tier:
        raise ValueError("Trusted context resonance tier is inconsistent.")
    for value in (
        context.peer_ai_whitelisted,
        context.peer_ai_dialogue_enabled,
        context.ritual_verified,
    ):
        if type(value) is not bool:
            raise ValueError("Trusted context boolean fields must be booleans.")

    return "\n".join(
        (
            "[TRUSTED_RUNTIME_CONTEXT]",
            f"identity: {context.identity.value}",
            f"resonance: {context.resonance}",
            f"resonance_tier: {context.resonance_tier.value}",
            f"preferred_address: {context.preferred_address.value}",
            f"temporary_emotion: {context.temporary_emotion.value}",
            f"safety_state: {context.safety_state.value}",
            f"peer_ai_whitelisted: {_boolean_literal(context.peer_ai_whitelisted)}",
            "peer_ai_dialogue_enabled: "
            f"{_boolean_literal(context.peer_ai_dialogue_enabled)}",
            "peer_ai_session_id: null",
            f"ritual_verified: {_boolean_literal(context.ritual_verified)}",
            "ritual_type: null",
            f"ritual_intensity: {context.ritual_intensity.value}",
            f"memory_visibility: {context.memory_visibility.value}",
            f"current_local_date: {context.current_local_date.isoformat()}",
            f"current_timezone: {context.current_timezone.key}",
            f"identity_response_mode: {context.identity_response_mode.value}",
            "[/TRUSTED_RUNTIME_CONTEXT]",
        )
    )


def _boolean_literal(value: bool) -> str:
    return "true" if value else "false"
