"""Thread-safe global chat-mode state, availability gating, and degradation."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
import threading

from services.persona.chat_runtime_mode_models import (
    ChatRuntimeMode,
    ChatRuntimeModeDegradedReason,
    ChatRuntimeModeResolution,
    ChatRuntimeModeState,
    ChatRuntimeModeTransitionResult,
)
from services.persona.chat_runtime_mode_repository import ChatRuntimeModeStateRepository


logger = logging.getLogger(__name__)


class ChatRuntimeModeServiceError(RuntimeError):
    """Raised when a requested mode control transition cannot safely apply."""


class ChatRuntimeModeStateUnavailableError(ChatRuntimeModeServiceError):
    """The existing persisted state is invalid and must not be overwritten."""


class CharacterProviderUnavailableError(ChatRuntimeModeServiceError):
    """Character mode was requested without a constructed Character provider."""


class ChatRuntimeModeTemporalConflictError(ChatRuntimeModeServiceError):
    """A transition attempted to move persisted mode time backwards."""


def _validate_transition_inputs(actor_user_id: str, changed_at_utc: datetime) -> None:
    if not isinstance(actor_user_id, str) or not actor_user_id.isdecimal() or int(actor_user_id) <= 0:
        raise ValueError("Chat runtime mode actor must be a canonical Discord ID.")
    if (
        changed_at_utc.tzinfo is None
        or changed_at_utc.utcoffset() is None
        or changed_at_utc.utcoffset().total_seconds() != 0
    ):
        raise ValueError("Chat runtime mode transition time must be UTC.")


class ChatRuntimeModeService:
    """Own the persisted operator request and resolve the effective text route."""

    def __init__(
        self,
        repository: ChatRuntimeModeStateRepository,
        *,
        assistant_provider_available: bool,
        character_provider_available: bool,
    ) -> None:
        if type(assistant_provider_available) is not bool:
            raise TypeError("Assistant provider availability must be a boolean.")
        if type(character_provider_available) is not bool:
            raise TypeError("Character provider availability must be a boolean.")
        self._repository = repository
        self._assistant_provider_available = assistant_provider_available
        self._character_provider_available = character_provider_available
        self._lock = threading.RLock()
        try:
            self._state: ChatRuntimeModeState | None = repository.load()
            self._persisted_state_healthy = True
        except Exception as error:
            self._state = None
            self._persisted_state_healthy = False
            logger.error(
                "Chat runtime mode state invalid; using safe Assistant fallback error_type=%s.",
                type(error).__name__,
            )

    @property
    def character_provider_available(self) -> bool:
        return self._character_provider_available

    def get_resolution(self) -> ChatRuntimeModeResolution:
        with self._lock:
            if not self._persisted_state_healthy or self._state is None:
                return ChatRuntimeModeResolution(
                    state=None,
                    requested_mode=None,
                    effective_mode=ChatRuntimeMode.ASSISTANT,
                    character_provider_available=self._character_provider_available,
                    persisted_state_healthy=False,
                    degraded_reason=ChatRuntimeModeDegradedReason.PERSISTED_STATE_INVALID,
                )
            requested_mode = self._state.mode
            if (
                requested_mode is ChatRuntimeMode.CHARACTER
                and not self._character_provider_available
            ):
                return ChatRuntimeModeResolution(
                    state=self._state,
                    requested_mode=requested_mode,
                    effective_mode=ChatRuntimeMode.ASSISTANT,
                    character_provider_available=False,
                    persisted_state_healthy=True,
                    degraded_reason=(
                        ChatRuntimeModeDegradedReason.CHARACTER_PROVIDER_UNAVAILABLE
                    ),
                )
            return ChatRuntimeModeResolution(
                state=self._state,
                requested_mode=requested_mode,
                effective_mode=requested_mode,
                character_provider_available=self._character_provider_available,
                persisted_state_healthy=True,
                degraded_reason=None,
            )

    def set_assistant(
        self, *, actor_user_id: str, changed_at_utc: datetime
    ) -> ChatRuntimeModeTransitionResult:
        return self.set_mode(
            ChatRuntimeMode.ASSISTANT,
            actor_user_id=actor_user_id,
            changed_at_utc=changed_at_utc,
        )

    def set_character(
        self, *, actor_user_id: str, changed_at_utc: datetime
    ) -> ChatRuntimeModeTransitionResult:
        return self.set_mode(
            ChatRuntimeMode.CHARACTER,
            actor_user_id=actor_user_id,
            changed_at_utc=changed_at_utc,
        )

    def set_mode(
        self,
        mode: ChatRuntimeMode,
        *,
        actor_user_id: str,
        changed_at_utc: datetime,
    ) -> ChatRuntimeModeTransitionResult:
        if not isinstance(mode, ChatRuntimeMode):
            raise TypeError("Chat runtime mode is invalid.")
        _validate_transition_inputs(actor_user_id, changed_at_utc)
        changed_at_utc = changed_at_utc.astimezone(timezone.utc)
        with self._lock:
            if not self._persisted_state_healthy or self._state is None:
                raise ChatRuntimeModeStateUnavailableError(
                    "Persisted chat runtime mode is invalid and was not changed."
                )
            if mode is ChatRuntimeMode.CHARACTER and not self._character_provider_available:
                raise CharacterProviderUnavailableError(
                    "Character provider is unavailable; chat mode was not changed."
                )
            if mode is ChatRuntimeMode.ASSISTANT and not self._assistant_provider_available:
                raise ChatRuntimeModeServiceError("Assistant provider is unavailable.")
            current = self._state
            if current.changed_at_utc is not None and changed_at_utc < current.changed_at_utc:
                raise ChatRuntimeModeTemporalConflictError(
                    "Chat runtime mode transition time cannot move backwards."
                )
            if current.mode is mode:
                return ChatRuntimeModeTransitionResult(current, changed=False)
            next_state = ChatRuntimeModeState(
                mode=mode,
                revision=current.revision + 1,
                changed_at_utc=changed_at_utc,
                changed_by_user_id=actor_user_id,
            )
            try:
                self._repository.save(next_state)
            except Exception as error:
                raise ChatRuntimeModeServiceError(
                    "Chat runtime mode transition failed."
                ) from error
            self._state = next_state
            return ChatRuntimeModeTransitionResult(next_state, changed=True)
