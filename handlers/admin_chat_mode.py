"""Discord-free Creator-only controls for the global chat runtime mode."""

from __future__ import annotations

from datetime import datetime, timezone

from services.persona.chat_runtime_mode_service import ChatRuntimeModeService


class ChatRuntimeModeAdminAuthorizationError(PermissionError):
    """Raised when the configured Creator did not issue a mode command."""


class AdminChatModeHandler:
    def __init__(
        self, service: ChatRuntimeModeService, *, creator_user_id: int | None
    ) -> None:
        if not isinstance(service, ChatRuntimeModeService):
            raise TypeError("A chat runtime mode service is required.")
        self._service = service
        self._creator_user_id = creator_user_id

    def is_configured_creator(self, actor_user_id: str) -> bool:
        return self._creator_user_id is not None and actor_user_id == str(
            self._creator_user_id
        )

    def _require_creator(self, actor_user_id: str) -> None:
        if not self.is_configured_creator(actor_user_id):
            raise ChatRuntimeModeAdminAuthorizationError(
                "Only the configured Creator may use chat mode controls."
            )

    def set_assistant(self, actor_user_id: str):
        self._require_creator(actor_user_id)
        return self._service.set_assistant(
            actor_user_id=actor_user_id,
            changed_at_utc=datetime.now(timezone.utc),
        )

    def set_character(self, actor_user_id: str):
        self._require_creator(actor_user_id)
        return self._service.set_character(
            actor_user_id=actor_user_id,
            changed_at_utc=datetime.now(timezone.utc),
        )

    def status(self, actor_user_id: str):
        self._require_creator(actor_user_id)
        return self._service.get_resolution()
