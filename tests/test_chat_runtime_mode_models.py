"""Unit tests for global chat-runtime mode value objects."""

from datetime import datetime, timezone
import unittest

from services.persona.chat_runtime_mode_models import (
    ChatRuntimeMode,
    ChatRuntimeModeDegradedReason,
    ChatRuntimeModeResolution,
    ChatRuntimeModeState,
)


NOW = datetime(2026, 8, 28, tzinfo=timezone.utc)


class ChatRuntimeModeModelTests(unittest.TestCase):
    def test_initial_state_is_assistant_only(self) -> None:
        state = ChatRuntimeModeState(ChatRuntimeMode.ASSISTANT, 0, None, None)

        self.assertIs(state.mode, ChatRuntimeMode.ASSISTANT)

    def test_initial_character_state_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ChatRuntimeModeState(ChatRuntimeMode.CHARACTER, 0, None, None)

    def test_persisted_transition_requires_safe_metadata(self) -> None:
        with self.assertRaises(ValueError):
            ChatRuntimeModeState(ChatRuntimeMode.CHARACTER, 1, NOW, None)

    def test_degraded_character_resolution_keeps_requested_state(self) -> None:
        state = ChatRuntimeModeState(ChatRuntimeMode.CHARACTER, 2, NOW, "42")

        resolution = ChatRuntimeModeResolution(
            state=state,
            requested_mode=ChatRuntimeMode.CHARACTER,
            effective_mode=ChatRuntimeMode.ASSISTANT,
            character_provider_available=False,
            persisted_state_healthy=True,
            degraded_reason=ChatRuntimeModeDegradedReason.CHARACTER_PROVIDER_UNAVAILABLE,
        )

        self.assertIs(resolution.requested_mode, ChatRuntimeMode.CHARACTER)
        self.assertIs(resolution.effective_mode, ChatRuntimeMode.ASSISTANT)


if __name__ == "__main__":
    unittest.main()
