"""Persistence protocol and safe errors for global chat runtime mode."""

from __future__ import annotations

from typing import Protocol

from services.persona.chat_runtime_mode_models import ChatRuntimeModeState


class ChatRuntimeModeRepositoryError(RuntimeError):
    """Raised when persisted chat runtime state is unavailable or invalid."""


class ChatRuntimeModeStateRepository(Protocol):
    def load(self) -> ChatRuntimeModeState:
        ...

    def save(self, state: ChatRuntimeModeState) -> None:
        ...
