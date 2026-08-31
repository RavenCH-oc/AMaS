"""Atomic JSON persistence for the global chat runtime mode."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
import threading
import uuid

from services.persona.chat_runtime_mode_models import (
    ChatRuntimeMode,
    ChatRuntimeModeState,
)
from services.persona.chat_runtime_mode_repository import ChatRuntimeModeRepositoryError


class FileChatRuntimeModeRepository:
    """Persist one validated chat-mode snapshot without repairing bad state."""

    _SCHEMA_VERSION = 1
    _FIELDS = {
        "schema_version",
        "mode",
        "revision",
        "changed_at_utc",
        "changed_by_user_id",
    }

    def __init__(self, path: Path) -> None:
        if not isinstance(path, Path) or not path.is_absolute():
            raise ValueError("Chat runtime mode repository path must be absolute.")
        self._path = path
        self._lock = threading.RLock()

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> ChatRuntimeModeState:
        with self._lock:
            if not self._path.exists():
                return ChatRuntimeModeState(ChatRuntimeMode.ASSISTANT, 0, None, None)
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict) or set(raw) != self._FIELDS:
                    raise ValueError("invalid state object")
                if raw["schema_version"] != self._SCHEMA_VERSION:
                    raise ValueError("unsupported state schema")
                if type(raw["revision"]) is not int or raw["revision"] < 1:
                    raise ValueError("persisted chat runtime state must have revision >= 1")
                raw_changed_at = raw["changed_at_utc"]
                if not isinstance(raw_changed_at, str):
                    raise ValueError("invalid timestamp")
                changed_at = datetime.fromisoformat(raw_changed_at)
                if (
                    changed_at.tzinfo is None
                    or changed_at.utcoffset() is None
                    or changed_at.utcoffset() != timedelta(0)
                ):
                    raise ValueError("timestamp is not UTC")
                return ChatRuntimeModeState(
                    mode=ChatRuntimeMode(raw["mode"]),
                    revision=raw["revision"],
                    changed_at_utc=changed_at.astimezone(timezone.utc),
                    changed_by_user_id=raw["changed_by_user_id"],
                )
            except Exception as error:
                raise ChatRuntimeModeRepositoryError(
                    "Chat runtime mode state is invalid."
                ) from error

    def save(self, state: ChatRuntimeModeState) -> None:
        if not isinstance(state, ChatRuntimeModeState):
            raise TypeError("Chat runtime mode state is invalid.")
        if state.revision < 1:
            raise ChatRuntimeModeRepositoryError(
                "The default chat runtime state must not be persisted."
            )
        assert state.changed_at_utc is not None
        assert state.changed_by_user_id is not None
        payload = {
            "schema_version": self._SCHEMA_VERSION,
            "mode": state.mode.value,
            "revision": state.revision,
            "changed_at_utc": state.changed_at_utc.astimezone(timezone.utc).isoformat(),
            "changed_by_user_id": state.changed_by_user_id,
        }
        with self._lock:
            temporary = self._path.with_name(f".{self._path.name}.{uuid.uuid4().hex}.tmp")
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with temporary.open("w", encoding="utf-8", newline="\n") as stream:
                    json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, self._path)
                if os.name != "nt":
                    try:
                        directory_fd = os.open(self._path.parent, os.O_RDONLY)
                        try:
                            os.fsync(directory_fd)
                        finally:
                            os.close(directory_fd)
                    except OSError:
                        pass
            except Exception as error:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
                raise ChatRuntimeModeRepositoryError(
                    "Chat runtime mode state could not be persisted."
                ) from error
