"""Private, atomic persistence for one Discord user-help announcement."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
import threading
import uuid


class UserHelpAnnouncementStateRepositoryError(RuntimeError):
    """The private user-help announcement state is unreadable or unsaveable."""


@dataclass(frozen=True, slots=True)
class UserHelpAnnouncementState:
    """Private Discord identity retained only for the user-help announcement."""

    guild_id: int
    channel_id: int
    message_id: int
    revision: int
    last_successful_update_at: datetime

    def __post_init__(self) -> None:
        for field_name in ("guild_id", "channel_id", "message_id"):
            value = getattr(self, field_name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field_name} must be a positive Discord snowflake.")
        if type(self.revision) is not int or self.revision < 1:
            raise ValueError("revision must be a positive integer.")
        if (
            self.last_successful_update_at.tzinfo is None
            or self.last_successful_update_at.utcoffset() != UTC.utcoffset(None)
        ):
            raise ValueError("last_successful_update_at must be UTC-aware.")


class FileUserHelpAnnouncementStateRepository:
    """Load or atomically save exactly one strict private state record."""

    _SCHEMA_VERSION = 1
    _FIELDS = {
        "schema_version",
        "guild_id",
        "channel_id",
        "message_id",
        "revision",
        "last_successful_update_at",
    }

    def __init__(self, path: Path) -> None:
        if not isinstance(path, Path) or not path.is_absolute():
            raise ValueError("User-help announcement state path must be absolute.")
        self._path = path
        self._lock = threading.RLock()

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> UserHelpAnnouncementState | None:
        with self._lock:
            if not self._path.exists():
                return None
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict) or set(raw) != self._FIELDS:
                    raise ValueError("invalid state object")
                if raw["schema_version"] != self._SCHEMA_VERSION:
                    raise ValueError("unsupported schema")
                raw_updated_at = raw["last_successful_update_at"]
                if not isinstance(raw_updated_at, str):
                    raise ValueError("invalid timestamp")
                updated_at = datetime.fromisoformat(raw_updated_at)
                if (
                    updated_at.tzinfo is None
                    or updated_at.utcoffset() != UTC.utcoffset(None)
                ):
                    raise ValueError("timestamp is not UTC")
                return UserHelpAnnouncementState(
                    guild_id=raw["guild_id"],
                    channel_id=raw["channel_id"],
                    message_id=raw["message_id"],
                    revision=raw["revision"],
                    last_successful_update_at=updated_at.astimezone(UTC),
                )
            except Exception as error:
                raise UserHelpAnnouncementStateRepositoryError(
                    "User-help announcement state is invalid."
                ) from error

    def save(self, state: UserHelpAnnouncementState) -> None:
        if not isinstance(state, UserHelpAnnouncementState):
            raise TypeError("User-help announcement state is invalid.")
        payload = {
            "schema_version": self._SCHEMA_VERSION,
            "guild_id": state.guild_id,
            "channel_id": state.channel_id,
            "message_id": state.message_id,
            "revision": state.revision,
            "last_successful_update_at": state.last_successful_update_at.astimezone(UTC).isoformat(),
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
                raise UserHelpAnnouncementStateRepositoryError(
                    "User-help announcement state could not be persisted."
                ) from error
