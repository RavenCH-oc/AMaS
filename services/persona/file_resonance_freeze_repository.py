"""Atomic JSON persistence for the global automatic-resonance freeze."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
import threading
import uuid

from services.persona.resonance_freeze_models import ResonanceFreezeState
from services.persona.resonance_freeze_repository import ResonanceFreezeRepositoryError


class FileResonanceFreezeStateRepository:
    """Persist exactly one validated freeze snapshot at an application-owned path."""

    _SCHEMA_VERSION = 1
    _FIELDS = {
        "schema_version",
        "resonance_frozen",
        "revision",
        "changed_at_utc",
        "changed_by_user_id",
    }

    def __init__(self, path: Path) -> None:
        if not isinstance(path, Path) or not path.is_absolute():
            raise ValueError("Resonance freeze repository path must be an absolute pathlib.Path.")
        self._path = path
        self._lock = threading.RLock()

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> ResonanceFreezeState:
        with self._lock:
            if not self._path.exists():
                return ResonanceFreezeState(False, 0, None, None)
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict) or set(raw) != self._FIELDS:
                    raise ValueError("invalid state object")
                if (
                    type(raw["schema_version"]) is not int
                    or raw["schema_version"] != self._SCHEMA_VERSION
                ):
                    raise ValueError("unsupported state schema")
                if type(raw["revision"]) is not int or raw["revision"] < 1:
                    raise ValueError("persisted resonance freeze state must have revision >= 1")
                changed_at = raw["changed_at_utc"]
                if changed_at is not None:
                    if not isinstance(changed_at, str):
                        raise ValueError("invalid timestamp")
                    changed_at = datetime.fromisoformat(changed_at)
                    if (
                        changed_at.tzinfo is None
                        or changed_at.utcoffset() is None
                        or changed_at.utcoffset() != timedelta(0)
                    ):
                        raise ValueError("timestamp is not UTC")
                    changed_at = changed_at.astimezone(timezone.utc)
                return ResonanceFreezeState(
                    resonance_frozen=raw["resonance_frozen"],
                    revision=raw["revision"],
                    changed_at_utc=changed_at,
                    changed_by_user_id=raw["changed_by_user_id"],
                )
            except Exception as error:
                if isinstance(error, ResonanceFreezeRepositoryError):
                    raise
                raise ResonanceFreezeRepositoryError(
                    "Resonance freeze state is invalid."
                ) from error

    def save(self, state: ResonanceFreezeState) -> None:
        if not isinstance(state, ResonanceFreezeState):
            raise TypeError("Resonance freeze state must be a ResonanceFreezeState.")
        if state.revision < 1:
            raise ResonanceFreezeRepositoryError(
                "The default resonance freeze state must not be persisted."
            )
        payload = {
            "schema_version": self._SCHEMA_VERSION,
            "resonance_frozen": state.resonance_frozen,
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
                raise ResonanceFreezeRepositoryError(
                    "Resonance freeze state could not be persisted."
                ) from error
