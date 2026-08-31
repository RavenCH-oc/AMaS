import json
from datetime import datetime, timezone

import pytest

from services.persona.file_resonance_freeze_repository import (
    FileResonanceFreezeStateRepository,
)
import services.persona.file_resonance_freeze_repository as repository_module
from services.persona.resonance_freeze_models import ResonanceFreezeState
from services.persona.resonance_freeze_repository import ResonanceFreezeRepositoryError


def _state(*, frozen: bool, revision: int) -> ResonanceFreezeState:
    return ResonanceFreezeState(
        frozen,
        revision,
        datetime(2026, 8, 27, revision, tzinfo=timezone.utc),
        "123456789",
    )


def test_missing_file_defaults_to_unfrozen(tmp_path) -> None:
    assert FileResonanceFreezeStateRepository(tmp_path / "state.json").load() == ResonanceFreezeState(
        False, 0, None, None
    )


def test_save_reload_and_off_transition_are_persistent(tmp_path) -> None:
    path = tmp_path / "data" / "resonance_freeze_state.json"
    repository = FileResonanceFreezeStateRepository(path)
    on = _state(frozen=True, revision=1)
    off = _state(frozen=False, revision=2)

    repository.save(on)
    assert FileResonanceFreezeStateRepository(path).load() == on
    repository.save(off)
    assert FileResonanceFreezeStateRepository(path).load() == off
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert set(payload) == {
        "schema_version",
        "resonance_frozen",
        "revision",
        "changed_at_utc",
        "changed_by_user_id",
    }
    assert payload["schema_version"] == 1
    assert not list(path.parent.glob("*.tmp"))


def test_save_is_atomic_and_failed_replace_preserves_prior_state(tmp_path, monkeypatch) -> None:
    path = tmp_path / "state.json"
    repository = FileResonanceFreezeStateRepository(path)
    first = _state(frozen=True, revision=1)
    second = _state(frozen=False, revision=2)
    repository.save(first)
    original = path.read_bytes()
    calls: list[tuple[object, object]] = []
    real_replace = repository_module.os.replace

    def record_replace(source: object, destination: object) -> None:
        calls.append((source, destination))
        real_replace(source, destination)

    monkeypatch.setattr(repository_module.os, "replace", record_replace)
    repository.save(second)
    assert len(calls) == 1
    assert repository.load() == second

    original = path.read_bytes()

    def fail_replace(_source: object, _destination: object) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(repository_module.os, "replace", fail_replace)
    with pytest.raises(ResonanceFreezeRepositoryError):
        repository.save(first)
    assert path.read_bytes() == original
    assert not list(path.parent.glob("*.tmp"))


@pytest.mark.parametrize(
    "payload",
    (
        [],
        {"schema_version": 2},
        {
            "schema_version": 1,
            "resonance_frozen": "yes",
            "revision": 1,
            "changed_at_utc": "2026-08-27T00:00:00+00:00",
            "changed_by_user_id": "123",
        },
        {
            "schema_version": 1,
            "resonance_frozen": True,
            "revision": 1,
            "changed_at_utc": "2026-08-27T00:00:00",
            "changed_by_user_id": "123",
        },
    ),
)
def test_corrupt_or_unsupported_persisted_state_fails_closed(tmp_path, payload) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "state.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ResonanceFreezeRepositoryError):
        FileResonanceFreezeStateRepository(path).load()
