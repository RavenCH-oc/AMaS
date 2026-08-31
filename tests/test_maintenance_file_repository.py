import json
from datetime import datetime, timezone

import pytest

from services.maintenance.file_repository import FileMaintenanceStateRepository
import services.maintenance.file_repository as file_repository_module
from services.maintenance.models import MaintenanceState
from services.maintenance.repository import MaintenanceRepositoryError


def test_missing_file_returns_inactive_default(tmp_path) -> None:
    state = FileMaintenanceStateRepository(tmp_path / "state.json").load()
    assert state == MaintenanceState(False, 0, None, None)


def test_revision_zero_json_and_save_are_rejected(tmp_path) -> None:
    path = tmp_path / "state.json"
    path.write_text(
        json.dumps({
            "schema_version": 1,
            "active": False,
            "revision": 0,
            "changed_at_utc": None,
            "changed_by_user_id": None,
        }),
        encoding="utf-8",
    )
    repository = FileMaintenanceStateRepository(path)
    with pytest.raises(MaintenanceRepositoryError):
        repository.load()
    path.unlink()
    with pytest.raises(MaintenanceRepositoryError):
        repository.save(MaintenanceState(False, 0, None, None))
    assert not path.exists()


def test_save_and_load_is_utf8_and_atomic_shape(tmp_path) -> None:
    path = tmp_path / "data" / "maintenance_state.json"
    repository = FileMaintenanceStateRepository(path)
    changed = datetime(2026, 8, 6, 1, 2, 3, tzinfo=timezone.utc)
    repository.save(MaintenanceState(True, 1, changed, "123456789"))
    assert repository.load().active is True
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert set(payload) == {
        "schema_version", "active", "revision", "changed_at_utc", "changed_by_user_id"
    }
    assert not list(path.parent.glob("*.tmp"))


def test_save_uses_replace_and_failed_replace_preserves_original(tmp_path, monkeypatch) -> None:
    path = tmp_path / "state.json"
    repository = FileMaintenanceStateRepository(path)
    first = MaintenanceState(True, 1, datetime(2026, 8, 6, tzinfo=timezone.utc), "123456789")
    second = MaintenanceState(False, 2, datetime(2026, 8, 6, 1, tzinfo=timezone.utc), "123456789")
    repository.save(first)
    original = path.read_bytes()
    calls: list[tuple[object, object]] = []
    real_replace = file_repository_module.os.replace

    def record_replace(source: object, destination: object) -> None:
        calls.append((source, destination))
        real_replace(source, destination)

    monkeypatch.setattr(file_repository_module.os, "replace", record_replace)
    repository.save(second)
    assert len(calls) == 1
    assert repository.load() == second

    original = path.read_bytes()

    def fail_replace(_source: object, _destination: object) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(file_repository_module.os, "replace", fail_replace)
    with pytest.raises(MaintenanceRepositoryError):
        repository.save(first)
    assert path.read_bytes() == original
    assert not list(path.parent.glob("*.tmp"))


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"schema_version": 2},
        {"schema_version": 1, "active": "yes", "revision": 1,
         "changed_at_utc": "2026-08-06T00:00:00+00:00", "changed_by_user_id": "123"},
        {"schema_version": 1, "active": True, "revision": 1,
         "changed_at_utc": "2026-08-06T00:00:00", "changed_by_user_id": "123"},
    ],
)
def test_malformed_state_fails_closed(tmp_path, payload) -> None:
    path = tmp_path / "state.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(MaintenanceRepositoryError):
        FileMaintenanceStateRepository(path).load()
