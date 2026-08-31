from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor

import pytest

from services.maintenance.file_repository import FileMaintenanceStateRepository
from services.maintenance.models import MaintenanceState, MaintenanceTransitionStatus
from services.maintenance.service import (
    MaintenanceModeService,
    MaintenanceServiceError,
    MaintenanceTemporalConflictError,
)


class _SpyRepository:
    def __init__(self) -> None:
        self.state = MaintenanceState(False, 0, None, None)
        self.load_calls = 0
        self.save_calls = 0
        self.fail_save = False

    def load(self) -> MaintenanceState:
        self.load_calls += 1
        return self.state

    def save(self, state: MaintenanceState) -> None:
        self.save_calls += 1
        if self.fail_save:
            raise OSError("save failed")
        self.state = state


def test_enable_disable_and_duplicate_transitions_are_idempotent(tmp_path) -> None:
    service = MaintenanceModeService(
        FileMaintenanceStateRepository(tmp_path / "maintenance.json")
    )
    when = datetime(2026, 8, 6, tzinfo=timezone.utc)
    enabled = service.enable(actor_user_id="123456789", changed_at_utc=when)
    assert enabled.status is MaintenanceTransitionStatus.ENABLED
    duplicate = service.enable(actor_user_id="999999999", changed_at_utc=when)
    assert duplicate.status is MaintenanceTransitionStatus.ALREADY_ENABLED
    assert duplicate.state == enabled.state
    disabled = service.disable(actor_user_id="123456789", changed_at_utc=when)
    assert disabled.status is MaintenanceTransitionStatus.DISABLED
    assert disabled.state.active is False
    assert disabled.state.revision == 2
    assert service.disable(actor_user_id="123456789", changed_at_utc=when).status is MaintenanceTransitionStatus.ALREADY_DISABLED


@pytest.mark.parametrize("actor", ["", "abc", "00123", "0"])
def test_actor_must_be_canonical_discord_id(tmp_path, actor) -> None:
    service = MaintenanceModeService(FileMaintenanceStateRepository(tmp_path / "state.json"))
    with pytest.raises(ValueError):
        service.enable(actor_user_id=actor, changed_at_utc=datetime(2026, 8, 6, tzinfo=timezone.utc))


def test_transition_time_cannot_move_backwards(tmp_path) -> None:
    repository = FileMaintenanceStateRepository(tmp_path / "state.json")
    service = MaintenanceModeService(repository)
    first_time = datetime(2026, 8, 6, 1, tzinfo=timezone.utc)
    service.enable(actor_user_id="123456789", changed_at_utc=first_time)
    before = service.get_state()
    with pytest.raises(MaintenanceTemporalConflictError):
        service.disable(
            actor_user_id="123456789",
            changed_at_utc=datetime(2026, 8, 6, tzinfo=timezone.utc),
        )
    assert service.get_state() == before
    assert repository.load() == before


def test_service_uses_one_snapshot_and_updates_only_after_save() -> None:
    repository = _SpyRepository()
    service = MaintenanceModeService(repository)
    assert repository.load_calls == 1
    for _ in range(100):
        service.is_active()
        service.get_state()
    assert repository.load_calls == 1
    changed = datetime(2026, 8, 6, tzinfo=timezone.utc)
    service.enable(actor_user_id="123456789", changed_at_utc=changed)
    assert repository.save_calls == 1
    before = service.get_state()
    repository.fail_save = True
    with pytest.raises(MaintenanceServiceError):
        service.disable(actor_user_id="123456789", changed_at_utc=changed)
    assert service.get_state() == before
    assert repository.state == before


def test_concurrent_transitions_commit_once_per_state_change() -> None:
    repository = _SpyRepository()
    service = MaintenanceModeService(repository)
    changed = datetime(2026, 8, 6, tzinfo=timezone.utc)
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                lambda _: service.enable(
                    actor_user_id="123456789", changed_at_utc=changed
                ),
                range(2),
            )
        )
    assert sorted(result.status.value for result in results) == ["ALREADY_ENABLED", "ENABLED"]
    assert repository.save_calls == 1
    assert service.get_state().revision == 1

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                lambda _: service.disable(
                    actor_user_id="123456789", changed_at_utc=changed
                ),
                range(2),
            )
        )
    assert sorted(result.status.value for result in results) == ["ALREADY_DISABLED", "DISABLED"]
    assert repository.save_calls == 2
    assert service.get_state().revision == 2


def test_rebuilding_service_recovers_persisted_snapshot(tmp_path) -> None:
    path = tmp_path / "state.json"
    first = MaintenanceModeService(FileMaintenanceStateRepository(path))
    changed = datetime(2026, 8, 6, tzinfo=timezone.utc)
    first.enable(actor_user_id="123456789", changed_at_utc=changed)
    second = MaintenanceModeService(FileMaintenanceStateRepository(path))
    assert second.is_active()
    second.disable(actor_user_id="123456789", changed_at_utc=changed)
    third = MaintenanceModeService(FileMaintenanceStateRepository(path))
    assert not third.is_active()
    assert third.get_state().revision == 2
