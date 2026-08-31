from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import threading

import pytest

from services.persona.file_resonance_freeze_repository import (
    FileResonanceFreezeStateRepository,
)
from services.persona.resonance_freeze_models import (
    ResonanceFreezeState,
    ResonanceFreezeTransitionStatus,
)
from services.persona.resonance_freeze_service import (
    ResonanceFreezeService,
    ResonanceFreezeServiceError,
    ResonanceFreezeTemporalConflictError,
)


NOW = datetime(2026, 8, 27, tzinfo=timezone.utc)


class _SpyRepository:
    def __init__(self) -> None:
        self.state = ResonanceFreezeState(False, 0, None, None)
        self.load_calls = 0
        self.save_calls = 0
        self.fail_save = False

    def load(self) -> ResonanceFreezeState:
        self.load_calls += 1
        return self.state

    def save(self, state: ResonanceFreezeState) -> None:
        self.save_calls += 1
        if self.fail_save:
            raise OSError("save failed")
        self.state = state


def test_freeze_unfreeze_and_repeated_transitions_are_idempotent(tmp_path) -> None:
    service = ResonanceFreezeService(FileResonanceFreezeStateRepository(tmp_path / "state.json"))
    frozen = service.freeze(actor_user_id="123", changed_at_utc=NOW)
    assert frozen.status is ResonanceFreezeTransitionStatus.FROZEN
    assert service.is_frozen()
    duplicate = service.freeze(actor_user_id="999", changed_at_utc=NOW)
    assert duplicate.status is ResonanceFreezeTransitionStatus.ALREADY_FROZEN
    assert duplicate.state == frozen.state

    unfrozen = service.unfreeze(actor_user_id="123", changed_at_utc=NOW)
    assert unfrozen.status is ResonanceFreezeTransitionStatus.UNFROZEN
    assert not service.is_frozen()
    assert unfrozen.state.revision == 2
    assert service.unfreeze(
        actor_user_id="123", changed_at_utc=NOW
    ).status is ResonanceFreezeTransitionStatus.ALREADY_UNFROZEN


def test_restart_recovers_persisted_freeze_state(tmp_path) -> None:
    path = tmp_path / "state.json"
    first = ResonanceFreezeService(FileResonanceFreezeStateRepository(path))
    first.freeze(actor_user_id="123", changed_at_utc=NOW)
    restarted = ResonanceFreezeService(FileResonanceFreezeStateRepository(path))
    assert restarted.is_frozen()
    restarted.unfreeze(actor_user_id="123", changed_at_utc=NOW)
    assert not ResonanceFreezeService(FileResonanceFreezeStateRepository(path)).is_frozen()


def test_service_keeps_snapshot_when_persistence_fails() -> None:
    repository = _SpyRepository()
    service = ResonanceFreezeService(repository)
    service.freeze(actor_user_id="123", changed_at_utc=NOW)
    before = service.get_state()
    repository.fail_save = True
    with pytest.raises(ResonanceFreezeServiceError):
        service.unfreeze(actor_user_id="123", changed_at_utc=NOW)
    assert service.get_state() == before
    assert repository.state == before


def test_transition_time_cannot_move_backwards(tmp_path) -> None:
    service = ResonanceFreezeService(FileResonanceFreezeStateRepository(tmp_path / "state.json"))
    service.freeze(actor_user_id="123", changed_at_utc=NOW)
    with pytest.raises(ResonanceFreezeTemporalConflictError):
        service.unfreeze(
            actor_user_id="123", changed_at_utc=datetime(2026, 8, 26, tzinfo=timezone.utc)
        )


def test_successful_freeze_waits_for_existing_scope_then_blocks_new_scopes() -> None:
    with tempfile.TemporaryDirectory() as directory:
        service = ResonanceFreezeService(
            FileResonanceFreezeStateRepository(Path(directory) / "state.json")
        )
        entered = threading.Event()
        release = threading.Event()

        def hold_automatic_scope() -> bool:
            with service.automatic_mutation_scope() as frozen:
                entered.set()
                release.wait(timeout=2)
                return frozen

        with ThreadPoolExecutor(max_workers=2) as executor:
            active = executor.submit(hold_automatic_scope)
            assert entered.wait(timeout=1)
            transition = executor.submit(
                service.freeze, actor_user_id="123", changed_at_utc=NOW
            )
            assert not transition.done()
            release.set()
            assert active.result(timeout=1) is False
            assert transition.result(timeout=1).status is ResonanceFreezeTransitionStatus.FROZEN

        with service.automatic_mutation_scope() as frozen:
            assert frozen is True
