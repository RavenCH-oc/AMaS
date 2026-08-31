from datetime import datetime, timezone

import pytest

from services.maintenance.models import (
    MaintenanceState,
    MaintenanceTransitionResult,
    MaintenanceTransitionStatus,
)


def test_initial_state_is_valid_and_immutable() -> None:
    state = MaintenanceState(False, 0, None, None)
    assert state.active is False
    with pytest.raises((AttributeError, TypeError)):
        state.active = True  # type: ignore[misc]


def test_active_and_disabled_transition_snapshots_are_valid() -> None:
    changed = datetime(2026, 8, 6, 0, 0, tzinfo=timezone.utc)
    assert MaintenanceState(True, 1, changed, "123456789")
    assert MaintenanceState(False, 2, changed, "123456789")


@pytest.mark.parametrize(
    "args",
    [
        (True, 0, None, None),
        (False, 0, datetime(2026, 8, 6, tzinfo=timezone.utc), None),
        (True, 1, datetime(2026, 8, 6, tzinfo=timezone.utc), "00123"),
    ],
)
def test_invalid_state_is_rejected(args) -> None:
    with pytest.raises(ValueError):
        MaintenanceState(*args)


def test_invalid_values_are_rejected() -> None:
    changed = datetime(2026, 8, 6, tzinfo=timezone.utc)
    with pytest.raises(TypeError):
        MaintenanceState(1, 0, None, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MaintenanceState(False, 0, changed, None)
    with pytest.raises(ValueError):
        MaintenanceState(True, 1, changed, "00123")


def test_transition_result_requires_matching_persisted_state() -> None:
    changed = datetime(2026, 8, 6, tzinfo=timezone.utc)
    active = MaintenanceState(True, 1, changed, "123456789")
    inactive = MaintenanceState(False, 2, changed, "123456789")
    assert MaintenanceTransitionResult(MaintenanceTransitionStatus.ENABLED, active)
    assert MaintenanceTransitionResult(MaintenanceTransitionStatus.ALREADY_ENABLED, active)
    assert MaintenanceTransitionResult(MaintenanceTransitionStatus.DISABLED, inactive)
    assert MaintenanceTransitionResult(MaintenanceTransitionStatus.ALREADY_DISABLED, inactive)
    with pytest.raises(ValueError):
        MaintenanceTransitionResult(MaintenanceTransitionStatus.ENABLED, inactive)
    with pytest.raises(ValueError):
        MaintenanceTransitionResult(MaintenanceTransitionStatus.DISABLED, active)
    with pytest.raises(ValueError):
        MaintenanceTransitionResult(
            MaintenanceTransitionStatus.ENABLED,
            MaintenanceState(False, 0, None, None),
        )
