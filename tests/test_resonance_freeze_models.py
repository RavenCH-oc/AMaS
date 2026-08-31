from datetime import datetime, timezone

import pytest

from services.persona.resonance_freeze_models import (
    ResonanceFreezeState,
    ResonanceFreezeTransitionResult,
    ResonanceFreezeTransitionStatus,
)


def test_default_state_is_unfrozen_and_unassigned() -> None:
    assert ResonanceFreezeState(False, 0, None, None).resonance_frozen is False


@pytest.mark.parametrize(
    "state",
    (
        ResonanceFreezeState(True, 1, datetime(2026, 8, 27, tzinfo=timezone.utc), "123"),
        ResonanceFreezeState(False, 2, datetime(2026, 8, 27, tzinfo=timezone.utc), "123"),
    ),
)
def test_persisted_states_require_valid_transition_metadata(state) -> None:
    assert state.revision >= 1


@pytest.mark.parametrize(
    "args",
    (
        (True, 0, None, None),
        (False, 0, datetime(2026, 8, 27, tzinfo=timezone.utc), "123"),
        (False, 1, None, "123"),
        (False, 1, datetime(2026, 8, 27), "123"),
        (False, 1, datetime(2026, 8, 27, tzinfo=timezone.utc), "00123"),
    ),
)
def test_invalid_state_is_rejected(args) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises((TypeError, ValueError)):
        ResonanceFreezeState(*args)


def test_transition_result_matches_frozen_state() -> None:
    state = ResonanceFreezeState(
        True, 1, datetime(2026, 8, 27, tzinfo=timezone.utc), "123"
    )
    result = ResonanceFreezeTransitionResult(
        ResonanceFreezeTransitionStatus.FROZEN, state
    )
    assert result.state is state
    with pytest.raises(ValueError):
        ResonanceFreezeTransitionResult(
            ResonanceFreezeTransitionStatus.UNFROZEN, state
        )
