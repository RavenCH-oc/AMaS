"""Strict, content-free audit reason codes for applied resonance policy signals."""

from __future__ import annotations

from services.persona.resonance_policy_models import (
    ResonancePolicySignalSource,
    ResonancePolicySignalType,
)


_PREFIX = "POLICY"


def encode_policy_reason_code(
    source: ResonancePolicySignalSource,
    signal_type: ResonancePolicySignalType,
) -> str:
    """Encode only exact, trusted policy enums into the persisted reason code."""
    if not isinstance(source, ResonancePolicySignalSource):
        raise TypeError("source must be a ResonancePolicySignalSource.")
    if not isinstance(signal_type, ResonancePolicySignalType):
        raise TypeError("signal_type must be a ResonancePolicySignalType.")
    return f"{_PREFIX}:{source.value}:{signal_type.value}"


def decode_policy_reason_code(
    reason_code: str,
) -> tuple[ResonancePolicySignalSource, ResonancePolicySignalType]:
    """Parse the exact canonical policy reason-code grammar without free text."""
    if not isinstance(reason_code, str) or not reason_code or reason_code.strip() != reason_code:
        raise ValueError("Policy reason_code must use the canonical fixed grammar.")
    parts = reason_code.split(":")
    if len(parts) != 3 or parts[0] != _PREFIX or any(not part for part in parts):
        raise ValueError("Policy reason_code must use the canonical fixed grammar.")
    try:
        source = ResonancePolicySignalSource(parts[1])
        signal_type = ResonancePolicySignalType(parts[2])
    except ValueError as error:
        raise ValueError("Policy reason_code contains an unsupported fixed value.") from error
    if encode_policy_reason_code(source, signal_type) != reason_code:
        raise ValueError("Policy reason_code must use the canonical fixed grammar.")
    return source, signal_type
