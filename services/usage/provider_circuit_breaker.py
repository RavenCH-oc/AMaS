"""Small request-local provider health circuit breaker.

This is deliberately independent from rate limiting and concurrency.  It protects
providers that have already reported a hard quota/authentication failure, or a
short run of temporary failures, without retaining prompts, users, or secrets.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import StrEnum

from services.llm.provider_error_classification import ProviderFailureCode


class ProviderCircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True, slots=True)
class ProviderCircuitSnapshot:
    provider_name: str
    state: ProviderCircuitState
    reason: ProviderFailureCode | None
    opened_at: datetime | None
    retry_after: datetime | None
    consecutive_failure_count: int
    request_allowed: bool


@dataclass(slots=True)
class _CircuitRecord:
    state: ProviderCircuitState = ProviderCircuitState.CLOSED
    reason: ProviderFailureCode | None = None
    opened_at: datetime | None = None
    retry_after: datetime | None = None
    consecutive_failure_count: int = 0
    half_open_in_flight: bool = False


class ProviderCircuitBreaker:
    """Fail closed for known provider faults while allowing bounded recovery probes."""

    def __init__(
        self,
        *,
        temporary_failure_threshold: int = 3,
        temporary_open_seconds: int = 60,
        hard_failure_open_seconds: int = 900,
    ) -> None:
        if (
            type(temporary_failure_threshold) is not int
            or temporary_failure_threshold <= 0
            or type(temporary_open_seconds) is not int
            or temporary_open_seconds <= 0
            or type(hard_failure_open_seconds) is not int
            or hard_failure_open_seconds <= 0
        ):
            raise ValueError("Circuit-breaker limits must be positive integers.")
        self._temporary_failure_threshold = temporary_failure_threshold
        self._temporary_open_seconds = temporary_open_seconds
        self._hard_failure_open_seconds = hard_failure_open_seconds
        self._records: dict[str, _CircuitRecord] = {}
        self._lock = asyncio.Lock()

    async def allow_request(
        self, provider_name: str, *, now_utc: datetime | None = None
    ) -> ProviderCircuitSnapshot:
        """Reserve the one half-open probe, or return the current open snapshot."""
        now = _require_utc(now_utc)
        async with self._lock:
            record = self._records.setdefault(provider_name, _CircuitRecord())
            if record.state is ProviderCircuitState.OPEN:
                assert record.retry_after is not None
                if now < record.retry_after:
                    return _snapshot(provider_name, record, request_allowed=False)
                record.state = ProviderCircuitState.HALF_OPEN
                record.half_open_in_flight = False
            if record.state is ProviderCircuitState.HALF_OPEN:
                if record.half_open_in_flight:
                    return _snapshot(provider_name, record, request_allowed=False)
                record.half_open_in_flight = True
            return _snapshot(provider_name, record, request_allowed=True)

    async def record_success(
        self, provider_name: str
    ) -> ProviderCircuitSnapshot:
        async with self._lock:
            record = self._records.setdefault(provider_name, _CircuitRecord())
            record.state = ProviderCircuitState.CLOSED
            record.reason = None
            record.opened_at = None
            record.retry_after = None
            record.consecutive_failure_count = 0
            record.half_open_in_flight = False
            return _snapshot(provider_name, record, request_allowed=True)

    async def record_failure(
        self,
        provider_name: str,
        code: ProviderFailureCode,
        *,
        now_utc: datetime | None = None,
    ) -> ProviderCircuitSnapshot:
        now = _require_utc(now_utc)
        async with self._lock:
            record = self._records.setdefault(provider_name, _CircuitRecord())
            record.half_open_in_flight = False
            if code in _HARD_FAILURES:
                self._open(record, code, now, self._hard_failure_open_seconds)
            elif code in _TEMPORARY_FAILURES:
                record.consecutive_failure_count += 1
                if (
                    record.state is ProviderCircuitState.HALF_OPEN
                    or record.consecutive_failure_count >= self._temporary_failure_threshold
                ):
                    self._open(record, code, now, self._temporary_open_seconds)
                else:
                    record.state = ProviderCircuitState.CLOSED
                    record.reason = code
            else:
                # Invalid/content errors are request specific; do not poison the provider.
                record.state = ProviderCircuitState.CLOSED
                record.reason = code
                record.consecutive_failure_count = 0
            return _snapshot(provider_name, record, request_allowed=True)

    async def snapshot(self, provider_name: str) -> ProviderCircuitSnapshot:
        async with self._lock:
            return _snapshot(
                provider_name,
                self._records.setdefault(provider_name, _CircuitRecord()),
                request_allowed=False,
            )

    @staticmethod
    def _open(
        record: _CircuitRecord,
        code: ProviderFailureCode,
        now: datetime,
        seconds: int,
    ) -> None:
        record.state = ProviderCircuitState.OPEN
        record.reason = code
        record.opened_at = now
        record.retry_after = now + timedelta(seconds=seconds)


_HARD_FAILURES = frozenset(
    {
        ProviderFailureCode.QUOTA_EXHAUSTED,
        ProviderFailureCode.BILLING_DISABLED,
        ProviderFailureCode.AUTHENTICATION_FAILED,
    }
)
_TEMPORARY_FAILURES = frozenset(
    {
        ProviderFailureCode.RATE_LIMITED,
        ProviderFailureCode.TIMEOUT,
        ProviderFailureCode.NETWORK_ERROR,
        ProviderFailureCode.PROVIDER_UNAVAILABLE,
    }
)


def _require_utc(value: datetime | None) -> datetime:
    now = value or datetime.now(timezone.utc)
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now_utc must be timezone-aware.")
    return now.astimezone(timezone.utc)


def _snapshot(
    provider_name: str, record: _CircuitRecord, *, request_allowed: bool
) -> ProviderCircuitSnapshot:
    return ProviderCircuitSnapshot(
        provider_name=provider_name,
        state=record.state,
        reason=record.reason,
        opened_at=record.opened_at,
        retry_after=record.retry_after,
        consecutive_failure_count=record.consecutive_failure_count,
        request_allowed=request_allowed,
    )
