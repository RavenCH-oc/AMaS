"""Short-lived, process-local confirmations for destructive context mutations."""

import asyncio
import re
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from services.context_mutation import (
    ContextMutationOperation,
    ContextMutationPrecondition,
)


CONTEXT_MUTATION_CONFIRMATION_TTL_SECONDS = 120
MAX_OUTSTANDING_CONTEXT_MUTATION_CONFIRMATIONS = 128
_CONFIRMATION_TOKEN_BYTES = 16
_CONFIRMATION_CODE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{22}$")


@dataclass(frozen=True, slots=True)
class ContextMutationConfirmation:
    """One content-free confirmation bound to one requester and target."""

    confirmation_code: str = field(repr=False)
    requester_user_id: int
    guild_id: int
    channel_id: int
    operation: ContextMutationOperation
    precondition: ContextMutationPrecondition = field(repr=False)
    issued_at_monotonic: float
    expires_at_monotonic: float

    def __post_init__(self) -> None:
        for name, value in (
            ("requester_user_id", self.requester_user_id),
            ("guild_id", self.guild_id),
            ("channel_id", self.channel_id),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if not isinstance(self.operation, ContextMutationOperation):
            raise TypeError("operation must be a ContextMutationOperation.")
        if self.precondition.operation is not self.operation:
            raise ValueError("Confirmation operation must match its precondition.")
        if self.expires_at_monotonic <= self.issued_at_monotonic:
            raise ValueError("Confirmation expiry must be after issuance.")


class ContextMutationConfirmationStore:
    """Bounded, restart-volatile storage with atomic, single-use consumption."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        token_factory: Callable[[], str] | None = None,
        ttl_seconds: int = CONTEXT_MUTATION_CONFIRMATION_TTL_SECONDS,
        max_outstanding: int = MAX_OUTSTANDING_CONTEXT_MUTATION_CONFIRMATIONS,
    ) -> None:
        if type(ttl_seconds) is not int or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be a positive integer.")
        if type(max_outstanding) is not int or max_outstanding <= 0:
            raise ValueError("max_outstanding must be a positive integer.")
        self._clock = clock
        self._token_factory = token_factory or _new_confirmation_code
        self._ttl_seconds = ttl_seconds
        self._max_outstanding = max_outstanding
        self._records: dict[str, ContextMutationConfirmation] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def is_well_formed_code(value: str | None) -> bool:
        """Return whether input has the opaque URL-safe confirmation-code shape."""
        return type(value) is str and bool(_CONFIRMATION_CODE_PATTERN.fullmatch(value))

    async def issue(
        self,
        *,
        requester_user_id: int,
        guild_id: int,
        channel_id: int,
        operation: ContextMutationOperation,
        precondition: ContextMutationPrecondition,
    ) -> ContextMutationConfirmation:
        """Issue one latest-only confirmation after pruning expired records."""
        now = self._clock()
        async with self._lock:
            self._prune_expired_unlocked(now)
            self._supersede_matching_unlocked(
                requester_user_id=requester_user_id,
                guild_id=guild_id,
                channel_id=channel_id,
                operation=operation,
            )
            while len(self._records) >= self._max_outstanding:
                self._records.pop(next(iter(self._records)))
            confirmation_code = self._new_unique_code_unlocked()
            record = ContextMutationConfirmation(
                confirmation_code=confirmation_code,
                requester_user_id=requester_user_id,
                guild_id=guild_id,
                channel_id=channel_id,
                operation=operation,
                precondition=precondition,
                issued_at_monotonic=now,
                expires_at_monotonic=now + self._ttl_seconds,
            )
            self._records[confirmation_code] = record
            return record

    async def consume(
        self,
        confirmation_code: str,
        *,
        requester_user_id: int,
        guild_id: int,
        channel_id: int,
        operation: ContextMutationOperation,
    ) -> ContextMutationConfirmation | None:
        """Atomically consume only a matching, unexpired confirmation record."""
        if not self.is_well_formed_code(confirmation_code):
            return None
        now = self._clock()
        async with self._lock:
            self._prune_expired_unlocked(now)
            record = self._records.get(confirmation_code)
            if record is None or not _matches_binding(
                record,
                requester_user_id=requester_user_id,
                guild_id=guild_id,
                channel_id=channel_id,
                operation=operation,
            ):
                return None
            del self._records[confirmation_code]
            return record

    async def outstanding_count(self) -> int:
        """Return the content-free current record count after expiry pruning."""
        async with self._lock:
            self._prune_expired_unlocked(self._clock())
            return len(self._records)

    def _new_unique_code_unlocked(self) -> str:
        for _ in range(16):
            confirmation_code = self._token_factory()
            if (
                self.is_well_formed_code(confirmation_code)
                and confirmation_code not in self._records
            ):
                return confirmation_code
        raise RuntimeError("Could not generate a unique context mutation confirmation.")

    def _prune_expired_unlocked(self, now: float) -> None:
        for confirmation_code, record in tuple(self._records.items()):
            if record.expires_at_monotonic <= now:
                del self._records[confirmation_code]

    def _supersede_matching_unlocked(
        self,
        *,
        requester_user_id: int,
        guild_id: int,
        channel_id: int,
        operation: ContextMutationOperation,
    ) -> None:
        for confirmation_code, record in tuple(self._records.items()):
            if _matches_binding(
                record,
                requester_user_id=requester_user_id,
                guild_id=guild_id,
                channel_id=channel_id,
                operation=operation,
            ):
                del self._records[confirmation_code]


def _new_confirmation_code() -> str:
    return secrets.token_urlsafe(_CONFIRMATION_TOKEN_BYTES)


def _matches_binding(
    record: ContextMutationConfirmation,
    *,
    requester_user_id: int,
    guild_id: int,
    channel_id: int,
    operation: ContextMutationOperation,
) -> bool:
    return (
        record.requester_user_id == requester_user_id
        and record.guild_id == guild_id
        and record.channel_id == channel_id
        and record.operation is operation
    )
