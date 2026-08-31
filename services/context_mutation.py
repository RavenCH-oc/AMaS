"""Bounded, content-free mutation planning for formal conversation context."""

import asyncio
import logging
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from services.conversation_summary import ConversationSummary
from services.context_manager import (
    ContextManager,
    ContextMutationBusyError,
    ConversationKey,
)
from services.context_scope import ContextScope
from services.llm.base import ConversationMessage
from services.memory.models import MemoryWriteResult
from services.memory.persistence_service import ContextPersistenceService


logger = logging.getLogger(__name__)

ContextMutationSource = Literal["ram", "persistent", "none"]


class ContextMutationOperation(StrEnum):
    """The only semantic mutation operation available during Phase 4D-3B."""

    REMOVE_LAST_EXCHANGE = "remove_last_exchange"


class ContextMutationStatus(StrEnum):
    """Content-free planning and execution outcomes."""

    READY = "READY"
    APPLIED = "APPLIED"
    BUSY = "BUSY"
    NO_CONTEXT = "NO_CONTEXT"
    NO_COMPLETE_TAIL_EXCHANGE = "NO_COMPLETE_TAIL_EXCHANGE"
    STALE_PRECONDITION = "STALE_PRECONDITION"


class ContextMutationFinalizationError(RuntimeError):
    """Raised when RAM finalization cannot safely follow a durable CAS commit."""


@dataclass(frozen=True, slots=True)
class ContextMutationPrecondition:
    """Content-free state identity used later by a confirmation boundary."""

    operation: ContextMutationOperation
    selected_source: ContextMutationSource
    ram_generation: int | None
    persistent_revision: int | None
    persistence_enabled: bool
    persistent_record_existed: bool | None
    retained_message_count: int
    summary_revision: int | None

    def __post_init__(self) -> None:
        if self.operation is not ContextMutationOperation.REMOVE_LAST_EXCHANGE:
            raise ValueError("Unsupported context mutation operation.")
        if self.selected_source not in {"ram", "persistent", "none"}:
            raise ValueError("Context mutation source is invalid.")
        if self.ram_generation is not None and (
            type(self.ram_generation) is not int or self.ram_generation < 0
        ):
            raise ValueError("ram_generation must be non-negative or None.")
        if self.persistent_revision is not None and (
            type(self.persistent_revision) is not int
            or self.persistent_revision < 0
        ):
            raise ValueError("persistent_revision must be non-negative or None.")
        if type(self.persistence_enabled) is not bool:
            raise TypeError("persistence_enabled must be a boolean.")
        if self.persistent_record_existed is not None and type(
            self.persistent_record_existed
        ) is not bool:
            raise TypeError("persistent_record_existed must be a boolean or None.")
        if (
            type(self.retained_message_count) is not int
            or self.retained_message_count < 0
        ):
            raise ValueError("retained_message_count must be non-negative.")
        if self.summary_revision is not None and (
            type(self.summary_revision) is not int or self.summary_revision < 1
        ):
            raise ValueError("summary_revision must be positive or None.")
        if self.selected_source == "ram" and self.ram_generation is None:
            raise ValueError("RAM mutation preconditions require a generation.")
        if self.selected_source != "ram" and self.ram_generation is not None:
            raise ValueError("Only RAM mutation preconditions carry a generation.")


@dataclass(frozen=True, slots=True)
class ContextMutationPreparation:
    """Content-free outcome of one read-only mutation planning attempt."""

    scope: ContextScope
    guild_id: int
    channel_id: int
    operation: ContextMutationOperation
    status: ContextMutationStatus
    selected_source: ContextMutationSource
    precondition: ContextMutationPrecondition | None = None

    def __post_init__(self) -> None:
        _validate_target(self.scope, self.guild_id, self.channel_id)
        if self.status is ContextMutationStatus.READY:
            if self.precondition is None:
                raise ValueError("A ready mutation preparation requires a precondition.")
        elif self.precondition is not None:
            raise ValueError("Only a ready mutation preparation may carry a precondition.")


@dataclass(frozen=True, slots=True)
class ContextMutationResult:
    """Content-free immutable result of a single semantic context mutation."""

    scope: ContextScope
    guild_id: int
    channel_id: int
    operation: ContextMutationOperation
    status: ContextMutationStatus
    selected_source: ContextMutationSource
    previous_revision: int | None
    next_revision: int | None
    previous_generation: int | None
    next_generation: int | None
    removed_message_count: int
    summary_removed: bool
    ram_was_loaded: bool
    persistence_enabled: bool
    persistent_record_existed: bool | None

    def __post_init__(self) -> None:
        _validate_target(self.scope, self.guild_id, self.channel_id)
        if self.status is ContextMutationStatus.READY:
            raise ValueError("READY is a preparation-only mutation status.")
        for name, value in (
            ("previous_revision", self.previous_revision),
            ("next_revision", self.next_revision),
            ("previous_generation", self.previous_generation),
            ("next_generation", self.next_generation),
        ):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be non-negative or None.")
        if type(self.removed_message_count) is not int or self.removed_message_count < 0:
            raise ValueError("removed_message_count must be non-negative.")
        if type(self.summary_removed) is not bool:
            raise TypeError("summary_removed must be a boolean.")
        if type(self.ram_was_loaded) is not bool:
            raise TypeError("ram_was_loaded must be a boolean.")
        if type(self.persistence_enabled) is not bool:
            raise TypeError("persistence_enabled must be a boolean.")
        if self.persistent_record_existed is not None and type(
            self.persistent_record_existed
        ) is not bool:
            raise TypeError("persistent_record_existed must be a boolean or None.")
        if self.status is ContextMutationStatus.APPLIED:
            if self.removed_message_count != 2 or self.summary_removed:
                raise ValueError("remove-last-exchange must remove exactly two messages only.")
        elif self.removed_message_count != 0 or self.summary_removed:
            raise ValueError("Unapplied mutations cannot report removed content.")


@dataclass(frozen=True, slots=True)
class _MutationSourceRead:
    """Internal raw source selected while the shared per-key serializer is held."""

    selected_source: ContextMutationSource
    ram_was_loaded: bool
    persistence_enabled: bool
    persistent_record_existed: bool | None
    persistent_revision: int | None
    ram_generation: int | None
    summarized_through_sequence: int
    messages: tuple[ConversationMessage, ...] = field(repr=False)
    summary: ConversationSummary | None = field(repr=False)


class ContextMutationService:
    """Apply exact, bounded formal-context mutations without transport concerns."""

    def __init__(
        self,
        context_manager: ContextManager,
        context_persistence: ContextPersistenceService | None = None,
    ) -> None:
        self._context_manager = context_manager
        self._context_persistence = context_persistence

    async def prepare_remove_last_exchange(
        self, key: ConversationKey, *, guild_id: int, channel_id: int
    ) -> ContextMutationPreparation:
        """Read a content-free plan without mutating RAM, durable state, or locks."""
        _validate_target(key.scope, guild_id, channel_id)
        try:
            async with self._context_manager.try_mutation_scope(key):
                source = await self._read_source(key)
                return self._prepare(
                    key, guild_id=guild_id, channel_id=channel_id, source=source
                )
        except ContextMutationBusyError:
            return ContextMutationPreparation(
                scope=key.scope,
                guild_id=guild_id,
                channel_id=channel_id,
                operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
                status=ContextMutationStatus.BUSY,
                selected_source="none",
            )

    async def remove_last_exchange(
        self,
        key: ConversationKey,
        *,
        guild_id: int,
        channel_id: int,
        precondition: ContextMutationPrecondition,
    ) -> ContextMutationResult:
        """Remove exactly one validated retained user/assistant tail pair.

        Persistent paths save the complete proposed state with one exact CAS first.
        RAM changes only after that durable write succeeds, and conflicts never retry.
        """
        _validate_target(key.scope, guild_id, channel_id)
        if not isinstance(precondition, ContextMutationPrecondition):
            raise TypeError("precondition must be a ContextMutationPrecondition.")
        try:
            async with self._context_manager.try_mutation_scope(key):
                source = await self._read_source(key)
                preparation = self._prepare(
                    key, guild_id=guild_id, channel_id=channel_id, source=source
                )
                if (
                    preparation.status is not ContextMutationStatus.READY
                    or preparation.precondition != precondition
                ):
                    return self._result(
                        key,
                        guild_id=guild_id,
                        channel_id=channel_id,
                        status=ContextMutationStatus.STALE_PRECONDITION,
                        source=source,
                    )

                next_messages = source.messages[:-2]
                if source.persistence_enabled:
                    assert self._context_persistence is not None
                    assert source.persistent_revision is not None
                    outcome = await self._context_persistence.save_state_for_mutation(
                        key,
                        messages=next_messages,
                        summary=source.summary,
                        summarized_through_sequence=source.summarized_through_sequence,
                        expected_revision=source.persistent_revision,
                    )
                    if not outcome.written:
                        return self._result(
                            key,
                            guild_id=guild_id,
                            channel_id=channel_id,
                            status=ContextMutationStatus.STALE_PRECONDITION,
                            source=source,
                        )
                    next_generation = await self._complete_post_cas_finalization(
                        key,
                        source=source,
                        messages=next_messages,
                        outcome=outcome,
                    )
                    return self._result(
                        key,
                        guild_id=guild_id,
                        channel_id=channel_id,
                        status=ContextMutationStatus.APPLIED,
                        source=source,
                        next_revision=outcome.state_revision,
                        next_generation=next_generation,
                        removed_message_count=2,
                    )

                await self._context_manager.replace_state(
                    key, messages=next_messages, summary=source.summary
                )
                return self._result(
                    key,
                    guild_id=guild_id,
                    channel_id=channel_id,
                    status=ContextMutationStatus.APPLIED,
                    source=source,
                    next_generation=await self._context_manager.get_generation(key),
                    removed_message_count=2,
                )
        except ContextMutationBusyError:
            return ContextMutationResult(
                scope=key.scope,
                guild_id=guild_id,
                channel_id=channel_id,
                operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
                status=ContextMutationStatus.BUSY,
                selected_source="none",
                previous_revision=None,
                next_revision=None,
                previous_generation=None,
                next_generation=None,
                removed_message_count=0,
                summary_removed=False,
                ram_was_loaded=False,
                persistence_enabled=self._persistence_enabled,
                persistent_record_existed=None,
            )

    @property
    def _persistence_enabled(self) -> bool:
        return bool(
            self._context_persistence is not None and self._context_persistence.enabled
        )

    async def _read_source(self, key: ConversationKey) -> _MutationSourceRead:
        """Use RAM when loaded; otherwise make one non-loading mutation read."""
        ram_state = await self._context_manager.get_state(key)
        persistence_enabled = self._persistence_enabled
        if persistence_enabled:
            assert self._context_persistence is not None
            ram_loaded = self._context_persistence.is_loaded(key)
            if ram_loaded:
                return _MutationSourceRead(
                    selected_source="ram",
                    ram_was_loaded=True,
                    persistence_enabled=True,
                    persistent_record_existed=self._context_persistence.loaded_record_exists(
                        key
                    ),
                    persistent_revision=self._context_persistence.loaded_revision(key),
                    ram_generation=await self._context_manager.get_generation(key),
                    summarized_through_sequence=(
                        self._context_persistence.loaded_summarized_through(key)
                    ),
                    messages=ram_state.messages,
                    summary=ram_state.summary,
                )
            durable = await self._context_persistence.load_state_for_mutation(key)
            if durable.exists:
                return _MutationSourceRead(
                    selected_source="persistent",
                    ram_was_loaded=False,
                    persistence_enabled=True,
                    persistent_record_existed=True,
                    persistent_revision=durable.state_revision,
                    ram_generation=None,
                    summarized_through_sequence=durable.summarized_through_sequence,
                    messages=durable.messages,
                    summary=durable.summary,
                )
            return _MutationSourceRead(
                selected_source="none",
                ram_was_loaded=False,
                persistence_enabled=True,
                persistent_record_existed=False,
                persistent_revision=None,
                ram_generation=None,
                summarized_through_sequence=0,
                messages=(),
                summary=None,
            )

        if ram_state.messages or ram_state.summary is not None:
            return _MutationSourceRead(
                selected_source="ram",
                ram_was_loaded=True,
                persistence_enabled=False,
                persistent_record_existed=None,
                persistent_revision=None,
                ram_generation=await self._context_manager.get_generation(key),
                summarized_through_sequence=0,
                messages=ram_state.messages,
                summary=ram_state.summary,
            )
        return _MutationSourceRead(
            selected_source="none",
            ram_was_loaded=False,
            persistence_enabled=False,
            persistent_record_existed=None,
            persistent_revision=None,
            ram_generation=None,
            summarized_through_sequence=0,
            messages=(),
            summary=None,
        )

    async def _complete_post_cas_finalization(
        self,
        key: ConversationKey,
        *,
        source: _MutationSourceRead,
        messages: tuple[ConversationMessage, ...],
        outcome: MemoryWriteResult,
    ) -> int | None:
        """Finish a durable mutation before releasing the per-key mutation scope.

        Once an exact CAS write succeeds, its RAM replacement and local revision
        bookkeeping form one commit-finalization unit. Shielding the owned task
        is not enough by itself: a cancelled caller waits for that task to finish
        while the surrounding mutation scope remains held, then receives its
        original cancellation.
        """
        finalization = asyncio.create_task(
            self._finalize_post_cas_mutation(
                key,
                source=source,
                messages=messages,
                outcome=outcome,
            )
        )
        caller_cancelled = False
        while True:
            try:
                next_generation = await asyncio.shield(finalization)
                break
            except asyncio.CancelledError:
                caller_cancelled = True
                if finalization.cancelled():
                    raise ContextMutationFinalizationError(
                        "Persistent context mutation finalization was cancelled."
                    ) from None

        if caller_cancelled:
            raise asyncio.CancelledError
        return next_generation

    async def _finalize_post_cas_mutation(
        self,
        key: ConversationKey,
        *,
        source: _MutationSourceRead,
        messages: tuple[ConversationMessage, ...],
        outcome: MemoryWriteResult,
    ) -> int | None:
        """Synchronize RAM and loaded metadata after one durable CAS success."""
        assert self._context_persistence is not None
        try:
            if source.ram_was_loaded:
                await self._context_manager.replace_state(
                    key, messages=messages, summary=source.summary
                )
                next_generation = await self._context_manager.get_generation(key)
            else:
                next_generation = None
            await self._context_persistence.record_mutation_write(key, outcome)
            return next_generation
        except Exception as error:
            if source.ram_was_loaded:
                await self._context_persistence.invalidate_loaded_mutation_state(key)
            logger.error(
                "Context mutation finalization failed error_type=%s content_logged=false.",
                type(error).__name__,
            )
            raise ContextMutationFinalizationError(
                "Persistent context mutation finalization could not complete safely."
            ) from None

    def _prepare(
        self,
        key: ConversationKey,
        *,
        guild_id: int,
        channel_id: int,
        source: _MutationSourceRead,
    ) -> ContextMutationPreparation:
        status = ContextMutationStatus.NO_CONTEXT
        if source.messages or source.summary is not None:
            status = ContextMutationStatus.NO_COMPLETE_TAIL_EXCHANGE
            if len(source.messages) >= 2 and (
                source.messages[-2].role == "user"
                and source.messages[-1].role == "assistant"
            ):
                status = ContextMutationStatus.READY
        precondition = (
            ContextMutationPrecondition(
                operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
                selected_source=source.selected_source,
                ram_generation=source.ram_generation,
                persistent_revision=source.persistent_revision,
                persistence_enabled=source.persistence_enabled,
                persistent_record_existed=source.persistent_record_existed,
                retained_message_count=len(source.messages),
                summary_revision=(
                    source.summary.revision if source.summary is not None else None
                ),
            )
            if status is ContextMutationStatus.READY
            else None
        )
        return ContextMutationPreparation(
            scope=key.scope,
            guild_id=guild_id,
            channel_id=channel_id,
            operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            status=status,
            selected_source=source.selected_source,
            precondition=precondition,
        )

    @staticmethod
    def _result(
        key: ConversationKey,
        *,
        guild_id: int,
        channel_id: int,
        status: ContextMutationStatus,
        source: _MutationSourceRead,
        next_revision: int | None = None,
        next_generation: int | None = None,
        removed_message_count: int = 0,
    ) -> ContextMutationResult:
        return ContextMutationResult(
            scope=key.scope,
            guild_id=guild_id,
            channel_id=channel_id,
            operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            status=status,
            selected_source=source.selected_source,
            previous_revision=source.persistent_revision,
            next_revision=next_revision,
            previous_generation=source.ram_generation,
            next_generation=next_generation,
            removed_message_count=removed_message_count,
            summary_removed=False,
            ram_was_loaded=source.ram_was_loaded,
            persistence_enabled=source.persistence_enabled,
            persistent_record_existed=source.persistent_record_existed,
        )


def _validate_target(scope: ContextScope, guild_id: int, channel_id: int) -> None:
    if not isinstance(scope, ContextScope):
        raise TypeError("scope must be a ContextScope.")
    if type(guild_id) is not int or guild_id <= 0:
        raise ValueError("guild_id must be a positive integer.")
    if type(channel_id) is not int or channel_id <= 0:
        raise ValueError("channel_id must be a positive integer.")
