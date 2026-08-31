"""Coordinate optional durable snapshots with the RAM context manager.

This module deliberately only knows about formal ``ConversationMessage`` values
and ``ConversationSummary``.  Transient Discord data (ambient messages, reply
context, attachments and provider payloads) never crosses this boundary.
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import AsyncIterator

from services.config_loader import MemoryPersistenceSettings
from services.conversation_summary import ConversationSummary
from services.context_manager import ContextManager, ConversationKey
from services.llm.base import ConversationMessage
from services.observability.error_classifier import ErrorCategory
from services.observability.health_registry import HealthRegistry

from .context_key import PersistentContextKey
from .models import (
    MemoryDatabaseStatus,
    MemoryWriteResult,
    PersistedConversationState,
    PersistentContextInspectionSnapshot,
    PersistentContextMetadata,
    PersistentContextMutationSnapshot,
)
from .sqlite_memory_repository import SQLiteMemoryRepository


logger = logging.getLogger(__name__)


class ContextMemoryLoadError(RuntimeError):
    """Raised before provider work when a durable context cannot be loaded."""


class ContextMemoryClearError(RuntimeError):
    """Raised when a durable clear could not finish before RAM is changed."""


class ContextMemoryInspectionError(RuntimeError):
    """Raised when a read-only durable inspection cannot complete safely."""


class ContextMemoryMutationError(RuntimeError):
    """Raised when an exact durable context mutation cannot complete safely."""


@dataclass(slots=True)
class _LoadLockEntry:
    lock: asyncio.Lock
    users: int = 0


class ContextPersistenceService:
    """One-time lazy loads and bounded durable snapshots for formal text state.

    Callers must hold ``ContextManager.request_scope(key)`` while invoking
    ``ensure_loaded``, ``persist_snapshot`` or ``clear``.  That ordering means a
    second request for the same key cannot observe old RAM state while the first
    request is being restored or persisted.
    """

    def __init__(
        self,
        context_manager: ContextManager,
        settings: MemoryPersistenceSettings,
        repository: SQLiteMemoryRepository | None = None,
        *,
        health_registry: HealthRegistry | None = None,
    ) -> None:
        if settings.enabled != (repository is not None):
            raise ValueError(
                "An enabled memory persistence service requires one repository; "
                "a disabled service must not receive one."
            )
        self._context_manager = context_manager
        self._settings = settings
        self._repository = repository
        self._health_registry = health_registry
        self._loaded_keys: set[ConversationKey] = set()
        self._revisions: dict[ConversationKey, int] = {}
        self._summarized_through: dict[ConversationKey, int] = {}
        self._record_exists: dict[ConversationKey, bool] = {}
        self._load_locks: dict[ConversationKey, _LoadLockEntry] = {}
        self._load_locks_guard = asyncio.Lock()
        self._last_cleanup_failed = False

    @property
    def enabled(self) -> bool:
        """Whether persistent memory is active for this process."""
        return self._repository is not None

    def is_loaded(self, key: ConversationKey) -> bool:
        """Return local load metadata only; never open the database."""
        return key in self._loaded_keys

    def loaded_revision(self, key: ConversationKey) -> int:
        """Return the local exact-CAS revision for an already loaded key."""
        if key not in self._loaded_keys:
            raise ValueError("Persistent context is not loaded for this key.")
        return self._revisions.get(key, 0)

    def loaded_summarized_through(self, key: ConversationKey) -> int:
        """Return local summary progress for an already loaded key."""
        if key not in self._loaded_keys:
            raise ValueError("Persistent context is not loaded for this key.")
        return self._summarized_through.get(key, 0)

    def loaded_record_exists(self, key: ConversationKey) -> bool:
        """Return process-known durable-record state without a database read."""
        if key not in self._loaded_keys:
            raise ValueError("Persistent context is not loaded for this key.")
        return self._record_exists.get(key, self._revisions.get(key, 0) > 0)

    @property
    def last_cleanup_failed(self) -> bool:
        """Expose safe startup-cleanup outcome without retaining error content."""
        return self._last_cleanup_failed

    async def ensure_loaded(self, key: ConversationKey) -> None:
        """Restore one key at most once without overwriting newer RAM state."""
        if not self.enabled or key in self._loaded_keys:
            return
        async with self._load_scope(key):
            if key in self._loaded_keys:
                return
            # A caller can seed RAM in tests or during a future migration.  Never
            # replace such state with an older SQLite snapshot.
            ram_state = await self._context_manager.get_state(key)
            if ram_state.messages or ram_state.summary is not None:
                self._loaded_keys.add(key)
                self._revisions[key] = 0
                self._summarized_through[key] = 0
                self._record_exists[key] = False
                return
            try:
                state = await self._require_repository().load_state(
                    PersistentContextKey.from_conversation_key(key)
                )
            except Exception as error:
                await self._record_error(error, operation="load")
                raise ContextMemoryLoadError(
                    "Persistent conversation memory could not be loaded."
                ) from error
            if state is not None:
                try:
                    await self._context_manager.replace_state(
                        key, messages=state.messages, summary=state.summary
                    )
                except (TypeError, ValueError) as error:
                    await self._record_error(error, operation="load_validation")
                    raise ContextMemoryLoadError(
                        "Persistent conversation memory contains invalid state."
                    ) from error
                self._revisions[key] = state.state_revision
                self._summarized_through[key] = state.summarized_through_sequence
                self._record_exists[key] = True
            else:
                self._revisions[key] = 0
                self._summarized_through[key] = 0
                self._record_exists[key] = False
            self._loaded_keys.add(key)
            await self._record_load()

    async def persist_snapshot(
        self,
        key: ConversationKey,
        *,
        summarized_message_count: int = 0,
    ) -> bool:
        """Persist a complete RAM snapshot, retrying one revision conflict only.

        A failure is deliberately non-fatal after an LLM answer exists: RAM and
        the Discord response remain valid, while observability reports degraded
        persistence.  It never causes a provider retry.
        """
        if not self.enabled:
            return True
        if key not in self._loaded_keys:
            try:
                await self.ensure_loaded(key)
            except ContextMemoryLoadError:
                return False
        if type(summarized_message_count) is not int or summarized_message_count < 0:
            raise ValueError("summarized_message_count must be a non-negative integer.")

        expected_revision = self._revisions.get(key, 0)
        if summarized_message_count:
            self._summarized_through[key] = (
                self._summarized_through.get(key, 0) + summarized_message_count
            )
        for attempt in range(2):
            try:
                ram_state = await self._context_manager.get_state(key)
                state = PersistedConversationState(
                    context_key=PersistentContextKey.from_conversation_key(key),
                    messages=ram_state.messages,
                    summary=ram_state.summary,
                    state_revision=expected_revision,
                    summarized_through_sequence=self._summarized_through.get(key, 0),
                    loaded_at_utc=_utc_now(),
                )
                outcome = await self._require_repository().save_state(
                    state,
                    expected_revision=expected_revision,
                    max_recent_messages=(
                        self._settings.max_recent_messages_per_context
                    ),
                )
            except Exception as error:
                await self._record_error(error, operation="write")
                return False
            if outcome.written:
                self._revisions[key] = outcome.state_revision
                self._record_exists[key] = True
                await self._record_write()
                return True
            if not outcome.revision_conflict or attempt:
                await self._record_error(
                    RuntimeError("persistent state revision conflict"),
                    operation="write_conflict",
                )
                return False
            expected_revision = outcome.state_revision
        return False

    async def load_state_for_mutation(
        self, key: ConversationKey
    ) -> PersistentContextMutationSnapshot:
        """Read one authoritative durable state without loading RAM or touching access time."""
        if not self.enabled:
            raise ContextMemoryMutationError("Persistent context mutation is disabled.")
        try:
            return await self._require_repository().load_state_for_mutation(
                PersistentContextKey.from_conversation_key(key)
            )
        except Exception as error:
            await self._record_mutation_error(error, operation="mutation_read")
            raise ContextMemoryMutationError(
                "Persistent context could not be read for mutation."
            ) from None

    async def save_state_for_mutation(
        self,
        key: ConversationKey,
        *,
        messages: tuple[ConversationMessage, ...],
        summary: ConversationSummary | None,
        summarized_through_sequence: int,
        expected_revision: int,
    ) -> MemoryWriteResult:
        """Perform one exact-CAS full-state save without conflict retry.

        The caller owns durable-first ordering and must update RAM only after a
        successful outcome.  This method deliberately does not alter loaded-key
        revision bookkeeping until :meth:`record_mutation_write` is called.
        """
        if not self.enabled:
            raise ContextMemoryMutationError("Persistent context mutation is disabled.")
        try:
            state = PersistedConversationState(
                context_key=PersistentContextKey.from_conversation_key(key),
                messages=messages,
                summary=summary,
                state_revision=expected_revision,
                summarized_through_sequence=summarized_through_sequence,
                loaded_at_utc=_utc_now(),
            )
            return await self._require_repository().save_state(
                state,
                expected_revision=expected_revision,
                max_recent_messages=self._settings.max_recent_messages_per_context,
            )
        except Exception as error:
            await self._record_mutation_error(error, operation="mutation_write")
            raise ContextMemoryMutationError(
                "Persistent context could not be saved for mutation."
            ) from None

    async def record_mutation_write(
        self, key: ConversationKey, outcome: MemoryWriteResult
    ) -> None:
        """Advance local bookkeeping only after durable-first RAM synchronization."""
        if not outcome.written:
            raise ValueError("Only a successful mutation write can be recorded.")
        if key in self._loaded_keys:
            self._revisions[key] = outcome.state_revision
            self._record_exists[key] = True
        await self._record_write()

    async def invalidate_loaded_mutation_state(self, key: ConversationKey) -> None:
        """Discard a loaded RAM key after durable state committed but finalization failed.

        The durable CAS is intentionally not rolled back. Dropping both RAM and
        local loaded metadata prevents a later generic snapshot from treating a
        stale in-process state as authoritative; the next normal load restores
        the durable state instead.
        """
        await self._context_manager.discard_state_for_durable_recovery(key)
        self._loaded_keys.discard(key)
        self._revisions.pop(key, None)
        self._summarized_through.pop(key, None)
        self._record_exists.pop(key, None)

    async def clear(self, key: ConversationKey) -> None:
        """Delete SQLite state first, then clear RAM, preserving clear semantics."""
        if self.enabled:
            try:
                await self._require_repository().delete_context(
                    PersistentContextKey.from_conversation_key(key)
                )
            except Exception as error:
                await self._record_error(error, operation="clear")
                raise ContextMemoryClearError(
                    "Persistent conversation memory could not be cleared."
                ) from error
        await self._context_manager.clear(key)
        self._loaded_keys.add(key)
        self._revisions[key] = 0
        self._summarized_through[key] = 0
        self._record_exists[key] = False
        if self.enabled:
            await self._record_write()

    async def get_metadata(self, key: ConversationKey) -> PersistentContextMetadata | None:
        """Return safe persistent metadata without loading the conversation."""
        if not self.enabled:
            return None
        try:
            return await self._require_repository().get_metadata(
                PersistentContextKey.from_conversation_key(key)
            )
        except Exception as error:
            await self._record_error(error, operation="metadata")
            return None

    async def inspect_metadata(
        self, key: ConversationKey
    ) -> PersistentContextMetadata | None:
        """Read durable metadata for an admin inspection without failure fallback.

        Inspection must fail closed: a database read error is distinguishable
        from a missing durable context, so it is surfaced to the command rather
        than being represented as an empty snapshot.
        """
        if not self.enabled:
            return None
        try:
            return await self._require_repository().get_metadata(
                PersistentContextKey.from_conversation_key(key)
            )
        except Exception as error:
            await self._record_inspection_error(error, operation="inspection_metadata")
            raise ContextMemoryInspectionError(
                "Persistent context metadata could not be inspected."
            ) from error

    async def inspect_context(
        self, key: ConversationKey
    ) -> PersistentContextInspectionSnapshot | None:
        """Read durable content internally without RAM lazy-loading or writes."""
        if not self.enabled:
            return None
        try:
            return await self._require_repository().inspect_context(
                PersistentContextKey.from_conversation_key(key)
            )
        except Exception as error:
            await self._record_inspection_error(error, operation="inspection_snapshot")
            raise ContextMemoryInspectionError(
                "Persistent context snapshot could not be inspected."
            ) from error

    async def database_status(self) -> MemoryDatabaseStatus | None:
        """Return aggregate safe metadata for an explicitly guarded command."""
        if not self.enabled:
            return None
        try:
            return await self._require_repository().database_status()
        except Exception as error:
            await self._record_error(error, operation="database_status")
            return None

    async def cleanup_expired(self) -> int:
        """Delete inactive, non-loaded contexts older than the configured retention."""
        if not self.enabled:
            return 0
        cutoff = _utc_now() - timedelta(days=self._settings.retention_days)
        excluded = tuple(
            PersistentContextKey.from_conversation_key(key).storage_key
            for key in self._loaded_keys
        )
        try:
            deleted = await self._require_repository().cleanup_before(
                cutoff, exclude_storage_keys=excluded
            )
        except Exception as error:
            self._last_cleanup_failed = True
            await self._record_error(error, operation="cleanup")
            return 0
        self._last_cleanup_failed = False
        if self._health_registry is not None:
            await self._health_registry.record_memory_cleanup()
        return deleted

    async def _record_load(self) -> None:
        if self._health_registry is not None:
            await self._health_registry.record_memory_load(
                loaded_context_count=len(self._loaded_keys)
            )

    async def _record_write(self) -> None:
        if self._health_registry is not None:
            await self._health_registry.record_memory_write(
                loaded_context_count=len(self._loaded_keys)
            )

    async def _record_error(self, error: Exception, *, operation: str) -> None:
        logger.error(
            "Persistent memory operation failed operation=%s error_type=%s key_content_logged=false.",
            operation,
            type(error).__name__,
            exc_info=True,
        )
        if self._health_registry is not None:
            await self._health_registry.record_memory_error(ErrorCategory.DATABASE)

    async def _record_inspection_error(self, error: Exception, *, operation: str) -> None:
        """Log inspection failures without emitting raw exception text or traces."""
        logger.error(
            "Persistent memory inspection failed operation=%s error_type=%s "
            "content_logged=false.",
            operation,
            type(error).__name__,
        )
        if self._health_registry is not None:
            await self._health_registry.record_memory_error(ErrorCategory.DATABASE)

    async def _record_mutation_error(self, error: Exception, *, operation: str) -> None:
        """Record a mutation failure without exception text or a content trace."""
        logger.error(
            "Persistent memory mutation failed operation=%s error_type=%s "
            "content_logged=false.",
            operation,
            type(error).__name__,
        )
        if self._health_registry is not None:
            await self._health_registry.record_memory_error(ErrorCategory.DATABASE)

    def _require_repository(self) -> SQLiteMemoryRepository:
        if self._repository is None:
            raise RuntimeError("Persistent memory is disabled.")
        return self._repository

    @asynccontextmanager
    async def _load_scope(self, key: ConversationKey) -> AsyncIterator[None]:
        """Use a temporary per-key singleflight lock without unbounded retention."""
        async with self._load_locks_guard:
            entry = self._load_locks.get(key)
            if entry is None:
                entry = _LoadLockEntry(lock=asyncio.Lock())
                self._load_locks[key] = entry
            entry.users += 1
        try:
            async with entry.lock:
                yield
        finally:
            async with self._load_locks_guard:
                entry.users -= 1
                if entry.users == 0 and self._load_locks.get(key) is entry:
                    del self._load_locks[key]


def _utc_now() -> datetime:
    return datetime.now(tz=timezone.utc)
