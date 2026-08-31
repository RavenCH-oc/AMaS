"""In-memory, short-term conversation context management."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from services.conversation_summary import ConversationSummary
from services.context_scope import ContextScope
from services.llm.base import ConversationMessage


@dataclass(frozen=True, slots=True)
class ConversationKey:
    """Uniquely identifies one conversation under its configured scope."""

    guild_id: int | None
    channel_id: int | None
    user_id: int | None
    scope: ContextScope = ContextScope.USER_CHANNEL

    def __post_init__(self) -> None:
        if not isinstance(self.scope, ContextScope):
            raise ValueError("ConversationKey scope must be a ContextScope value.")
        if self.scope is ContextScope.GUILD:
            if self.guild_id is None or self.channel_id is not None or self.user_id is not None:
                raise ValueError("Guild-scoped keys must contain only guild_id.")
        elif self.scope is ContextScope.CHANNEL:
            if self.channel_id is None or self.user_id is not None:
                raise ValueError("Channel-scoped keys must contain channel_id without user_id.")
        elif self.scope is ContextScope.USER_CHANNEL:
            if self.channel_id is None or self.user_id is None:
                raise ValueError(
                    "User-channel-scoped keys must contain channel_id and user_id."
                )


@dataclass(slots=True)
class _RequestLockEntry:
    """Track one per-conversation lock and its active users."""

    lock: asyncio.Lock
    users: int = 0


class ContextMutationBusyError(RuntimeError):
    """Raised when a destructive mutation cannot acquire a context exclusively."""


class ContextManager:
    """Store a bounded, in-memory message history for each conversation key."""

    def __init__(self, *, max_messages: int = 12) -> None:
        if max_messages < 1:
            raise ValueError("max_messages must be at least 1.")

        self._max_messages = max_messages
        self._messages: dict[ConversationKey, list[ConversationMessage]] = {}
        self._summaries: dict[ConversationKey, ConversationSummary] = {}
        self._generations: dict[ConversationKey, int] = {}
        self._messages_lock = asyncio.Lock()
        self._request_locks: dict[ConversationKey, _RequestLockEntry] = {}
        self._request_locks_guard = asyncio.Lock()

    async def get_messages(
        self, key: ConversationKey
    ) -> tuple[ConversationMessage, ...]:
        """Return an immutable snapshot of the current short-term history."""
        async with self._messages_lock:
            return tuple(self._messages.get(key, ()))

    async def append_message(
        self, key: ConversationKey, message: ConversationMessage
    ) -> None:
        """Append one user or assistant message and enforce the message limit."""
        self._validate_message(message)
        async with self._messages_lock:
            self._append_unlocked(key, message)
            self._increment_generation_unlocked(key)

    async def append_exchange(
        self,
        key: ConversationKey,
        user_message: ConversationMessage,
        assistant_message: ConversationMessage,
    ) -> None:
        """Atomically append a completed user-assistant exchange."""
        self._validate_message(user_message)
        self._validate_message(assistant_message)

        async with self._messages_lock:
            self._append_unlocked(key, user_message)
            self._append_unlocked(key, assistant_message)
            self._increment_generation_unlocked(key)

    async def get_summary(self, key: ConversationKey) -> ConversationSummary | None:
        """Return the current immutable summary for one conversation key."""
        async with self._messages_lock:
            return self._summaries.get(key)

    async def get_state(
        self, key: ConversationKey
    ) -> "ContextStateSnapshot":
        """Return one immutable RAM snapshot without exposing mutable storage."""
        async with self._messages_lock:
            return ContextStateSnapshot(
                messages=tuple(self._messages.get(key, ())),
                summary=self._summaries.get(key),
            )

    async def get_generation(self, key: ConversationKey) -> int:
        """Return the process-local monotonic generation without mutating state."""
        async with self._messages_lock:
            return self._generations.get(key, 0)

    async def replace_state(
        self,
        key: ConversationKey,
        *,
        messages: tuple[ConversationMessage, ...],
        summary: ConversationSummary | None,
    ) -> None:
        """Atomically install a validated persistence snapshot into RAM."""
        if len(messages) > self._max_messages:
            raise ValueError("Persisted messages exceed the configured RAM limit.")
        for message in messages:
            self._validate_message(message)
        async with self._messages_lock:
            if messages:
                self._messages[key] = list(messages)
            else:
                self._messages.pop(key, None)
            if summary is None:
                self._summaries.pop(key, None)
            else:
                self._summaries[key] = summary
            self._increment_generation_unlocked(key)

    async def commit_summary(
        self,
        key: ConversationKey,
        *,
        expected_messages: tuple[ConversationMessage, ...],
        summary: ConversationSummary,
        remove_message_count: int,
    ) -> bool:
        """Atomically replace a verified history prefix with a new summary."""
        if not expected_messages or remove_message_count != len(expected_messages):
            return False

        async with self._messages_lock:
            history = self._messages.get(key, [])
            if tuple(history[:remove_message_count]) != expected_messages:
                return False

            previous_summary = self._summaries.get(key)
            next_revision = (previous_summary.revision if previous_summary else 0) + 1
            committed_summary = ConversationSummary(
                text=summary.text,
                source_message_count=summary.source_message_count,
                revision=next_revision,
            )
            self._summaries[key] = committed_summary
            del history[:remove_message_count]
            if not history:
                self._messages.pop(key, None)
            self._increment_generation_unlocked(key)
            return True

    async def clear(self, key: ConversationKey) -> None:
        """Remove all short-term history and its summary for one conversation key."""
        async with self._messages_lock:
            self._messages.pop(key, None)
            self._summaries.pop(key, None)
            self._increment_generation_unlocked(key)

    async def discard_state_for_durable_recovery(self, key: ConversationKey) -> None:
        """Discard RAM only after a durable post-commit finalization failure.

        This never changes durable state. It makes a stale RAM snapshot
        unavailable as an authoritative source until the normal safe load path
        restores the exact durable state.
        """
        async with self._messages_lock:
            self._messages.pop(key, None)
            self._summaries.pop(key, None)
            self._increment_generation_unlocked(key)

    async def has_active_request_lock(self, key: ConversationKey) -> bool:
        """Return lock presence without creating an entry or waiting on its lock."""
        async with self._request_locks_guard:
            return key in self._request_locks

    @asynccontextmanager
    async def request_scope(self, key: ConversationKey) -> AsyncIterator[None]:
        """Serialize complete LLM requests for one key without blocking other keys."""
        async with self._request_locks_guard:
            entry = self._request_locks.get(key)
            if entry is None:
                entry = _RequestLockEntry(lock=asyncio.Lock())
                self._request_locks[key] = entry
            entry.users += 1

        try:
            async with entry.lock:
                yield
        finally:
            async with self._request_locks_guard:
                entry.users -= 1
                if entry.users == 0 and self._request_locks.get(key) is entry:
                    del self._request_locks[key]

    @asynccontextmanager
    async def try_mutation_scope(self, key: ConversationKey) -> AsyncIterator[None]:
        """Acquire the shared per-key serializer only when no request already exists.

        The registry decision and lock acquisition happen while the registry guard is
        held.  A normal request can therefore neither slip between a busy check and
        mutation acquisition nor run concurrently with a successful mutation.
        """
        async with self._request_locks_guard:
            if key in self._request_locks:
                raise ContextMutationBusyError("Conversation context is busy.")
            entry = _RequestLockEntry(lock=asyncio.Lock(), users=1)
            self._request_locks[key] = entry
            await entry.lock.acquire()

        try:
            yield
        finally:
            entry.lock.release()
            async with self._request_locks_guard:
                entry.users -= 1
                if entry.users == 0 and self._request_locks.get(key) is entry:
                    del self._request_locks[key]

    def _append_unlocked(self, key: ConversationKey, message: ConversationMessage) -> None:
        history = self._messages.setdefault(key, [])
        history.append(message)
        overflow = len(history) - self._max_messages
        if overflow > 0:
            del history[:overflow]

    def _increment_generation_unlocked(self, key: ConversationKey) -> None:
        self._generations[key] = self._generations.get(key, 0) + 1

    @staticmethod
    def _validate_message(message: ConversationMessage) -> None:
        if message.role not in {"user", "assistant"}:
            raise ValueError("Context messages must have role 'user' or 'assistant'.")
        if not isinstance(message.content, str) or not message.content.strip():
            raise ValueError("Context messages must have non-blank content.")


@dataclass(frozen=True, slots=True)
class ContextStateSnapshot:
    """Immutable recent-message and summary state used by persistence only."""

    messages: tuple[ConversationMessage, ...]
    summary: ConversationSummary | None
