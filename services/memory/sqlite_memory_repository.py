"""Async-friendly SQLite repository for optional durable text context only."""

import asyncio
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from services.conversation_summary import ConversationSummary
from services.llm.base import ConversationMessage

from .context_key import KEY_VERSION, PersistentContextKey, PersistentContextKeyError
from .models import (
    MemoryDatabaseStatus,
    MemoryWriteResult,
    PersistedConversationState,
    PersistentContextInspectionSnapshot,
    PersistentContextMetadata,
    PersistentContextMutationSnapshot,
)


MEMORY_SCHEMA_VERSION = 1


class MemoryRepositoryError(RuntimeError):
    """Raised when durable memory cannot safely access its dedicated SQLite DB."""


class MemoryRevisionConflictError(MemoryRepositoryError):
    """Retained for callers needing an explicit optimistic-concurrency signal."""


class SQLiteMemoryRepository:
    """Store formal text messages and summaries using short worker-thread operations.

    This repository deliberately has no Discord, provider, prompt, image or usage
    ledger dependency. Each operation opens and closes its own SQLite connection so
    blocking I/O never runs on the Discord event loop.
    """

    def __init__(self, database_path: Path, *, busy_timeout_ms: int = 5_000) -> None:
        if not isinstance(database_path, Path):
            raise TypeError("database_path must be a pathlib.Path.")
        if type(busy_timeout_ms) is not int or busy_timeout_ms <= 0:
            raise ValueError("busy_timeout_ms must be a positive integer.")
        self._database_path = database_path
        self._busy_timeout_ms = busy_timeout_ms
        self._initialized = False
        self._closed = False
        self._initialize_lock = asyncio.Lock()

    @property
    def database_path(self) -> Path:
        return self._database_path

    async def initialize(self) -> None:
        if self._initialized:
            return
        async with self._initialize_lock:
            if self._initialized:
                return
            if self._closed:
                raise MemoryRepositoryError("Memory repository has been closed.")
            try:
                await asyncio.to_thread(self._initialize_sync)
            except (OSError, sqlite3.Error) as error:
                raise MemoryRepositoryError(
                    "Memory database could not be initialized."
                ) from error
            self._initialized = True

    async def aclose(self) -> None:
        """Mark close idempotently; individual SQLite connections are already closed."""
        self._closed = True

    async def load_state(self, context_key: PersistentContextKey) -> PersistedConversationState | None:
        await self.initialize()
        return await self._run(self._load_state_sync, context_key)

    async def load_state_for_mutation(
        self, context_key: PersistentContextKey
    ) -> PersistentContextMutationSnapshot:
        """Read exact durable state for a mutation without touching access metadata."""
        await self.initialize()
        return await self._run(self._load_state_for_mutation_sync, context_key)

    async def save_state(
        self,
        state: PersistedConversationState,
        *,
        expected_revision: int,
        max_recent_messages: int,
    ) -> MemoryWriteResult:
        await self.initialize()
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError("expected_revision must be a non-negative integer.")
        if type(max_recent_messages) is not int or max_recent_messages <= 0:
            raise ValueError("max_recent_messages must be a positive integer.")
        return await self._run(
            self._save_state_sync, state, expected_revision, max_recent_messages
        )

    async def delete_context(self, context_key: PersistentContextKey) -> bool:
        await self.initialize()
        return await self._run(self._delete_context_sync, context_key.storage_key)

    async def get_metadata(
        self, context_key: PersistentContextKey
    ) -> PersistentContextMetadata:
        await self.initialize()
        return await self._run(self._get_metadata_sync, context_key.storage_key)

    async def inspect_context(
        self, context_key: PersistentContextKey
    ) -> PersistentContextInspectionSnapshot:
        """Read one durable context without changing its access metadata.

        Unlike :meth:`load_state`, this method must not lazy-load RAM state or
        update ``last_accessed_at_utc``.  Its raw values are for an internal
        inspection projection only and must never be passed to a formatter.
        """
        await self.initialize()
        return await self._run(self._inspect_context_sync, context_key)

    async def schema_version(self) -> int:
        await self.initialize()
        return await self._run(self._schema_version_sync)

    async def journal_mode(self) -> str:
        await self.initialize()
        return await self._run(self._journal_mode_sync)

    async def database_status(self) -> MemoryDatabaseStatus:
        await self.initialize()
        return await self._run(self._database_status_sync)

    async def cleanup_before(
        self, cutoff_utc: datetime, *, exclude_storage_keys: tuple[str, ...] = ()
    ) -> int:
        await self.initialize()
        return await self._run(
            self._cleanup_before_sync, cutoff_utc, exclude_storage_keys
        )

    async def quick_check(self) -> str:
        await self.initialize()
        return await self._run(self._quick_check_sync)

    async def _run(self, operation: object, *args: object) -> object:
        if self._closed:
            raise MemoryRepositoryError("Memory repository has been closed.")
        try:
            return await asyncio.to_thread(operation, *args)  # type: ignore[arg-type]
        except (OSError, sqlite3.Error, PersistentContextKeyError) as error:
            raise MemoryRepositoryError("Memory database operation failed.") from error

    def _initialize_sync(self) -> None:
        if self._database_path.exists() and self._database_path.is_dir():
            raise MemoryRepositoryError("Memory database path points to a directory.")
        self._database_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS memory_schema_version (version INTEGER NOT NULL)"
                )
                row = connection.execute(
                    "SELECT version FROM memory_schema_version LIMIT 1"
                ).fetchone()
                if row is None:
                    connection.execute(
                        "INSERT INTO memory_schema_version(version) VALUES (?)",
                        (MEMORY_SCHEMA_VERSION,),
                    )
                elif int(row["version"]) != MEMORY_SCHEMA_VERSION:
                    raise MemoryRepositoryError("Unsupported memory database schema version.")
                self._create_schema(connection)
                connection.commit()
            except Exception:
                connection.rollback()
                raise

    @staticmethod
    def _create_schema(connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS conversation_contexts (
                storage_key TEXT PRIMARY KEY,
                key_version INTEGER NOT NULL,
                scope TEXT NOT NULL,
                guild_id INTEGER NULL,
                channel_id INTEGER NULL,
                user_id INTEGER NULL,
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                last_accessed_at_utc TEXT NOT NULL,
                state_revision INTEGER NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS conversation_messages (
                message_id TEXT PRIMARY KEY,
                storage_key TEXT NOT NULL,
                sequence_number INTEGER NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL CHECK(length(trim(content)) > 0),
                author_id INTEGER NULL,
                author_display_name TEXT NULL,
                source_message_id INTEGER NULL,
                created_at_utc TEXT NOT NULL,
                UNIQUE(storage_key, sequence_number),
                FOREIGN KEY(storage_key) REFERENCES conversation_contexts(storage_key)
                    ON DELETE CASCADE
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS conversation_summaries (
                storage_key TEXT PRIMARY KEY,
                summary_text TEXT NOT NULL CHECK(length(trim(summary_text)) > 0),
                revision INTEGER NOT NULL,
                summarized_through_sequence INTEGER NOT NULL,
                source_message_count INTEGER NULL,
                updated_at_utc TEXT NOT NULL,
                FOREIGN KEY(storage_key) REFERENCES conversation_contexts(storage_key)
                    ON DELETE CASCADE
            )
            """
        )
        for statement in (
            "CREATE INDEX IF NOT EXISTS idx_memory_messages_context_created "
            "ON conversation_messages(storage_key, created_at_utc)",
            "CREATE INDEX IF NOT EXISTS idx_memory_contexts_updated "
            "ON conversation_contexts(updated_at_utc)",
            "CREATE INDEX IF NOT EXISTS idx_memory_contexts_accessed "
            "ON conversation_contexts(last_accessed_at_utc)",
        ):
            connection.execute(statement)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self._database_path,
            timeout=self._busy_timeout_ms / 1000,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(f"PRAGMA busy_timeout={self._busy_timeout_ms}")
        return connection

    def _load_state_sync(
        self, context_key: PersistentContextKey
    ) -> PersistedConversationState | None:
        storage_key = context_key.storage_key
        now = _utc_now()
        with closing(self._connect()) as connection:
            context = connection.execute(
                "SELECT * FROM conversation_contexts WHERE storage_key = ?", (storage_key,)
            ).fetchone()
            if context is None:
                return None
            self._validate_context_row(context, context_key)
            messages = tuple(
                ConversationMessage(
                    role=row["role"],
                    content=row["content"],
                    author_id=row["author_id"],
                    author_display_name=row["author_display_name"],
                    created_at_utc=_parse_datetime(row["created_at_utc"]),
                    source_message_id=row["source_message_id"],
                )
                for row in connection.execute(
                    "SELECT * FROM conversation_messages WHERE storage_key = ? "
                    "ORDER BY sequence_number ASC",
                    (storage_key,),
                ).fetchall()
            )
            summary_row = connection.execute(
                "SELECT * FROM conversation_summaries WHERE storage_key = ?", (storage_key,)
            ).fetchone()
            summary = (
                ConversationSummary(
                    text=summary_row["summary_text"],
                    source_message_count=int(summary_row["source_message_count"] or 1),
                    revision=int(summary_row["revision"]),
                )
                if summary_row is not None
                else None
            )
            summarized_through = (
                int(summary_row["summarized_through_sequence"])
                if summary_row is not None
                else 0
            )
            connection.execute(
                "UPDATE conversation_contexts SET last_accessed_at_utc = ? WHERE storage_key = ?",
                (_datetime_text(now), storage_key),
            )
        return PersistedConversationState(
            context_key=context_key,
            messages=messages,
            summary=summary,
            state_revision=int(context["state_revision"]),
            summarized_through_sequence=summarized_through,
            loaded_at_utc=now,
        )

    def _inspect_context_sync(
        self, context_key: PersistentContextKey
    ) -> PersistentContextInspectionSnapshot:
        """Return a durable snapshot from one explicit read transaction only."""
        storage_key = context_key.storage_key
        with closing(self._connect()) as connection:
            connection.execute("BEGIN")
            try:
                context = connection.execute(
                    "SELECT * FROM conversation_contexts WHERE storage_key = ?", (storage_key,)
                ).fetchone()
                if context is None:
                    snapshot = PersistentContextInspectionSnapshot(False, None, (), None)
                else:
                    self._validate_context_row(context, context_key)
                    messages = tuple(
                        ConversationMessage(
                            role=row["role"],
                            content=row["content"],
                            author_id=row["author_id"],
                            author_display_name=row["author_display_name"],
                            created_at_utc=_parse_datetime(row["created_at_utc"]),
                            source_message_id=row["source_message_id"],
                        )
                        for row in connection.execute(
                            "SELECT * FROM conversation_messages WHERE storage_key = ? "
                            "ORDER BY sequence_number ASC",
                            (storage_key,),
                        ).fetchall()
                    )
                    summary_row = connection.execute(
                        "SELECT * FROM conversation_summaries WHERE storage_key = ?", (storage_key,)
                    ).fetchone()
                    summary = (
                        ConversationSummary(
                            text=summary_row["summary_text"],
                            source_message_count=int(summary_row["source_message_count"] or 1),
                            revision=int(summary_row["revision"]),
                        )
                        if summary_row is not None
                        else None
                    )
                    summarized_through_sequence = (
                        int(summary_row["summarized_through_sequence"])
                        if summary_row is not None
                        else 0
                    )
                    snapshot = PersistentContextInspectionSnapshot(
                        exists=True,
                        state_revision=int(context["state_revision"]),
                        messages=messages,
                        summary=summary,
                        summarized_through_sequence=summarized_through_sequence,
                    )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        return snapshot

    def _load_state_for_mutation_sync(
        self, context_key: PersistentContextKey
    ) -> PersistentContextMutationSnapshot:
        """Read all mutation inputs in one transaction without updating access time."""
        storage_key = context_key.storage_key
        with closing(self._connect()) as connection:
            connection.execute("BEGIN")
            try:
                context = connection.execute(
                    "SELECT * FROM conversation_contexts WHERE storage_key = ?",
                    (storage_key,),
                ).fetchone()
                if context is None:
                    snapshot = PersistentContextMutationSnapshot(False, None, 0, (), None)
                else:
                    self._validate_context_row(context, context_key)
                    messages = tuple(
                        ConversationMessage(
                            role=row["role"],
                            content=row["content"],
                            author_id=row["author_id"],
                            author_display_name=row["author_display_name"],
                            created_at_utc=_parse_datetime(row["created_at_utc"]),
                            source_message_id=row["source_message_id"],
                        )
                        for row in connection.execute(
                            "SELECT * FROM conversation_messages WHERE storage_key = ? "
                            "ORDER BY sequence_number ASC",
                            (storage_key,),
                        ).fetchall()
                    )
                    summary_row = connection.execute(
                        "SELECT * FROM conversation_summaries WHERE storage_key = ?",
                        (storage_key,),
                    ).fetchone()
                    summary = (
                        ConversationSummary(
                            text=summary_row["summary_text"],
                            source_message_count=int(
                                summary_row["source_message_count"] or 1
                            ),
                            revision=int(summary_row["revision"]),
                        )
                        if summary_row is not None
                        else None
                    )
                    snapshot = PersistentContextMutationSnapshot(
                        exists=True,
                        state_revision=int(context["state_revision"]),
                        summarized_through_sequence=(
                            int(summary_row["summarized_through_sequence"])
                            if summary_row is not None
                            else 0
                        ),
                        messages=messages,
                        summary=summary,
                    )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        return snapshot

    def _save_state_sync(
        self,
        state: PersistedConversationState,
        expected_revision: int,
        max_recent_messages: int,
    ) -> MemoryWriteResult:
        context_key = state.context_key
        storage_key = context_key.storage_key
        messages = _trim_complete_exchanges(state.messages, max_recent_messages)
        _validate_messages(messages)
        if state.summary is not None and not state.summary.text.strip():
            raise MemoryRepositoryError("Conversation summary must not be blank.")
        now = _utc_now()
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                current = connection.execute(
                    "SELECT state_revision, created_at_utc FROM conversation_contexts WHERE storage_key = ?",
                    (storage_key,),
                ).fetchone()
                current_revision = int(current["state_revision"]) if current else 0
                if current_revision != expected_revision:
                    connection.commit()
                    return MemoryWriteResult(
                        written=False,
                        state_revision=current_revision,
                        message_count=0,
                        summary_revision=None,
                        revision_conflict=True,
                    )
                next_revision = current_revision + 1
                connection.execute(
                    """
                    INSERT INTO conversation_contexts (
                        storage_key, key_version, scope, guild_id, channel_id, user_id,
                        created_at_utc, updated_at_utc, last_accessed_at_utc, state_revision
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(storage_key) DO UPDATE SET
                        key_version=excluded.key_version, scope=excluded.scope,
                        guild_id=excluded.guild_id, channel_id=excluded.channel_id,
                        user_id=excluded.user_id, updated_at_utc=excluded.updated_at_utc,
                        last_accessed_at_utc=excluded.last_accessed_at_utc,
                        state_revision=excluded.state_revision
                    """,
                    (
                        storage_key,
                        context_key.key_version,
                        context_key.scope.value,
                        context_key.guild_id,
                        context_key.channel_id,
                        context_key.user_id,
                        current["created_at_utc"] if current else _datetime_text(now),
                        _datetime_text(now),
                        _datetime_text(now),
                        next_revision,
                    ),
                )
                connection.execute(
                    "DELETE FROM conversation_messages WHERE storage_key = ?", (storage_key,)
                )
                sequence_start = max(1, state.summarized_through_sequence + 1)
                for offset, message in enumerate(messages):
                    sequence = sequence_start + offset
                    connection.execute(
                        """
                        INSERT INTO conversation_messages (
                            message_id, storage_key, sequence_number, role, content,
                            author_id, author_display_name, source_message_id, created_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            f"{storage_key}:{sequence}",
                            storage_key,
                            sequence,
                            message.role,
                            message.content,
                            message.author_id,
                            message.author_display_name,
                            message.source_message_id,
                            _datetime_text(message.created_at_utc or now),
                        ),
                    )
                if state.summary is None:
                    connection.execute(
                        "DELETE FROM conversation_summaries WHERE storage_key = ?", (storage_key,)
                    )
                else:
                    connection.execute(
                        """
                        INSERT INTO conversation_summaries (
                            storage_key, summary_text, revision, summarized_through_sequence,
                            source_message_count, updated_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(storage_key) DO UPDATE SET
                            summary_text=excluded.summary_text, revision=excluded.revision,
                            summarized_through_sequence=excluded.summarized_through_sequence,
                            source_message_count=excluded.source_message_count,
                            updated_at_utc=excluded.updated_at_utc
                        """,
                        (
                            storage_key,
                            state.summary.text,
                            state.summary.revision,
                            state.summarized_through_sequence,
                            state.summary.source_message_count,
                            _datetime_text(now),
                        ),
                    )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        return MemoryWriteResult(
            written=True,
            state_revision=next_revision,
            message_count=len(messages),
            summary_revision=state.summary.revision if state.summary is not None else None,
        )

    def _delete_context_sync(self, storage_key: str) -> bool:
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                "DELETE FROM conversation_contexts WHERE storage_key = ?", (storage_key,)
            )
            return cursor.rowcount == 1

    def _get_metadata_sync(self, storage_key: str) -> PersistentContextMetadata:
        with closing(self._connect()) as connection:
            context = connection.execute(
                "SELECT * FROM conversation_contexts WHERE storage_key = ?", (storage_key,)
            ).fetchone()
            if context is None:
                return PersistentContextMetadata(False, None, 0, None, None, None)
            message_count = int(
                connection.execute(
                    "SELECT COUNT(*) FROM conversation_messages WHERE storage_key = ?",
                    (storage_key,),
                ).fetchone()[0]
            )
            summary_row = connection.execute(
                "SELECT revision FROM conversation_summaries WHERE storage_key = ?", (storage_key,)
            ).fetchone()
        return PersistentContextMetadata(
            exists=True,
            state_revision=int(context["state_revision"]),
            recent_message_count=message_count,
            summary_revision=int(summary_row["revision"]) if summary_row else None,
            last_persisted_at_utc=_parse_datetime(context["updated_at_utc"]),
            last_accessed_at_utc=_parse_datetime(context["last_accessed_at_utc"]),
        )

    def _schema_version_sync(self) -> int:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT version FROM memory_schema_version LIMIT 1"
            ).fetchone()
        if row is None:
            raise MemoryRepositoryError("Memory database has no schema version.")
        return int(row["version"])

    def _journal_mode_sync(self) -> str:
        with closing(self._connect()) as connection:
            row = connection.execute("PRAGMA journal_mode").fetchone()
        return str(row[0]).lower()

    def _database_status_sync(self) -> MemoryDatabaseStatus:
        with closing(self._connect()) as connection:
            schema = int(connection.execute(
                "SELECT version FROM memory_schema_version LIMIT 1"
            ).fetchone()[0])
            context_count = int(connection.execute("SELECT COUNT(*) FROM conversation_contexts").fetchone()[0])
            message_count = int(connection.execute("SELECT COUNT(*) FROM conversation_messages").fetchone()[0])
            summary_count = int(connection.execute("SELECT COUNT(*) FROM conversation_summaries").fetchone()[0])
            timestamps = connection.execute(
                "SELECT MIN(updated_at_utc), MAX(updated_at_utc) FROM conversation_contexts"
            ).fetchone()
        return MemoryDatabaseStatus(
            schema_version=schema,
            context_count=context_count,
            message_count=message_count,
            contexts_with_summary=summary_count,
            database_size_bytes=self._database_path.stat().st_size if self._database_path.exists() else 0,
            oldest_updated_at_utc=_parse_datetime(timestamps[0]) if timestamps[0] else None,
            newest_updated_at_utc=_parse_datetime(timestamps[1]) if timestamps[1] else None,
        )

    def _cleanup_before_sync(
        self, cutoff_utc: datetime, exclude_storage_keys: tuple[str, ...]
    ) -> int:
        placeholders = ", ".join("?" for _ in exclude_storage_keys)
        query = "DELETE FROM conversation_contexts WHERE updated_at_utc < ?"
        parameters: list[object] = [_datetime_text(cutoff_utc)]
        if exclude_storage_keys:
            query += f" AND storage_key NOT IN ({placeholders})"
            parameters.extend(exclude_storage_keys)
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                cursor = connection.execute(query, parameters)
                connection.commit()
                return cursor.rowcount
            except Exception:
                connection.rollback()
                raise

    def _quick_check_sync(self) -> str:
        with closing(self._connect()) as connection:
            return str(connection.execute("PRAGMA quick_check").fetchone()[0])

    @staticmethod
    def _validate_context_row(
        row: sqlite3.Row, expected_key: PersistentContextKey
    ) -> None:
        if (
            int(row["key_version"]) != expected_key.key_version
            or row["scope"] != expected_key.scope.value
            or row["guild_id"] != expected_key.guild_id
            or row["channel_id"] != expected_key.channel_id
            or row["user_id"] != expected_key.user_id
        ):
            raise MemoryRepositoryError("Memory context metadata does not match storage key.")


def _trim_complete_exchanges(
    messages: tuple[ConversationMessage, ...], limit: int
) -> tuple[ConversationMessage, ...]:
    trimmed = messages[-limit:]
    if trimmed and trimmed[0].role == "assistant":
        trimmed = trimmed[1:]
    return trimmed


def _validate_messages(messages: tuple[ConversationMessage, ...]) -> None:
    for message in messages:
        if message.role not in {"user", "assistant"}:
            raise MemoryRepositoryError("Only user and assistant messages may persist.")
        if not isinstance(message.content, str) or not message.content.strip():
            raise MemoryRepositoryError("Persisted message content must be non-blank.")


def _utc_now() -> datetime:
    return datetime.now(tz=timezone.utc)


def _datetime_text(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _parse_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(timezone.utc)
