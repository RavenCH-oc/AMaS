"""Content-free, owner-guarded operational view of durable memory."""

from dataclasses import dataclass
from datetime import datetime

from services.memory.persistence_service import ContextPersistenceService


@dataclass(frozen=True, slots=True)
class MemoryStatus:
    """Safe aggregate metadata for `/memory_status`; no context contents or path."""

    enabled: bool
    schema_version: int | None
    context_count: int | None
    message_count: int | None
    contexts_with_summary: int | None
    database_size_bytes: int | None
    oldest_updated_at_utc: datetime | None
    newest_updated_at_utc: datetime | None


class AdminMemoryHandler:
    """Read safe global memory metadata without loading conversation records."""

    def __init__(self, persistence: ContextPersistenceService) -> None:
        self._persistence = persistence

    async def get_status(self) -> MemoryStatus:
        status = await self._persistence.database_status()
        if not self._persistence.enabled:
            return MemoryStatus(False, None, None, None, None, None, None, None)
        if status is None:
            return MemoryStatus(True, None, None, None, None, None, None, None)
        return MemoryStatus(
            enabled=True,
            schema_version=status.schema_version,
            context_count=status.context_count,
            message_count=status.message_count,
            contexts_with_summary=status.contexts_with_summary,
            database_size_bytes=status.database_size_bytes,
            oldest_updated_at_utc=status.oldest_updated_at_utc,
            newest_updated_at_utc=status.newest_updated_at_utc,
        )
