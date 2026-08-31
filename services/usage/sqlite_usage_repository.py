"""Async-friendly SQLite repository for content-free usage accounting only."""

import asyncio
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from .cost_calculator import MILLION, ProviderPricing
from .models import (
    ChatUsageReservation, ChatUsageUpgradeDecision, ImageResearchUsageEvent,
    PremiumReservation, QuotaReservation, ReservationSettlementDecision,
    ReverseImageSearchReservation, SearchQuotaReservation, SearchUsageEvent,
    SafetyClassifierUsageEvent,
    SummaryReservationDecision, SummarySettlementDecision, SummaryUsageEvent,
    SummaryUsageReservation, UsageEvent, summary_operation_id,
)


SCHEMA_VERSION = 5


_REQUEST_ADMISSION_PROVIDER = "request_admission"
_UPGRADEABLE_CHAT_PROVIDERS = frozenset(
    {
        "deepseek",
        "qwen_text",
        "qwen_character",
        "qwen_vision",
        "openai_gpt",
        "amas_identity_template",
        "amas_safety_template",
        "text_search_template",
        "image_research_template",
        "continuity_prior_event_template",
        "relationship_continuity_memory_template",
        "relationship_continuity_timing_template",
        "relationship_continuity_return_template",
        "relationship_position_template",
        "relationship_category_boundary_template",
        "user_system_claim_clarification_template",
    }
)
_QWEN_TEXT_PROVIDER_NAMES = frozenset({"qwen_text", "qwen_character"})


class UsageRepositoryError(RuntimeError):
    """Raised when the usage ledger cannot safely access SQLite."""


@dataclass(frozen=True, slots=True)
class QuotaReservationDecision:
    """Atomic image-quota result without revealing other users' consumption."""

    allowed: bool
    reason: str | None
    reservation: QuotaReservation | None


@dataclass(frozen=True, slots=True)
class PremiumReservationDecision:
    """Atomic result of GPT Premium cooldown and daily admission."""

    allowed: bool
    reason: str | None
    reservation: PremiumReservation | None


@dataclass(frozen=True, slots=True)
class ChatUsageReservationDecision:
    """Atomic daily request/token admission result."""

    allowed: bool
    reason: str | None
    reservation: ChatUsageReservation | None


@dataclass(frozen=True, slots=True)
class SearchQuotaReservationDecision:
    allowed: bool
    reason: str | None
    reservation: SearchQuotaReservation | None


@dataclass(frozen=True, slots=True)
class ReverseImageSearchQuotaDecision:
    allowed: bool
    reason: str | None
    reservation: ReverseImageSearchReservation | None


class SQLiteUsageRepository:
    """Store only usage counters, outcomes, and short-lived quota holds.

    Each operation opens a short-lived connection on an ``asyncio.to_thread`` worker.
    That keeps synchronous SQLite I/O out of the Discord event loop and guarantees a
    connection is closed after every transaction, including graceful shutdown.
    """

    def __init__(self, database_path: Path, *, busy_timeout_ms: int = 5_000) -> None:
        if not isinstance(database_path, Path):
            raise TypeError("database_path must be a pathlib.Path.")
        if type(busy_timeout_ms) is not int or busy_timeout_ms <= 0:
            raise ValueError("busy_timeout_ms must be a positive integer.")
        self._database_path = database_path
        self._busy_timeout_ms = busy_timeout_ms
        self._initialized = False
        self._initialize_lock = asyncio.Lock()
        self._closed = False

    @property
    def database_path(self) -> Path:
        """Expose the resolved path for startup diagnostics only."""
        return self._database_path

    async def initialize(self) -> None:
        """Create the schema and indexes once before accepting production traffic."""
        if self._initialized:
            return
        async with self._initialize_lock:
            if self._initialized:
                return
            if self._closed:
                raise UsageRepositoryError("Usage repository has been closed.")
            try:
                await asyncio.to_thread(self._initialize_sync)
            except (OSError, sqlite3.Error) as error:
                raise UsageRepositoryError("Usage database could not be initialized.") from error
            self._initialized = True

    async def aclose(self) -> None:
        """Mark the repository closed; all per-operation SQLite connections are closed."""
        self._closed = True

    async def insert_event(self, event: UsageEvent) -> bool:
        """Insert one idempotent ledger event and report whether it was new."""
        await self.initialize()
        return await self._run(self._insert_event_sync, event)

    async def insert_search_event(self, event: SearchUsageEvent) -> bool:
        await self.initialize()
        return await self._run(self._insert_search_event_sync, event)

    async def insert_image_research_event(self, event: ImageResearchUsageEvent) -> bool:
        """Store one content-free Phase 17D event without changing quotas."""
        await self.initialize()
        return await self._run(self._insert_image_research_event_sync, event)

    async def insert_safety_classifier_event(
        self, event: SafetyClassifierUsageEvent
    ) -> bool:
        """Store one idempotent attempted classifier call without quota effects."""
        await self.initialize()
        return await self._run(self._insert_safety_classifier_event_sync, event)

    async def reserve_summary_usage(
        self,
        *,
        parent_request_id: str,
        operation_index: int,
        operation_type: str = "conversation_summary",
        now_utc: datetime,
        local_usage_date: date,
        guild_id: int | None,
        channel_id: int | None,
        user_id: int,
        estimated_input_tokens: int,
        reserved_output_tokens: int,
        reservation_ttl_seconds: float,
        user_input_token_limit: int,
        user_output_token_limit: int,
        global_deepseek_input_limit: int | None,
        global_deepseek_output_limit: int | None,
        is_owner: bool,
        bypass_user_token_limit: bool,
        bypass_user_cost_limit: bool,
        bypass_reason: str | None,
        cost_limits_enabled: bool,
        user_daily_cost_limit: Decimal | None,
        guild_daily_cost_limit: Decimal | None,
        global_daily_cost_limit: Decimal | None,
        deepseek_pricing: ProviderPricing,
    ) -> SummaryReservationDecision:
        """Reserve only a bounded DeepSeek summary token operation.

        This is intentionally separate from ``chat_usage_reservations``: a
        context summary must share token capacity but must not consume a user's
        externally visible chat-request count.
        """
        await self.initialize()
        return await self._run(
            self._reserve_summary_usage_sync,
            parent_request_id,
            operation_index,
            operation_type,
            now_utc,
            local_usage_date,
            guild_id,
            channel_id,
            user_id,
            estimated_input_tokens,
            reserved_output_tokens,
            reservation_ttl_seconds,
            user_input_token_limit,
            user_output_token_limit,
            global_deepseek_input_limit,
            global_deepseek_output_limit,
            is_owner,
            bypass_user_token_limit,
            bypass_user_cost_limit,
            bypass_reason,
            cost_limits_enabled,
            user_daily_cost_limit,
            guild_daily_cost_limit,
            global_daily_cost_limit,
            deepseek_pricing,
        )

    async def commit_summary_usage_reservation(
        self, reservation: SummaryUsageReservation, event: SummaryUsageEvent
    ) -> SummarySettlementDecision:
        """Atomically write a successful summary event and commit its hold."""
        await self.initialize()
        return await self._run(
            self._commit_summary_usage_reservation_sync, reservation, event
        )

    async def release_summary_usage_reservation(
        self, reservation: SummaryUsageReservation
    ) -> SummarySettlementDecision:
        """Strictly release one matching unattempted or failed summary hold."""
        await self.initialize()
        return await self._run(
            self._release_summary_usage_reservation_sync, reservation
        )

    async def get_summary_operation_state(
        self, operation_id: str
    ) -> SummaryUsageReservation | None:
        """Read only the bounded state required for summary settlement recovery."""
        await self.initialize()
        return await self._run(self._get_summary_operation_state_sync, operation_id)

    async def reconcile_summary_success(
        self, reservation: SummaryUsageReservation, event: SummaryUsageEvent
    ) -> SummarySettlementDecision:
        """Resolve an ambiguous post-commit outcome without inserting another event."""
        await self.initialize()
        return await self._run(
            self._reconcile_summary_settlement_sync,
            reservation,
            event,
            frozenset({"success"}),
            "committed",
        )

    async def reconcile_summary_failure(
        self, reservation: SummaryUsageReservation, event: SummaryUsageEvent
    ) -> SummarySettlementDecision:
        """Resolve an ambiguous failure-event/release outcome idempotently."""
        await self.initialize()
        return await self._run(
            self._reconcile_summary_settlement_sync,
            reservation,
            event,
            frozenset({"provider_error", "timeout"}),
            "released",
        )

    async def record_summary_failure_and_release(
        self, reservation: SummaryUsageReservation, event: SummaryUsageEvent
    ) -> SummarySettlementDecision:
        """Write one attempted-provider failure and release its summary hold."""
        await self.initialize()
        return await self._run(
            self._record_summary_failure_and_release_sync, reservation, event
        )

    async def get_summary_events_for_day(
        self,
        local_usage_date: date,
        *,
        guild_id: int | None = None,
        user_id: int | None = None,
        provider_name: str | None = None,
    ) -> tuple[SummaryUsageEvent, ...]:
        await self.initialize()
        return await self._run(
            self._get_summary_events_for_day_sync,
            local_usage_date,
            guild_id,
            user_id,
            provider_name,
        )

    async def get_summary_events_for_user(
        self, user_id: int, start_date: date, end_date: date
    ) -> tuple[SummaryUsageEvent, ...]:
        await self.initialize()
        return await self._run(
            self._get_summary_events_for_user_sync, user_id, start_date, end_date
        )

    async def get_safety_classifier_events_for_day(
        self,
        local_usage_date: date,
        *,
        guild_id: int | None = None,
        user_id: int | None = None,
        provider_name: str | None = None,
    ) -> tuple[SafetyClassifierUsageEvent, ...]:
        await self.initialize()
        return await self._run(
            self._get_safety_classifier_events_for_day_sync,
            local_usage_date,
            guild_id,
            user_id,
            provider_name,
        )

    async def get_safety_classifier_events_for_user(
        self, user_id: int, start_date: date, end_date: date
    ) -> tuple[SafetyClassifierUsageEvent, ...]:
        await self.initialize()
        return await self._run(
            self._get_safety_classifier_events_for_user_sync,
            user_id,
            start_date,
            end_date,
        )

    async def reserve_search_quota(
        self, *, parent_request_id: str, now_utc: datetime, local_usage_date: date,
        guild_id: int | None, user_id: int, reservation_ttl_seconds: float,
        user_limit: int, guild_limit: int,
    ) -> SearchQuotaReservationDecision:
        await self.initialize()
        return await self._run(
            self._reserve_search_quota_sync, parent_request_id, now_utc, local_usage_date,
            guild_id, user_id, reservation_ttl_seconds, user_limit, guild_limit,
        )

    async def commit_search_reservation(self, reservation: SearchQuotaReservation) -> bool:
        await self.initialize()
        return await self._run(self._commit_search_reservation_sync, reservation)

    async def release_search_reservation(self, reservation: SearchQuotaReservation) -> bool:
        await self.initialize()
        return await self._run(self._release_search_reservation_sync, reservation.parent_request_id)

    async def reserve_reverse_image_search_quota(
        self, *, request_id: str, now_utc: datetime, local_usage_date: date,
        guild_id: int | None, user_id: int, reservation_ttl_seconds: float,
        user_limit: int, global_limit: int, operation_type: str,
    ) -> ReverseImageSearchQuotaDecision:
        await self.initialize()
        return await self._run(
            self._reserve_reverse_image_search_quota_sync,
            request_id, now_utc, local_usage_date, guild_id, user_id,
            reservation_ttl_seconds, user_limit, global_limit, operation_type,
        )

    async def clear_reverse_image_search_quota(
        self,
        *,
        local_usage_date: date,
        user_id: int,
        operation_type: str,
    ) -> int:
        """Delete one local administrator's provider-scoped daily quota state.

        This intentionally has no Discord command path.  It is exposed only
        for an explicit, local maintenance command that supplies a user ID and
        today's local usage date.
        """
        await self.initialize()
        return await self._run(
            self._clear_reverse_image_search_quota_sync,
            local_usage_date,
            user_id,
            operation_type,
        )

    async def commit_reverse_image_search_reservation(
        self, reservation: ReverseImageSearchReservation
    ) -> bool:
        await self.initialize()
        return await self._run(
            self._commit_reverse_image_search_reservation_sync, reservation
        )

    async def release_reverse_image_search_reservation(
        self, reservation: ReverseImageSearchReservation
    ) -> bool:
        await self.initialize()
        return await self._run(
            self._release_reverse_image_search_reservation_sync, reservation.request_id
        )

    async def get_search_events_for_day(
        self, local_usage_date: date, *, guild_id: int | None = None,
        user_id: int | None = None,
    ) -> tuple[SearchUsageEvent, ...]:
        await self.initialize()
        return await self._run(
            self._get_search_events_for_day_sync, local_usage_date, guild_id, user_id
        )

    async def get_image_research_events_for_day(
        self,
        local_usage_date: date,
        *,
        guild_id: int | None = None,
        user_id: int | None = None,
    ) -> tuple[ImageResearchUsageEvent, ...]:
        """Read schema-v3 image-research rows, including retired operations."""
        await self.initialize()
        return await self._run(
            self._get_image_research_events_for_day_sync,
            local_usage_date,
            guild_id,
            user_id,
        )

    async def reserve_image_quota(
        self,
        *,
        request_id: str,
        now_utc: datetime,
        local_usage_date: date,
        guild_id: int | None,
        user_id: int,
        image_count: int,
        reservation_ttl_seconds: float,
        user_limit: int,
        guild_limit: int,
    ) -> QuotaReservationDecision:
        """Atomically check successful-plus-reserved images and create a hold."""
        await self.initialize()
        return await self._run(
            self._reserve_image_quota_sync,
            request_id,
            now_utc,
            local_usage_date,
            guild_id,
            user_id,
            image_count,
            reservation_ttl_seconds,
            user_limit,
            guild_limit,
        )

    async def reserve_premium_gpt(
        self,
        *,
        request_id: str,
        now_utc: datetime,
        local_usage_date: date,
        guild_id: int | None,
        user_id: int,
        reservation_ttl_seconds: float,
        cooldown_hours: int,
        user_limit: int,
        guild_limit: int,
        bypass_user_cooldown: bool = False,
    ) -> PremiumReservationDecision:
        """Reserve one explicit GPT slot without exposing any conversation data."""
        await self.initialize()
        return await self._run(
            self._reserve_premium_gpt_sync,
            request_id, now_utc, local_usage_date, guild_id, user_id,
            reservation_ttl_seconds, cooldown_hours, user_limit, guild_limit,
            bypass_user_cooldown,
        )

    async def reserve_chat_usage(
        self,
        *,
        request_id: str,
        now_utc: datetime,
        local_usage_date: date,
        guild_id: int | None,
        user_id: int,
        provider_name: str,
        estimated_input_tokens: int,
        reserved_output_tokens: int,
        reservation_ttl_seconds: float,
        user_request_limit: int,
        user_input_token_limit: int,
        user_output_token_limit: int,
        global_chat_request_limit: int | None,
        global_deepseek_input_limit: int | None,
        global_deepseek_output_limit: int | None,
        global_qwen_request_limit: int | None,
        global_qwen_text_input_limit: int | None = None,
        global_qwen_text_output_limit: int | None = None,
        is_owner: bool,
        bypass_user_daily_limit: bool,
        bypass_user_token_limit: bool,
        bypass_reason: str | None,
    ) -> ChatUsageReservationDecision:
        """Reserve one chat's conservative tokens in the existing SQLite ledger."""
        await self.initialize()
        return await self._run(
            self._reserve_chat_usage_sync, request_id, now_utc, local_usage_date,
            guild_id, user_id, provider_name, estimated_input_tokens,
            reserved_output_tokens, reservation_ttl_seconds, user_request_limit,
            user_input_token_limit, user_output_token_limit,
            global_chat_request_limit, global_deepseek_input_limit,
            global_deepseek_output_limit, global_qwen_request_limit,
            global_qwen_text_input_limit, global_qwen_text_output_limit, is_owner,
            bypass_user_daily_limit, bypass_user_token_limit, bypass_reason,
        )

    async def reserve_chat_request_admission(
        self,
        *,
        request_id: str,
        now_utc: datetime,
        local_usage_date: date,
        guild_id: int | None,
        user_id: int,
        reservation_ttl_seconds: float,
        user_request_limit: int,
        global_chat_request_limit: int | None,
        is_owner: bool,
        bypass_user_daily_limit: bool,
        bypass_reason: str | None,
    ) -> ChatUsageReservationDecision:
        """Reserve only one chat request before a provider and token budget are known."""
        await self.initialize()
        return await self._run(
            self._reserve_chat_request_admission_sync,
            request_id,
            now_utc,
            local_usage_date,
            guild_id,
            user_id,
            reservation_ttl_seconds,
            user_request_limit,
            global_chat_request_limit,
            is_owner,
            bypass_user_daily_limit,
            bypass_reason,
        )

    async def upgrade_chat_usage_reservation(
        self,
        reservation: ChatUsageReservation,
        *,
        now_utc: datetime,
        provider_name: str,
        estimated_input_tokens: int,
        reserved_output_tokens: int,
        user_input_token_limit: int,
        user_output_token_limit: int,
        global_deepseek_input_limit: int | None,
        global_deepseek_output_limit: int | None,
        global_qwen_request_limit: int | None,
        global_qwen_text_input_limit: int | None = None,
        global_qwen_text_output_limit: int | None = None,
        bypass_user_token_limit: bool,
    ) -> ChatUsageUpgradeDecision:
        """Atomically attach the selected provider and token holds to one admission row."""
        await self.initialize()
        return await self._run(
            self._upgrade_chat_usage_reservation_sync,
            reservation,
            now_utc,
            provider_name,
            estimated_input_tokens,
            reserved_output_tokens,
            user_input_token_limit,
            user_output_token_limit,
            global_deepseek_input_limit,
            global_deepseek_output_limit,
            global_qwen_request_limit,
            global_qwen_text_input_limit,
            global_qwen_text_output_limit,
            bypass_user_token_limit,
        )

    async def commit_reservation(self, reservation: QuotaReservation, event: UsageEvent) -> bool:
        """Persist API usage and settle a hold in one short transaction."""
        await self.initialize()
        if reservation.request_id != event.request_id:
            raise ValueError("Reservation and event request IDs must match.")
        return await self._run(self._commit_reservation_sync, reservation, event)

    async def commit_chat_usage_reservation(
        self, reservation: ChatUsageReservation, event: UsageEvent
    ) -> bool:
        await self.initialize()
        if reservation.request_id != event.request_id:
            raise ValueError("Reservation and event request IDs must match.")
        return await self._run(self._commit_chat_usage_reservation_sync, reservation, event)

    async def commit_upgraded_chat_usage_reservation(
        self, reservation: ChatUsageReservation, event: UsageEvent
    ) -> ReservationSettlementDecision:
        """Atomically settle one upgraded chat hold and its successful usage event.

        This is intentionally separate from the legacy boolean method above so new
        callers can receive explicit rejection and idempotency reasons.
        """
        await self.initialize()
        return await self._run(
            self._commit_upgraded_chat_usage_reservation_sync, reservation, event
        )

    async def commit_chat_and_image_reservations(
        self,
        chat_reservation: ChatUsageReservation,
        image_reservation: QuotaReservation,
        event: UsageEvent,
    ) -> ReservationSettlementDecision:
        """Commit one chat and image hold with its ledger event in one transaction."""
        await self.initialize()
        return await self._run(
            self._commit_chat_and_feature_reservations_sync,
            chat_reservation,
            image_reservation,
            event,
            "image",
        )

    async def commit_chat_and_premium_reservations(
        self,
        chat_reservation: ChatUsageReservation,
        premium_reservation: PremiumReservation,
        event: UsageEvent,
    ) -> ReservationSettlementDecision:
        """Commit one chat and GPT Premium hold with its event in one transaction."""
        await self.initialize()
        return await self._run(
            self._commit_chat_and_feature_reservations_sync,
            chat_reservation,
            premium_reservation,
            event,
            "premium_gpt",
        )

    async def release_chat_usage_reservation(self, reservation: ChatUsageReservation) -> bool:
        await self.initialize()
        return await self._run(
            self._release_chat_usage_reservation_sync, reservation.request_id
        )

    async def release_reservation(self, reservation: QuotaReservation) -> bool:
        """Release a hold after an API failure without consuming daily quota."""
        await self.initialize()
        return await self._run(self._release_reservation_sync, reservation.request_id)

    async def commit_premium_reservation(
        self, reservation: PremiumReservation, event: UsageEvent
    ) -> bool:
        await self.initialize()
        if reservation.request_id != event.request_id:
            raise ValueError("Reservation and event request IDs must match.")
        return await self._run(self._commit_premium_reservation_sync, reservation, event)

    async def release_premium_reservation(self, reservation: PremiumReservation) -> bool:
        await self.initialize()
        return await self._run(self._release_reservation_sync, reservation.request_id)

    async def expire_reservations(self, now_utc: datetime) -> int:
        """Expire stale quota holds and return only their count for health metrics."""
        await self.initialize()
        return await self._run(self._expire_reservations_sync, now_utc)

    async def get_events_for_day(
        self,
        local_usage_date: date,
        *,
        guild_id: int | None = None,
        provider_name: str | None = None,
    ) -> tuple[UsageEvent, ...]:
        """Read day-scoped content-free events using indexed parameterized SQL."""
        await self.initialize()
        return await self._run(
            self._get_events_for_day_sync, local_usage_date, guild_id, provider_name
        )

    async def get_events_for_user(
        self, user_id: int, start_date: date, end_date: date
    ) -> tuple[UsageEvent, ...]:
        """Read a bounded user date range without creating any usage data."""
        await self.initialize()
        return await self._run(
            self._get_events_for_user_sync, user_id, start_date, end_date
        )

    async def cleanup_before(self, cutoff_date: date, *, protected_date: date) -> int:
        """Delete only expired ledger rows, never the supplied current local date."""
        await self.initialize()
        return await self._run(self._cleanup_before_sync, cutoff_date, protected_date)

    async def count_events_before(self, cutoff_date: date, *, protected_date: date) -> int:
        """Preview retention cleanup without deleting or exposing event contents."""
        await self.initialize()
        return await self._run(
            self._count_events_before_sync, cutoff_date, protected_date
        )

    async def schema_version(self) -> int:
        """Return the initialized schema version for diagnostics and tests."""
        await self.initialize()
        return await self._run(self._schema_version_sync)

    async def journal_mode(self) -> str:
        """Return SQLite journal mode for a non-sensitive health check."""
        await self.initialize()
        return await self._run(self._journal_mode_sync)

    async def _run(self, operation: object, *args: object) -> object:
        if self._closed:
            raise UsageRepositoryError("Usage repository has been closed.")
        try:
            return await asyncio.to_thread(operation, *args)  # type: ignore[arg-type]
        except (OSError, sqlite3.Error) as error:
            raise UsageRepositoryError("Usage database operation failed.") from error

    def _initialize_sync(self) -> None:
        if self._database_path.exists() and self._database_path.is_dir():
            raise UsageRepositoryError("Usage database path points to a directory.")
        self._database_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)"
                )
                row = connection.execute(
                    "SELECT version FROM schema_version LIMIT 1"
                ).fetchone()
                if row is None:
                    connection.execute(
                        "INSERT INTO schema_version(version) VALUES (?)", (SCHEMA_VERSION,)
                    )
                elif row["version"] > SCHEMA_VERSION:
                    raise UsageRepositoryError("Unsupported usage database schema version.")
                elif row["version"] < SCHEMA_VERSION:
                    self._migrate_schema(connection, int(row["version"]))
                    connection.execute(
                        "UPDATE schema_version SET version = ?", (SCHEMA_VERSION,)
                    )
                self._create_schema(connection)
                connection.commit()
            except Exception:
                connection.rollback()
                raise

    @staticmethod
    def _create_schema(connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS usage_events (
                request_id TEXT PRIMARY KEY,
                occurred_at_utc TEXT NOT NULL,
                local_usage_date TEXT NOT NULL,
                guild_id INTEGER NULL,
                channel_id INTEGER NULL,
                user_id INTEGER NOT NULL,
                provider_name TEXT NOT NULL,
                model_name TEXT NOT NULL,
                modality TEXT NOT NULL,
                image_count INTEGER NOT NULL,
                input_tokens INTEGER NULL,
                output_tokens INTEGER NULL,
                total_tokens INTEGER NULL,
                cached_input_tokens INTEGER NULL,
                estimated_cost TEXT NULL,
                currency TEXT NOT NULL,
                outcome TEXT NOT NULL,
                error_category TEXT NULL,
                duration_ms INTEGER NULL,
                usage_is_estimated INTEGER NOT NULL DEFAULT 0,
                is_owner INTEGER NOT NULL DEFAULT 0,
                limit_bypassed INTEGER NOT NULL DEFAULT 0,
                bypass_reason TEXT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS search_usage_events (
                event_id TEXT PRIMARY KEY,
                parent_request_id TEXT NOT NULL,
                occurred_at_utc TEXT NOT NULL,
                local_usage_date TEXT NOT NULL,
                guild_id INTEGER NULL,
                user_id INTEGER NOT NULL,
                provider_name TEXT NOT NULL,
                operation_type TEXT NOT NULL,
                query_index INTEGER NOT NULL,
                freshness TEXT NULL,
                result_count INTEGER NOT NULL,
                usable_result_count INTEGER NOT NULL,
                outcome TEXT NOT NULL,
                duration_ms INTEGER NULL,
                estimated_cost TEXT NULL,
                currency TEXT NOT NULL,
                error_category TEXT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_usage_reservations (
                reservation_id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL UNIQUE,
                created_at_utc TEXT NOT NULL,
                expires_at_utc TEXT NOT NULL,
                local_usage_date TEXT NOT NULL,
                guild_id INTEGER NULL,
                user_id INTEGER NOT NULL,
                provider_name TEXT NOT NULL,
                estimated_input_tokens INTEGER NOT NULL,
                reserved_output_tokens INTEGER NOT NULL,
                is_owner INTEGER NOT NULL DEFAULT 0,
                limit_bypassed INTEGER NOT NULL DEFAULT 0,
                bypass_reason TEXT NULL,
                state TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS search_quota_reservations (
                reservation_id TEXT PRIMARY KEY,
                parent_request_id TEXT NOT NULL UNIQUE,
                created_at_utc TEXT NOT NULL,
                expires_at_utc TEXT NOT NULL,
                local_usage_date TEXT NOT NULL,
                guild_id INTEGER NULL,
                user_id INTEGER NOT NULL,
                state TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS reverse_image_search_reservations (
                reservation_id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL UNIQUE,
                created_at_utc TEXT NOT NULL,
                expires_at_utc TEXT NOT NULL,
                local_usage_date TEXT NOT NULL,
                guild_id INTEGER NULL,
                user_id INTEGER NOT NULL,
                operation_type TEXT NOT NULL,
                state TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS image_research_usage_events (
                event_id TEXT PRIMARY KEY,
                parent_request_id TEXT NOT NULL,
                occurred_at_utc TEXT NOT NULL,
                local_usage_date TEXT NOT NULL,
                guild_id INTEGER NULL,
                channel_id INTEGER NULL,
                user_id INTEGER NOT NULL,
                provider_name TEXT NOT NULL,
                operation_type TEXT NOT NULL,
                image_count INTEGER NOT NULL,
                visible_text_count INTEGER NOT NULL,
                candidate_count INTEGER NOT NULL,
                query_count INTEGER NOT NULL,
                source_count INTEGER NOT NULL,
                resolution_status TEXT NULL,
                consistency_level TEXT NULL,
                evidence_status TEXT NULL,
                input_tokens INTEGER NULL,
                output_tokens INTEGER NULL,
                cached_input_tokens INTEGER NULL,
                estimated_cost TEXT NULL,
                currency TEXT NOT NULL,
                outcome TEXT NOT NULL,
                error_category TEXT NULL,
                duration_ms INTEGER NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS summary_usage_reservations (
                reservation_id TEXT PRIMARY KEY,
                operation_id TEXT NOT NULL UNIQUE,
                parent_request_id TEXT NOT NULL,
                operation_index INTEGER NOT NULL,
                created_at_utc TEXT NOT NULL,
                expires_at_utc TEXT NOT NULL,
                local_usage_date TEXT NOT NULL,
                guild_id INTEGER NULL,
                channel_id INTEGER NULL,
                user_id INTEGER NOT NULL,
                provider_name TEXT NOT NULL,
                estimated_input_tokens INTEGER NOT NULL,
                reserved_output_tokens INTEGER NOT NULL,
                is_owner INTEGER NOT NULL DEFAULT 0,
                limit_bypassed INTEGER NOT NULL DEFAULT 0,
                bypass_reason TEXT NULL,
                state TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS summary_usage_events (
                event_id TEXT PRIMARY KEY,
                parent_request_id TEXT NOT NULL,
                operation_index INTEGER NOT NULL,
                occurred_at_utc TEXT NOT NULL,
                local_usage_date TEXT NOT NULL,
                guild_id INTEGER NULL,
                channel_id INTEGER NULL,
                user_id INTEGER NOT NULL,
                provider_name TEXT NOT NULL,
                model_name TEXT NOT NULL,
                operation_type TEXT NOT NULL,
                summarized_message_count INTEGER NOT NULL,
                input_tokens INTEGER NULL,
                output_tokens INTEGER NULL,
                total_tokens INTEGER NULL,
                cached_input_tokens INTEGER NULL,
                estimated_cost TEXT NULL,
                currency TEXT NOT NULL,
                outcome TEXT NOT NULL,
                error_category TEXT NULL,
                duration_ms INTEGER NULL,
                usage_is_estimated INTEGER NOT NULL DEFAULT 0,
                is_owner INTEGER NOT NULL DEFAULT 0,
                limit_bypassed INTEGER NOT NULL DEFAULT 0,
                bypass_reason TEXT NULL,
                UNIQUE(parent_request_id, operation_index)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS safety_classifier_usage_events (
                event_id TEXT PRIMARY KEY,
                parent_request_id TEXT NOT NULL,
                operation_index INTEGER NOT NULL,
                occurred_at_utc TEXT NOT NULL,
                local_usage_date TEXT NOT NULL,
                guild_id INTEGER NULL,
                channel_id INTEGER NULL,
                user_id INTEGER NOT NULL,
                provider_name TEXT NOT NULL,
                model_name TEXT NOT NULL,
                operation TEXT NOT NULL,
                prompt_version TEXT NOT NULL,
                provider_call_attempted INTEGER NOT NULL,
                outcome TEXT NOT NULL,
                error_category TEXT NULL,
                action TEXT NULL,
                reason TEXT NULL,
                input_tokens INTEGER NULL,
                output_tokens INTEGER NULL,
                total_tokens INTEGER NULL,
                cached_input_tokens INTEGER NULL,
                estimated_cost TEXT NULL,
                currency TEXT NOT NULL,
                duration_ms INTEGER NOT NULL,
                UNIQUE(parent_request_id, operation_index)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS usage_reservations (
                reservation_id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL UNIQUE,
                created_at_utc TEXT NOT NULL,
                expires_at_utc TEXT NOT NULL,
                local_usage_date TEXT NOT NULL,
                guild_id INTEGER NULL,
                user_id INTEGER NOT NULL,
                modality TEXT NOT NULL,
                image_count INTEGER NOT NULL,
                state TEXT NOT NULL
            )
            """
        )
        for statement in (
            "CREATE INDEX IF NOT EXISTS idx_usage_events_local_date "
            "ON usage_events(local_usage_date)",
            "CREATE INDEX IF NOT EXISTS idx_usage_events_user_date "
            "ON usage_events(user_id, local_usage_date)",
            "CREATE INDEX IF NOT EXISTS idx_usage_events_guild_date "
            "ON usage_events(guild_id, local_usage_date)",
            "CREATE INDEX IF NOT EXISTS idx_usage_events_provider_date "
            "ON usage_events(provider_name, local_usage_date)",
            "CREATE INDEX IF NOT EXISTS idx_usage_events_outcome_date "
            "ON usage_events(outcome, local_usage_date)",
            "CREATE INDEX IF NOT EXISTS idx_usage_reservations_date_state "
            "ON usage_reservations(local_usage_date, state)",
            "CREATE INDEX IF NOT EXISTS idx_chat_usage_reservations_date_state "
            "ON chat_usage_reservations(local_usage_date, state)",
            "CREATE INDEX IF NOT EXISTS idx_chat_usage_reservations_provider_date_state "
            "ON chat_usage_reservations(provider_name, local_usage_date, state)",
            "CREATE INDEX IF NOT EXISTS idx_search_usage_events_day "
            "ON search_usage_events(local_usage_date, guild_id)",
            "CREATE INDEX IF NOT EXISTS idx_image_research_usage_events_day "
            "ON image_research_usage_events(local_usage_date, guild_id)",
            "CREATE INDEX IF NOT EXISTS idx_summary_reservations_parent "
            "ON summary_usage_reservations(parent_request_id)",
            "CREATE INDEX IF NOT EXISTS idx_summary_reservations_user_date_state "
            "ON summary_usage_reservations(user_id, local_usage_date, state)",
            "CREATE INDEX IF NOT EXISTS idx_summary_reservations_provider_date_state "
            "ON summary_usage_reservations(provider_name, local_usage_date, state)",
            "CREATE INDEX IF NOT EXISTS idx_summary_events_local_date "
            "ON summary_usage_events(local_usage_date)",
            "CREATE INDEX IF NOT EXISTS idx_summary_events_user_date "
            "ON summary_usage_events(user_id, local_usage_date)",
            "CREATE INDEX IF NOT EXISTS idx_summary_events_parent "
            "ON summary_usage_events(parent_request_id)",
            "CREATE INDEX IF NOT EXISTS idx_summary_events_provider_date "
            "ON summary_usage_events(provider_name, local_usage_date)",
            "CREATE INDEX IF NOT EXISTS idx_safety_classifier_events_local_date "
            "ON safety_classifier_usage_events(local_usage_date)",
            "CREATE INDEX IF NOT EXISTS idx_safety_classifier_events_user_date "
            "ON safety_classifier_usage_events(user_id, local_usage_date)",
            "CREATE INDEX IF NOT EXISTS idx_safety_classifier_events_parent "
            "ON safety_classifier_usage_events(parent_request_id)",
            "CREATE INDEX IF NOT EXISTS idx_search_quota_reservations_day_state "
            "ON search_quota_reservations(local_usage_date, state)",
            "CREATE INDEX IF NOT EXISTS idx_reverse_image_search_reservations_day_state "
            "ON reverse_image_search_reservations(local_usage_date, state)",
            "CREATE INDEX IF NOT EXISTS idx_reverse_image_search_reservations_operation_day_state "
            "ON reverse_image_search_reservations(operation_type, local_usage_date, state)",
        ):
            connection.execute(statement)

    @staticmethod
    def _migrate_schema(connection: sqlite3.Connection, from_version: int) -> None:
        """Apply small forward-only SQLite migrations inside the init transaction."""
        if from_version not in {1, 2, 3, 4}:
            raise UsageRepositoryError("Unsupported usage database schema version.")
        if from_version == 1:
            columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(reverse_image_search_reservations)"
            ).fetchall()
        }
            if "operation_type" not in columns:
                connection.execute(
                    "ALTER TABLE reverse_image_search_reservations "
                    "ADD COLUMN operation_type TEXT NOT NULL "
                    "DEFAULT 'google_cloud_vision_web_detection'"
                )
        event_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(usage_events)").fetchall()
        }
        if event_columns:
            for name, definition in (
                ("usage_is_estimated", "INTEGER NOT NULL DEFAULT 0"),
                ("is_owner", "INTEGER NOT NULL DEFAULT 0"),
                ("limit_bypassed", "INTEGER NOT NULL DEFAULT 0"),
                ("bypass_reason", "TEXT NULL"),
            ):
                if name not in event_columns:
                    connection.execute(f"ALTER TABLE usage_events ADD COLUMN {name} {definition}")

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self._database_path,
            timeout=self._busy_timeout_ms / 1000,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(f"PRAGMA busy_timeout={self._busy_timeout_ms}")
        return connection

    def _insert_event_sync(self, event: UsageEvent) -> bool:
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO usage_events (
                    request_id, occurred_at_utc, local_usage_date, guild_id, channel_id,
                    user_id, provider_name, model_name, modality, image_count,
                    input_tokens, output_tokens, total_tokens, cached_input_tokens,
                    estimated_cost, currency, outcome, error_category, duration_ms,
                    usage_is_estimated, is_owner, limit_bypassed, bypass_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._event_parameters(event),
            )
            return cursor.rowcount == 1

    def _insert_search_event_sync(self, event: SearchUsageEvent) -> bool:
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                """INSERT OR IGNORE INTO search_usage_events (
                    event_id, parent_request_id, occurred_at_utc, local_usage_date,
                    guild_id, user_id, provider_name, operation_type, query_index,
                    freshness, result_count, usable_result_count, outcome, duration_ms,
                    estimated_cost, currency, error_category
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    event.event_id, event.parent_request_id,
                    self._datetime_text(event.occurred_at_utc), event.local_usage_date.isoformat(),
                    event.guild_id, event.user_id, event.provider_name, event.operation_type,
                    event.query_index, event.freshness, event.result_count,
                    event.usable_result_count, event.outcome, event.duration_ms,
                    str(event.estimated_cost) if event.estimated_cost is not None else None,
                    event.currency, event.error_category,
                ),
            )
            if cursor.rowcount == 1:
                return True
            row = connection.execute(
                "SELECT * FROM search_usage_events WHERE event_id = ?", (event.event_id,)
            ).fetchone()
            if row is None:
                raise UsageRepositoryError("Search usage event could not be persisted.")
            if self._search_event_from_row(row) != event:
                raise UsageRepositoryError("Search usage event identity mismatch.")
            return False

    def _insert_image_research_event_sync(self, event: ImageResearchUsageEvent) -> bool:
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                """INSERT OR IGNORE INTO image_research_usage_events (
                    event_id, parent_request_id, occurred_at_utc, local_usage_date,
                    guild_id, channel_id, user_id, provider_name, operation_type,
                    image_count, visible_text_count, candidate_count, query_count,
                    source_count, resolution_status, consistency_level, evidence_status,
                    input_tokens, output_tokens, cached_input_tokens, estimated_cost,
                    currency, outcome, error_category, duration_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    event.event_id, event.parent_request_id,
                    self._datetime_text(event.occurred_at_utc), event.local_usage_date.isoformat(),
                    event.guild_id, event.channel_id, event.user_id, event.provider_name,
                    event.operation_type, event.image_count, event.visible_text_count,
                    event.candidate_count, event.query_count, event.source_count,
                    event.resolution_status, event.consistency_level, event.evidence_status,
                    event.input_tokens, event.output_tokens, event.cached_input_tokens,
                    str(event.estimated_cost) if event.estimated_cost is not None else None,
                    event.currency, event.outcome, event.error_category, event.duration_ms,
                ),
            )
            if cursor.rowcount == 1:
                return True
            row = connection.execute(
                "SELECT * FROM image_research_usage_events WHERE event_id = ?",
                (event.event_id,),
            ).fetchone()
            if row is None:
                raise UsageRepositoryError("Image research usage event could not be persisted.")
            if self._image_research_event_from_row(row) != event:
                raise UsageRepositoryError("Image research usage event identity mismatch.")
            return False

    def _insert_safety_classifier_event_sync(self, event: SafetyClassifierUsageEvent) -> bool:
        if not isinstance(event, SafetyClassifierUsageEvent):
            raise TypeError("event must be a SafetyClassifierUsageEvent.")
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                """INSERT OR IGNORE INTO safety_classifier_usage_events (
                    event_id, parent_request_id, operation_index, occurred_at_utc,
                    local_usage_date, guild_id, channel_id, user_id, provider_name,
                    model_name, operation, prompt_version, provider_call_attempted,
                    outcome, error_category, action, reason, input_tokens, output_tokens,
                    total_tokens, cached_input_tokens, estimated_cost, currency, duration_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                self._safety_classifier_event_parameters(event),
            )
            if cursor.rowcount == 1:
                return True
            row = connection.execute(
                "SELECT * FROM safety_classifier_usage_events WHERE event_id = ?",
                (event.event_id,),
            ).fetchone()
            if row is None:
                raise UsageRepositoryError("Safety classifier event could not be persisted.")
            if not self._safety_classifier_event_matches_existing_row(row, event):
                raise UsageRepositoryError("Safety classifier event identity mismatch.")
            return False

    def _reserve_summary_usage_sync(
        self,
        parent_request_id: str,
        operation_index: int,
        operation_type: str,
        now_utc: datetime,
        local_usage_date: date,
        guild_id: int | None,
        channel_id: int | None,
        user_id: int,
        estimated_input_tokens: int,
        reserved_output_tokens: int,
        reservation_ttl_seconds: float,
        user_input_token_limit: int,
        user_output_token_limit: int,
        global_deepseek_input_limit: int | None,
        global_deepseek_output_limit: int | None,
        is_owner: bool,
        bypass_user_token_limit: bool,
        bypass_user_cost_limit: bool,
        bypass_reason: str | None,
        cost_limits_enabled: bool,
        user_daily_cost_limit: Decimal | None,
        guild_daily_cost_limit: Decimal | None,
        global_daily_cost_limit: Decimal | None,
        deepseek_pricing: ProviderPricing,
    ) -> SummaryReservationDecision:
        if not isinstance(parent_request_id, str) or not parent_request_id.strip():
            raise ValueError("parent_request_id must be non-blank.")
        if (
            not isinstance(now_utc, datetime)
            or now_utc.tzinfo is None
            or now_utc.utcoffset() is None
        ):
            raise ValueError("now_utc must be timezone-aware.")
        now_utc = now_utc.astimezone(timezone.utc)
        if type(operation_index) is not int or operation_index < 1:
            raise ValueError("operation_index must be positive.")
        if type(user_id) is not int or user_id <= 0:
            raise ValueError("user_id must be positive.")
        if any(
            type(value) is not int or value < 0
            for value in (estimated_input_tokens, reserved_output_tokens)
        ):
            raise ValueError("Summary token holds must be non-negative integers.")
        if any(
            type(value) is not int or value <= 0
            for value in (user_input_token_limit, user_output_token_limit)
        ):
            raise ValueError("Summary user token limits must be positive integers.")
        if reservation_ttl_seconds <= 0:
            raise ValueError("reservation_ttl_seconds must be positive.")
        if (
            type(is_owner) is not bool
            or type(bypass_user_token_limit) is not bool
            or type(bypass_user_cost_limit) is not bool
            or type(cost_limits_enabled) is not bool
        ):
            raise TypeError("Summary owner policy flags must be booleans.")
        if (bypass_user_token_limit or bypass_user_cost_limit) and not is_owner:
            raise ValueError("Only an owner can bypass user summary limits.")
        if not isinstance(deepseek_pricing, ProviderPricing):
            raise TypeError("deepseek_pricing must be a ProviderPricing.")
        self._validate_optional_limit(
            global_deepseek_input_limit, "global_deepseek_input_limit"
        )
        self._validate_optional_limit(
            global_deepseek_output_limit, "global_deepseek_output_limit"
        )
        operation_id = summary_operation_id(
            parent_request_id, operation_index, operation_type
        )
        expires_at_utc = datetime.fromtimestamp(
            now_utc.timestamp() + reservation_ttl_seconds, tz=timezone.utc
        )
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._expire_reservations(connection, now_utc)
                existing = connection.execute(
                    "SELECT * FROM summary_usage_reservations WHERE operation_id = ?",
                    (operation_id,),
                ).fetchone()
                if existing is not None:
                    stored = self._summary_reservation_from_row(existing)
                    if (
                        stored.parent_request_id != parent_request_id
                        or stored.operation_index != operation_index
                        or stored.guild_id != guild_id
                        or stored.channel_id != channel_id
                        or stored.user_id != user_id
                        or stored.estimated_input_tokens != estimated_input_tokens
                        or stored.reserved_output_tokens != reserved_output_tokens
                        or stored.is_owner != is_owner
                        or stored.limit_bypassed
                        != (bypass_user_token_limit or bypass_user_cost_limit)
                        or stored.bypass_reason
                        != (
                            bypass_reason
                            if bypass_user_token_limit or bypass_user_cost_limit
                            else None
                        )
                    ):
                        connection.commit()
                        return SummaryReservationDecision(
                            False, "reservation_identity_mismatch", None
                        )
                    if stored.state in {"reserved", "committed"}:
                        connection.commit()
                        return SummaryReservationDecision(
                            True, "already_reserved", stored, idempotent=True
                        )
                    connection.commit()
                    return SummaryReservationDecision(
                        False, "reservation_not_reserved", None
                    )

                user_totals = self._chat_usage_totals(
                    connection,
                    local_usage_date,
                    user_id=user_id,
                    provider_name=None,
                )
                if not bypass_user_token_limit:
                    if (
                        user_totals["input_tokens"] + estimated_input_tokens
                        > user_input_token_limit
                    ):
                        connection.commit()
                        return SummaryReservationDecision(
                            False, "user_daily_input_token_quota", None
                        )
                    if (
                        user_totals["output_tokens"] + reserved_output_tokens
                        > user_output_token_limit
                    ):
                        connection.commit()
                        return SummaryReservationDecision(
                            False, "user_daily_output_token_quota", None
                        )

                global_totals = self._chat_usage_totals(
                    connection,
                    local_usage_date,
                    user_id=None,
                    provider_name="deepseek",
                )
                if (
                    global_deepseek_input_limit is not None
                    and global_totals["input_tokens"] + estimated_input_tokens
                    > global_deepseek_input_limit
                ):
                    connection.commit()
                    return SummaryReservationDecision(
                        False, "global_daily_deepseek_input_tokens", None
                    )
                if (
                    global_deepseek_output_limit is not None
                    and global_totals["output_tokens"] + reserved_output_tokens
                    > global_deepseek_output_limit
                ):
                    connection.commit()
                    return SummaryReservationDecision(
                        False, "global_daily_deepseek_output_tokens", None
                    )

                cost_reason = self._summary_cost_admission_rejection_reason(
                    connection,
                    local_usage_date=local_usage_date,
                    user_id=user_id,
                    guild_id=guild_id,
                    proposed_input_tokens=estimated_input_tokens,
                    proposed_output_tokens=reserved_output_tokens,
                    cost_limits_enabled=cost_limits_enabled,
                    user_daily_cost_limit=user_daily_cost_limit,
                    guild_daily_cost_limit=guild_daily_cost_limit,
                    global_daily_cost_limit=global_daily_cost_limit,
                    deepseek_pricing=deepseek_pricing,
                    bypass_user_cost_limit=bypass_user_cost_limit,
                )
                if cost_reason is not None:
                    connection.commit()
                    return SummaryReservationDecision(False, cost_reason, None)

                reservation = SummaryUsageReservation(
                    reservation_id=f"summary-reservation:{operation_id}",
                    operation_id=operation_id,
                    parent_request_id=parent_request_id,
                    operation_index=operation_index,
                    created_at_utc=now_utc,
                    expires_at_utc=expires_at_utc,
                    local_usage_date=local_usage_date,
                    guild_id=guild_id,
                    channel_id=channel_id,
                    user_id=user_id,
                    provider_name="deepseek",
                    estimated_input_tokens=estimated_input_tokens,
                    reserved_output_tokens=reserved_output_tokens,
                    is_owner=is_owner,
                    limit_bypassed=(
                        bypass_user_token_limit or bypass_user_cost_limit
                    ),
                    bypass_reason=(
                        bypass_reason
                        if bypass_user_token_limit or bypass_user_cost_limit
                        else None
                    ),
                )
                self._insert_summary_reservation(connection, reservation)
                connection.commit()
                return SummaryReservationDecision(True, None, reservation)
            except Exception:
                connection.rollback()
                raise

    def _commit_summary_usage_reservation_sync(
        self, reservation: SummaryUsageReservation, event: SummaryUsageEvent
    ) -> SummarySettlementDecision:
        return self._settle_summary_usage_sync(
            reservation, event, expected_outcomes=frozenset({"success"}), final_state="committed"
        )

    def _record_summary_failure_and_release_sync(
        self, reservation: SummaryUsageReservation, event: SummaryUsageEvent
    ) -> SummarySettlementDecision:
        return self._settle_summary_usage_sync(
            reservation,
            event,
            expected_outcomes=frozenset({"provider_error", "timeout"}),
            final_state="released",
        )

    def _settle_summary_usage_sync(
        self,
        reservation: SummaryUsageReservation,
        event: SummaryUsageEvent,
        *,
        expected_outcomes: frozenset[str],
        final_state: str,
    ) -> SummarySettlementDecision:
        if not isinstance(reservation, SummaryUsageReservation):
            raise TypeError("reservation must be a SummaryUsageReservation.")
        if not isinstance(event, SummaryUsageEvent):
            raise TypeError("event must be a SummaryUsageEvent.")
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    "SELECT * FROM summary_usage_reservations WHERE reservation_id = ?",
                    (reservation.reservation_id,),
                ).fetchone()
                if row is None:
                    connection.commit()
                    return SummarySettlementDecision(False, "reservation_not_found")
                stored = self._summary_reservation_from_row(row)
                if not self._same_summary_reservation_identity(stored, reservation):
                    connection.commit()
                    return SummarySettlementDecision(
                        False, "reservation_identity_mismatch"
                    )
                existing = connection.execute(
                    "SELECT * FROM summary_usage_events WHERE event_id = ?",
                    (event.event_id,),
                ).fetchone()
                if existing is not None:
                    if not self._summary_event_matches_existing_row(existing, event):
                        connection.commit()
                        return SummarySettlementDecision(
                            False, "event_identity_mismatch"
                        )
                    reason = self._summary_settlement_rejection_reason(
                        stored, event, expected_outcomes
                    )
                    if reason is not None:
                        connection.commit()
                        return SummarySettlementDecision(False, reason)
                    if stored.state == final_state:
                        connection.commit()
                        return SummarySettlementDecision(
                            True, "already_committed", idempotent=True
                        )
                    connection.commit()
                    return SummarySettlementDecision(
                        False, "event_reservation_mismatch"
                    )
                reason = self._summary_settlement_rejection_reason(
                    stored, event, expected_outcomes
                )
                if reason is not None:
                    connection.commit()
                    return SummarySettlementDecision(False, reason)
                if stored.state != "reserved":
                    connection.commit()
                    return SummarySettlementDecision(False, "reservation_not_reserved")
                connection.execute(
                    """INSERT INTO summary_usage_events (
                        event_id, parent_request_id, operation_index, occurred_at_utc,
                        local_usage_date, guild_id, channel_id, user_id, provider_name,
                        model_name, operation_type, summarized_message_count,
                        input_tokens, output_tokens, total_tokens, cached_input_tokens,
                        estimated_cost, currency, outcome, error_category, duration_ms,
                        usage_is_estimated, is_owner, limit_bypassed, bypass_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    self._summary_event_parameters(event),
                )
                update = connection.execute(
                    """UPDATE summary_usage_reservations SET state = ?
                    WHERE reservation_id = ? AND operation_id = ? AND state = 'reserved'""",
                    (final_state, stored.reservation_id, stored.operation_id),
                )
                if update.rowcount != 1:
                    raise UsageRepositoryError("Summary reservation settlement lost its reserved row.")
                connection.commit()
                return SummarySettlementDecision(True, None)
            except Exception:
                connection.rollback()
                raise

    def _release_summary_usage_reservation_sync(
        self, reservation: SummaryUsageReservation
    ) -> SummarySettlementDecision:
        if not isinstance(reservation, SummaryUsageReservation):
            raise TypeError("reservation must be a SummaryUsageReservation.")
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    "SELECT * FROM summary_usage_reservations WHERE reservation_id = ?",
                    (reservation.reservation_id,),
                ).fetchone()
                if row is None:
                    connection.commit()
                    return SummarySettlementDecision(False, "reservation_not_found")
                stored = self._summary_reservation_from_row(row)
                if not self._same_summary_reservation_identity(stored, reservation):
                    connection.commit()
                    return SummarySettlementDecision(
                        False, "reservation_identity_mismatch"
                    )
                if stored.state == "released":
                    connection.commit()
                    return SummarySettlementDecision(
                        True, "already_released", idempotent=True
                    )
                if stored.state != "reserved":
                    connection.commit()
                    return SummarySettlementDecision(False, "reservation_not_reserved")
                update = connection.execute(
                    "UPDATE summary_usage_reservations SET state = 'released' "
                    "WHERE reservation_id = ? AND state = 'reserved'",
                    (stored.reservation_id,),
                )
                if update.rowcount != 1:
                    raise UsageRepositoryError(
                        "Summary reservation release lost its reserved row."
                    )
                connection.commit()
                return SummarySettlementDecision(True, "released")
            except Exception:
                connection.rollback()
                raise

    def _get_summary_operation_state_sync(
        self, operation_id: str
    ) -> SummaryUsageReservation | None:
        if not isinstance(operation_id, str) or not operation_id.strip():
            raise ValueError("operation_id must be non-blank.")
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM summary_usage_reservations WHERE operation_id = ?",
                (operation_id,),
            ).fetchone()
        return self._summary_reservation_from_row(row) if row is not None else None

    def _reconcile_summary_settlement_sync(
        self,
        reservation: SummaryUsageReservation,
        event: SummaryUsageEvent,
        expected_outcomes: frozenset[str],
        final_state: str,
    ) -> SummarySettlementDecision:
        """Read a prior transaction outcome; never synthesize a new settlement."""
        if not isinstance(reservation, SummaryUsageReservation):
            raise TypeError("reservation must be a SummaryUsageReservation.")
        if not isinstance(event, SummaryUsageEvent):
            raise TypeError("event must be a SummaryUsageEvent.")
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    "SELECT * FROM summary_usage_reservations WHERE reservation_id = ?",
                    (reservation.reservation_id,),
                ).fetchone()
                if row is None:
                    connection.commit()
                    return SummarySettlementDecision(False, "reservation_not_found")
                stored = self._summary_reservation_from_row(row)
                if not self._same_summary_reservation_identity(stored, reservation):
                    connection.commit()
                    return SummarySettlementDecision(
                        False, "reservation_identity_mismatch"
                    )
                reason = self._summary_settlement_rejection_reason(
                    stored, event, expected_outcomes
                )
                if reason is not None:
                    connection.commit()
                    return SummarySettlementDecision(False, reason)
                existing = connection.execute(
                    "SELECT * FROM summary_usage_events WHERE event_id = ?",
                    (event.event_id,),
                ).fetchone()
                if existing is None:
                    connection.commit()
                    return SummarySettlementDecision(False, "settlement_not_found")
                if not self._summary_event_matches_existing_row(existing, event):
                    connection.commit()
                    return SummarySettlementDecision(False, "event_identity_mismatch")
                if stored.state == final_state:
                    connection.commit()
                    return SummarySettlementDecision(
                        True, "already_committed", idempotent=True
                    )
                connection.commit()
                return SummarySettlementDecision(False, "event_reservation_mismatch")
            except Exception:
                connection.rollback()
                raise

    def _reserve_search_quota_sync(
        self, parent_request_id: str, now_utc: datetime, local_usage_date: date,
        guild_id: int | None, user_id: int, reservation_ttl_seconds: float,
        user_limit: int, guild_limit: int,
    ) -> SearchQuotaReservationDecision:
        if not parent_request_id or type(user_id) is not int or user_id <= 0:
            raise ValueError("A valid search request and user ID are required.")
        if reservation_ttl_seconds <= 0 or user_limit <= 0 or guild_limit <= 0:
            raise ValueError("Search quota limits must be positive.")
        expires = datetime.fromtimestamp(now_utc.timestamp() + reservation_ttl_seconds, tz=timezone.utc)
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute(
                    "UPDATE search_quota_reservations SET state = 'expired' "
                    "WHERE state = 'reserved' AND expires_at_utc <= ?",
                    (self._datetime_text(now_utc),),
                )
                duplicate = connection.execute(
                    "SELECT 1 FROM search_quota_reservations WHERE parent_request_id = ?",
                    (parent_request_id,),
                ).fetchone()
                if duplicate is not None:
                    connection.commit()
                    return SearchQuotaReservationDecision(False, "duplicate_request", None)
                user_count = self._search_quota_count(connection, local_usage_date, user_id=user_id, guild_id=None)
                if user_count >= user_limit:
                    connection.commit()
                    return SearchQuotaReservationDecision(False, "user_daily_search_quota", None)
                if guild_id is not None and self._search_quota_count(connection, local_usage_date, user_id=None, guild_id=guild_id) >= guild_limit:
                    connection.commit()
                    return SearchQuotaReservationDecision(False, "guild_daily_search_quota", None)
                reservation = SearchQuotaReservation(
                    reservation_id=str(uuid4()), parent_request_id=parent_request_id,
                    created_at_utc=now_utc, expires_at_utc=expires,
                    local_usage_date=local_usage_date, guild_id=guild_id, user_id=user_id,
                )
                connection.execute(
                    """INSERT INTO search_quota_reservations (
                        reservation_id, parent_request_id, created_at_utc, expires_at_utc,
                        local_usage_date, guild_id, user_id, state
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'reserved')""",
                    (reservation.reservation_id, reservation.parent_request_id,
                     self._datetime_text(reservation.created_at_utc),
                     self._datetime_text(reservation.expires_at_utc),
                     reservation.local_usage_date.isoformat(), reservation.guild_id,
                     reservation.user_id),
                )
                connection.commit()
                return SearchQuotaReservationDecision(True, None, reservation)
            except Exception:
                connection.rollback()
                raise

    @staticmethod
    def _search_quota_count(
        connection: sqlite3.Connection, local_usage_date: date, *, user_id: int | None,
        guild_id: int | None,
    ) -> int:
        if user_id is not None:
            row = connection.execute(
                "SELECT COUNT(*) AS count FROM search_quota_reservations "
                "WHERE local_usage_date = ? AND user_id = ? AND state IN ('reserved', 'committed')",
                (local_usage_date.isoformat(), user_id),
            ).fetchone()
        else:
            row = connection.execute(
                "SELECT COUNT(*) AS count FROM search_quota_reservations "
                "WHERE local_usage_date = ? AND guild_id = ? AND state IN ('reserved', 'committed')",
                (local_usage_date.isoformat(), guild_id),
            ).fetchone()
        return int(row["count"])

    def _reserve_reverse_image_search_quota_sync(
        self, request_id: str, now_utc: datetime, local_usage_date: date,
        guild_id: int | None, user_id: int, reservation_ttl_seconds: float,
        user_limit: int, global_limit: int, operation_type: str,
    ) -> ReverseImageSearchQuotaDecision:
        if not request_id or type(user_id) is not int or user_id <= 0:
            raise ValueError("A valid reverse image search request and user ID are required.")
        if reservation_ttl_seconds <= 0 or user_limit <= 0 or global_limit <= 0:
            raise ValueError("Reverse image search quota limits must be positive.")
        if operation_type not in {
            "google_cloud_vision_web_detection",
            "serpapi_lens_search",
            "serpapi_google_text_search",
        }:
            raise ValueError("Reverse image search operation type is invalid.")
        expires = datetime.fromtimestamp(
            now_utc.timestamp() + reservation_ttl_seconds, tz=timezone.utc
        )
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._expire_reservations(connection, now_utc)
                duplicate = connection.execute(
                    "SELECT 1 FROM reverse_image_search_reservations WHERE request_id = ?",
                    (request_id,),
                ).fetchone()
                if duplicate is not None:
                    connection.commit()
                    return ReverseImageSearchQuotaDecision(False, "duplicate_request", None)
                user_count = self._reverse_image_search_quota_count(
                    connection, local_usage_date, user_id=user_id,
                    operation_type=operation_type,
                )
                if user_count >= user_limit:
                    connection.commit()
                    return ReverseImageSearchQuotaDecision(
                        False, "user_daily_limit_exceeded", None
                    )
                global_count = self._reverse_image_search_quota_count(
                    connection, local_usage_date, user_id=None,
                    operation_type=operation_type,
                )
                if global_count >= global_limit:
                    connection.commit()
                    return ReverseImageSearchQuotaDecision(
                        False, "global_daily_limit_exceeded", None
                    )
                reservation = ReverseImageSearchReservation(
                    reservation_id=str(uuid4()), request_id=request_id,
                    created_at_utc=now_utc, expires_at_utc=expires,
                    local_usage_date=local_usage_date, guild_id=guild_id, user_id=user_id,
                    operation_type=operation_type,
                )
                connection.execute(
                    """INSERT INTO reverse_image_search_reservations (
                        reservation_id, request_id, created_at_utc, expires_at_utc,
                        local_usage_date, guild_id, user_id, operation_type, state
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'reserved')""",
                    (
                        reservation.reservation_id, reservation.request_id,
                        self._datetime_text(reservation.created_at_utc),
                        self._datetime_text(reservation.expires_at_utc),
                        reservation.local_usage_date.isoformat(), reservation.guild_id,
                        reservation.user_id, reservation.operation_type,
                    ),
                )
                connection.commit()
                return ReverseImageSearchQuotaDecision(True, None, reservation)
            except Exception:
                connection.rollback()
                raise

    @staticmethod
    def _reverse_image_search_quota_count(
        connection: sqlite3.Connection, local_usage_date: date, *, user_id: int | None,
        operation_type: str,
    ) -> int:
        if user_id is None:
            row = connection.execute(
                "SELECT COUNT(*) AS count FROM reverse_image_search_reservations "
                "WHERE operation_type = ? AND local_usage_date = ? "
                "AND state IN ('reserved', 'committed')",
                (operation_type, local_usage_date.isoformat()),
            ).fetchone()
        else:
            row = connection.execute(
                "SELECT COUNT(*) AS count FROM reverse_image_search_reservations "
                "WHERE operation_type = ? AND local_usage_date = ? AND user_id = ? "
                "AND state IN ('reserved', 'committed')",
                (operation_type, local_usage_date.isoformat(), user_id),
            ).fetchone()
        return int(row["count"])

    def _clear_reverse_image_search_quota_sync(
        self,
        local_usage_date: date,
        user_id: int,
        operation_type: str,
    ) -> int:
        if type(user_id) is not int or user_id <= 0:
            raise ValueError("A positive user ID is required.")
        if operation_type not in {
            "google_cloud_vision_web_detection",
            "serpapi_lens_search",
            "serpapi_google_text_search",
        }:
            raise ValueError("Reverse image search operation type is invalid.")
        # This method is deliberately only used by a local maintenance script.
        # It is scoped to one user, one operation, and one local usage day.
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                "DELETE FROM reverse_image_search_reservations "
                "WHERE operation_type = ? AND local_usage_date = ? AND user_id = ?",
                (operation_type, local_usage_date.isoformat(), user_id),
            )
            return cursor.rowcount

    def _commit_reverse_image_search_reservation_sync(
        self, reservation: ReverseImageSearchReservation
    ) -> bool:
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                "UPDATE reverse_image_search_reservations SET state = 'committed' "
                "WHERE reservation_id = ? AND request_id = ? AND state = 'reserved'",
                (reservation.reservation_id, reservation.request_id),
            )
            return cursor.rowcount == 1

    def _release_reverse_image_search_reservation_sync(self, request_id: str) -> bool:
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                "UPDATE reverse_image_search_reservations SET state = 'released' "
                "WHERE request_id = ? AND state = 'reserved'",
                (request_id,),
            )
            return cursor.rowcount == 1

    def _commit_search_reservation_sync(self, reservation: SearchQuotaReservation) -> bool:
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                "UPDATE search_quota_reservations SET state = 'committed' "
                "WHERE reservation_id = ? AND parent_request_id = ? AND state = 'reserved'",
                (reservation.reservation_id, reservation.parent_request_id),
            )
            return cursor.rowcount == 1

    def _release_search_reservation_sync(self, parent_request_id: str) -> bool:
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                "UPDATE search_quota_reservations SET state = 'released' "
                "WHERE parent_request_id = ? AND state = 'reserved'", (parent_request_id,),
            )
            return cursor.rowcount == 1

    def _get_search_events_for_day_sync(
        self, local_usage_date: date, guild_id: int | None, user_id: int | None
    ) -> tuple[SearchUsageEvent, ...]:
        sql = "SELECT * FROM search_usage_events WHERE local_usage_date = ?"
        params: list[object] = [local_usage_date.isoformat()]
        if guild_id is not None:
            sql += " AND guild_id = ?"
            params.append(guild_id)
        if user_id is not None:
            sql += " AND user_id = ?"
            params.append(user_id)
        sql += " ORDER BY occurred_at_utc ASC, query_index ASC"
        with closing(self._connect()) as connection:
            rows = connection.execute(sql, params).fetchall()
        return tuple(self._search_event_from_row(row) for row in rows)

    def _reserve_image_quota_sync(
        self,
        request_id: str,
        now_utc: datetime,
        local_usage_date: date,
        guild_id: int | None,
        user_id: int,
        image_count: int,
        reservation_ttl_seconds: float,
        user_limit: int,
        guild_limit: int,
    ) -> QuotaReservationDecision:
        if not request_id or type(user_id) is not int or user_id <= 0:
            raise ValueError("A valid request_id and user_id are required.")
        if type(image_count) is not int or image_count <= 0:
            raise ValueError("image_count must be positive.")
        if reservation_ttl_seconds <= 0 or user_limit <= 0 or guild_limit <= 0:
            raise ValueError("Quota reservation limits must be positive.")
        expires_at = now_utc.timestamp() + reservation_ttl_seconds
        expires_at_utc = datetime.fromtimestamp(expires_at, tz=timezone.utc)
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._expire_reservations(connection, now_utc)
                duplicate = connection.execute(
                    "SELECT request_id FROM usage_reservations WHERE request_id = ? "
                    "UNION SELECT request_id FROM usage_events WHERE request_id = ?",
                    (request_id, request_id),
                ).fetchone()
                if duplicate is not None:
                    connection.commit()
                    return QuotaReservationDecision(False, "duplicate_request", None)

                user_images = self._image_usage_with_reservations(
                    connection,
                    local_usage_date=local_usage_date,
                    user_id=user_id,
                    guild_id=None,
                )
                if user_images + image_count > user_limit:
                    connection.commit()
                    return QuotaReservationDecision(False, "user_daily_image_quota", None)
                if guild_id is not None:
                    guild_images = self._image_usage_with_reservations(
                        connection,
                        local_usage_date=local_usage_date,
                        user_id=None,
                        guild_id=guild_id,
                    )
                    if guild_images + image_count > guild_limit:
                        connection.commit()
                        return QuotaReservationDecision(False, "guild_daily_image_quota", None)

                reservation = QuotaReservation(
                    reservation_id=str(uuid4()),
                    request_id=request_id,
                    created_at_utc=now_utc,
                    expires_at_utc=expires_at_utc,
                    local_usage_date=local_usage_date,
                    guild_id=guild_id,
                    user_id=user_id,
                    image_count=image_count,
                )
                connection.execute(
                    """
                    INSERT INTO usage_reservations (
                        reservation_id, request_id, created_at_utc, expires_at_utc,
                        local_usage_date, guild_id, user_id, modality, image_count, state
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'image', ?, 'reserved')
                    """,
                    (
                        reservation.reservation_id,
                        reservation.request_id,
                        self._datetime_text(reservation.created_at_utc),
                        self._datetime_text(reservation.expires_at_utc),
                        reservation.local_usage_date.isoformat(),
                        reservation.guild_id,
                        reservation.user_id,
                        reservation.image_count,
                    ),
                )
                connection.commit()
                return QuotaReservationDecision(True, None, reservation)
            except Exception:
                connection.rollback()
                raise

    def _reserve_chat_usage_sync(
        self,
        request_id: str,
        now_utc: datetime,
        local_usage_date: date,
        guild_id: int | None,
        user_id: int,
        provider_name: str,
        estimated_input_tokens: int,
        reserved_output_tokens: int,
        reservation_ttl_seconds: float,
        user_request_limit: int,
        user_input_token_limit: int,
        user_output_token_limit: int,
        global_chat_request_limit: int | None,
        global_deepseek_input_limit: int | None,
        global_deepseek_output_limit: int | None,
        global_qwen_request_limit: int | None,
        global_qwen_text_input_limit: int | None,
        global_qwen_text_output_limit: int | None,
        is_owner: bool,
        bypass_user_daily_limit: bool,
        bypass_user_token_limit: bool,
        bypass_reason: str | None,
    ) -> ChatUsageReservationDecision:
        if not request_id or type(user_id) is not int or user_id <= 0 or not provider_name:
            raise ValueError("A valid chat request, user ID, and provider are required.")
        if any(type(value) is not int or value < 0 for value in (estimated_input_tokens, reserved_output_tokens)):
            raise ValueError("Chat token reservations must be non-negative integers.")
        if reservation_ttl_seconds <= 0:
            raise ValueError("reservation_ttl_seconds must be positive.")
        if any(type(value) is not int or value <= 0 for value in (
            user_request_limit, user_input_token_limit, user_output_token_limit,
        )):
            raise ValueError("User chat limits must be positive integers.")
        if any(type(value) is not bool for value in (
            is_owner, bypass_user_daily_limit, bypass_user_token_limit,
        )):
            raise TypeError("Chat reservation policy flags must be booleans.")
        if (bypass_user_daily_limit or bypass_user_token_limit) and not is_owner:
            raise ValueError("Only an owner can bypass user chat limits.")
        expires_at_utc = datetime.fromtimestamp(
            now_utc.timestamp() + reservation_ttl_seconds, tz=timezone.utc
        )
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._expire_reservations(connection, now_utc)
                duplicate = connection.execute(
                    "SELECT 1 FROM chat_usage_reservations WHERE request_id = ? "
                    "UNION SELECT 1 FROM usage_events WHERE request_id = ?",
                    (request_id, request_id),
                ).fetchone()
                if duplicate is not None:
                    connection.commit()
                    return ChatUsageReservationDecision(False, "duplicate_request", None)
                totals = self._chat_usage_totals(
                    connection, local_usage_date, user_id=user_id, provider_name=None
                )
                if not bypass_user_daily_limit and totals["request_count"] + 1 > user_request_limit:
                    connection.commit()
                    return ChatUsageReservationDecision(False, "user_daily_chat_quota", None)
                if not bypass_user_token_limit:
                    if totals["input_tokens"] + estimated_input_tokens > user_input_token_limit:
                        connection.commit()
                        return ChatUsageReservationDecision(False, "user_daily_input_token_quota", None)
                    if totals["output_tokens"] + reserved_output_tokens > user_output_token_limit:
                        connection.commit()
                        return ChatUsageReservationDecision(False, "user_daily_output_token_quota", None)
                global_totals = self._chat_usage_totals(
                    connection, local_usage_date, user_id=None, provider_name=None
                )
                if global_chat_request_limit is not None and global_totals["request_count"] + 1 > global_chat_request_limit:
                    connection.commit()
                    return ChatUsageReservationDecision(False, "global_daily_chat_quota", None)
                if provider_name == "deepseek":
                    provider_totals = self._chat_usage_totals(
                        connection, local_usage_date, user_id=None, provider_name=provider_name
                    )
                    if global_deepseek_input_limit is not None and provider_totals["input_tokens"] + estimated_input_tokens > global_deepseek_input_limit:
                        connection.commit()
                        return ChatUsageReservationDecision(False, "global_daily_deepseek_input_tokens", None)
                    if global_deepseek_output_limit is not None and provider_totals["output_tokens"] + reserved_output_tokens > global_deepseek_output_limit:
                        connection.commit()
                        return ChatUsageReservationDecision(False, "global_daily_deepseek_output_tokens", None)
                if provider_name == "qwen_vision" and global_qwen_request_limit is not None and self._chat_usage_totals(
                    connection, local_usage_date, user_id=None, provider_name=provider_name
                )["request_count"] + 1 > global_qwen_request_limit:
                    connection.commit()
                    return ChatUsageReservationDecision(False, "global_daily_qwen_quota", None)
                if provider_name in _QWEN_TEXT_PROVIDER_NAMES:
                    provider_totals = self._chat_usage_totals(
                        connection, local_usage_date, user_id=None,
                        provider_name=None,
                        provider_names=_QWEN_TEXT_PROVIDER_NAMES,
                    )
                    if (
                        global_qwen_text_input_limit is not None
                        and provider_totals["input_tokens"] + estimated_input_tokens
                        > global_qwen_text_input_limit
                    ):
                        connection.commit()
                        return ChatUsageReservationDecision(
                            False, "global_daily_qwen_text_input_tokens", None
                        )
                    if (
                        global_qwen_text_output_limit is not None
                        and provider_totals["output_tokens"] + reserved_output_tokens
                        > global_qwen_text_output_limit
                    ):
                        connection.commit()
                        return ChatUsageReservationDecision(
                            False, "global_daily_qwen_text_output_tokens", None
                        )
                reservation = ChatUsageReservation(
                    reservation_id=str(uuid4()), request_id=request_id,
                    created_at_utc=now_utc, expires_at_utc=expires_at_utc,
                    local_usage_date=local_usage_date, guild_id=guild_id, user_id=user_id,
                    provider_name=provider_name,
                    estimated_input_tokens=estimated_input_tokens,
                    reserved_output_tokens=reserved_output_tokens,
                    is_owner=is_owner,
                    limit_bypassed=(bypass_user_daily_limit or bypass_user_token_limit),
                    bypass_reason=bypass_reason if (bypass_user_daily_limit or bypass_user_token_limit) else None,
                )
                connection.execute(
                    """INSERT INTO chat_usage_reservations (
                        reservation_id, request_id, created_at_utc, expires_at_utc,
                        local_usage_date, guild_id, user_id, provider_name,
                        estimated_input_tokens, reserved_output_tokens, is_owner,
                        limit_bypassed, bypass_reason, state
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'reserved')""",
                    (
                        reservation.reservation_id, reservation.request_id,
                        self._datetime_text(reservation.created_at_utc),
                        self._datetime_text(reservation.expires_at_utc),
                        reservation.local_usage_date.isoformat(), reservation.guild_id,
                        reservation.user_id, reservation.provider_name,
                        reservation.estimated_input_tokens, reservation.reserved_output_tokens,
                        int(reservation.is_owner), int(reservation.limit_bypassed),
                        reservation.bypass_reason,
                    ),
                )
                connection.commit()
                return ChatUsageReservationDecision(True, None, reservation)
            except Exception:
                connection.rollback()
                raise

    def _reserve_chat_request_admission_sync(
        self,
        request_id: str,
        now_utc: datetime,
        local_usage_date: date,
        guild_id: int | None,
        user_id: int,
        reservation_ttl_seconds: float,
        user_request_limit: int,
        global_chat_request_limit: int | None,
        is_owner: bool,
        bypass_user_daily_limit: bool,
        bypass_reason: str | None,
    ) -> ChatUsageReservationDecision:
        if not request_id or type(user_id) is not int or user_id <= 0:
            raise ValueError("A valid chat request and user ID are required.")
        if reservation_ttl_seconds <= 0 or type(user_request_limit) is not int or user_request_limit <= 0:
            raise ValueError("Request admission limits must be positive.")
        self._validate_optional_limit(global_chat_request_limit, "global_chat_request_limit")
        if type(is_owner) is not bool or type(bypass_user_daily_limit) is not bool:
            raise TypeError("Request admission policy flags must be booleans.")
        if bypass_user_daily_limit and not is_owner:
            raise ValueError("Only an owner can bypass a user daily chat limit.")
        if bypass_reason is not None and not isinstance(bypass_reason, str):
            raise TypeError("bypass_reason must be a string or None.")
        expires_at_utc = datetime.fromtimestamp(
            now_utc.timestamp() + reservation_ttl_seconds, tz=timezone.utc
        )
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._expire_reservations(connection, now_utc)
                duplicate = connection.execute(
                    "SELECT 1 FROM chat_usage_reservations WHERE request_id = ? "
                    "UNION SELECT 1 FROM usage_events WHERE request_id = ?",
                    (request_id, request_id),
                ).fetchone()
                if duplicate is not None:
                    connection.commit()
                    return ChatUsageReservationDecision(False, "duplicate_request", None)
                user_totals = self._chat_usage_totals(
                    connection, local_usage_date, user_id=user_id, provider_name=None
                )
                if (
                    not bypass_user_daily_limit
                    and user_totals["request_count"] + 1 > user_request_limit
                ):
                    connection.commit()
                    return ChatUsageReservationDecision(False, "user_daily_chat_quota", None)
                global_totals = self._chat_usage_totals(
                    connection, local_usage_date, user_id=None, provider_name=None
                )
                if (
                    global_chat_request_limit is not None
                    and global_totals["request_count"] + 1 > global_chat_request_limit
                ):
                    connection.commit()
                    return ChatUsageReservationDecision(False, "global_daily_chat_quota", None)
                reservation = ChatUsageReservation(
                    reservation_id=str(uuid4()),
                    request_id=request_id,
                    created_at_utc=now_utc,
                    expires_at_utc=expires_at_utc,
                    local_usage_date=local_usage_date,
                    guild_id=guild_id,
                    user_id=user_id,
                    provider_name=_REQUEST_ADMISSION_PROVIDER,
                    estimated_input_tokens=0,
                    reserved_output_tokens=0,
                    is_owner=is_owner,
                    limit_bypassed=bypass_user_daily_limit,
                    bypass_reason=bypass_reason if bypass_user_daily_limit else None,
                )
                self._insert_chat_usage_reservation(connection, reservation)
                connection.commit()
                return ChatUsageReservationDecision(True, None, reservation)
            except Exception:
                connection.rollback()
                raise

    def _upgrade_chat_usage_reservation_sync(
        self,
        reservation: ChatUsageReservation,
        now_utc: datetime,
        provider_name: str,
        estimated_input_tokens: int,
        reserved_output_tokens: int,
        user_input_token_limit: int,
        user_output_token_limit: int,
        global_deepseek_input_limit: int | None,
        global_deepseek_output_limit: int | None,
        global_qwen_request_limit: int | None,
        global_qwen_text_input_limit: int | None,
        global_qwen_text_output_limit: int | None,
        bypass_user_token_limit: bool,
    ) -> ChatUsageUpgradeDecision:
        if not isinstance(reservation, ChatUsageReservation):
            raise TypeError("reservation must be a ChatUsageReservation.")
        if provider_name not in _UPGRADEABLE_CHAT_PROVIDERS:
            raise ValueError("provider_name is not supported for chat reservation upgrade.")
        if any(
            type(value) is not int or value < 0
            for value in (estimated_input_tokens, reserved_output_tokens)
        ):
            raise ValueError("Chat token reservations must be non-negative integers.")
        if provider_name.endswith("_template") and (
            estimated_input_tokens != 0 or reserved_output_tokens != 0
        ):
            raise ValueError("Template chat reservation upgrades must reserve zero tokens.")
        if any(
            type(value) is not int or value <= 0
            for value in (user_input_token_limit, user_output_token_limit)
        ):
            raise ValueError("User token limits must be positive integers.")
        self._validate_optional_limit(
            global_deepseek_input_limit, "global_deepseek_input_limit"
        )
        self._validate_optional_limit(
            global_deepseek_output_limit, "global_deepseek_output_limit"
        )
        self._validate_optional_limit(global_qwen_request_limit, "global_qwen_request_limit")
        self._validate_optional_limit(
            global_qwen_text_input_limit, "global_qwen_text_input_limit"
        )
        self._validate_optional_limit(
            global_qwen_text_output_limit, "global_qwen_text_output_limit"
        )
        if type(bypass_user_token_limit) is not bool:
            raise TypeError("bypass_user_token_limit must be a boolean.")

        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._expire_reservations(connection, now_utc)
                row = connection.execute(
                    "SELECT * FROM chat_usage_reservations WHERE reservation_id = ?",
                    (reservation.reservation_id,),
                ).fetchone()
                if row is None:
                    connection.commit()
                    return ChatUsageUpgradeDecision(False, "reservation_not_found", None)
                stored = self._chat_reservation_from_row(row)
                if not self._same_chat_reservation_identity(stored, reservation):
                    connection.commit()
                    return ChatUsageUpgradeDecision(
                        False, "reservation_identity_mismatch", None
                    )
                if stored.state != "reserved":
                    connection.commit()
                    return ChatUsageUpgradeDecision(False, "reservation_not_reserved", None)
                if bypass_user_token_limit and not stored.is_owner:
                    connection.commit()
                    return ChatUsageUpgradeDecision(False, "owner_bypass_not_allowed", None)
                if stored.provider_name != _REQUEST_ADMISSION_PROVIDER:
                    if (
                        stored.provider_name == provider_name
                        and stored.estimated_input_tokens == estimated_input_tokens
                        and stored.reserved_output_tokens == reserved_output_tokens
                    ):
                        connection.commit()
                        return ChatUsageUpgradeDecision(
                            True, "already_upgraded", stored, idempotent=True
                        )
                    connection.commit()
                    return ChatUsageUpgradeDecision(
                        False, "reservation_already_upgraded", None
                    )
                if (
                    stored.estimated_input_tokens != 0
                    or stored.reserved_output_tokens != 0
                ):
                    connection.commit()
                    return ChatUsageUpgradeDecision(
                        False, "reservation_identity_mismatch", None
                    )

                user_totals = self._chat_usage_totals(
                    connection,
                    stored.local_usage_date,
                    user_id=stored.user_id,
                    provider_name=None,
                    exclude_reservation_id=stored.reservation_id,
                )
                if not bypass_user_token_limit:
                    if (
                        user_totals["input_tokens"] + estimated_input_tokens
                        > user_input_token_limit
                    ):
                        connection.commit()
                        return ChatUsageUpgradeDecision(
                            False, "user_daily_input_token_quota", None
                        )
                    if (
                        user_totals["output_tokens"] + reserved_output_tokens
                        > user_output_token_limit
                    ):
                        connection.commit()
                        return ChatUsageUpgradeDecision(
                            False, "user_daily_output_token_quota", None
                        )

                if provider_name == "deepseek":
                    provider_totals = self._chat_usage_totals(
                        connection,
                        stored.local_usage_date,
                        user_id=None,
                        provider_name=provider_name,
                        exclude_reservation_id=stored.reservation_id,
                    )
                    if (
                        global_deepseek_input_limit is not None
                        and provider_totals["input_tokens"] + estimated_input_tokens
                        > global_deepseek_input_limit
                    ):
                        connection.commit()
                        return ChatUsageUpgradeDecision(
                            False, "global_daily_deepseek_input_tokens", None
                        )
                    if (
                        global_deepseek_output_limit is not None
                        and provider_totals["output_tokens"] + reserved_output_tokens
                        > global_deepseek_output_limit
                    ):
                        connection.commit()
                        return ChatUsageUpgradeDecision(
                            False, "global_daily_deepseek_output_tokens", None
                        )
                if provider_name == "qwen_vision":
                    qwen_totals = self._chat_usage_totals(
                        connection,
                        stored.local_usage_date,
                        user_id=None,
                        provider_name=provider_name,
                        exclude_reservation_id=stored.reservation_id,
                    )
                    if (
                        global_qwen_request_limit is not None
                        and qwen_totals["request_count"] + 1
                        > global_qwen_request_limit
                    ):
                        connection.commit()
                        return ChatUsageUpgradeDecision(
                            False, "global_daily_qwen_quota", None
                        )
                if provider_name in _QWEN_TEXT_PROVIDER_NAMES:
                    qwen_text_totals = self._chat_usage_totals(
                        connection,
                        stored.local_usage_date,
                        user_id=None,
                        provider_name=None,
                        provider_names=_QWEN_TEXT_PROVIDER_NAMES,
                        exclude_reservation_id=stored.reservation_id,
                    )
                    if (
                        global_qwen_text_input_limit is not None
                        and qwen_text_totals["input_tokens"] + estimated_input_tokens
                        > global_qwen_text_input_limit
                    ):
                        connection.commit()
                        return ChatUsageUpgradeDecision(
                            False, "global_daily_qwen_text_input_tokens", None
                        )
                    if (
                        global_qwen_text_output_limit is not None
                        and qwen_text_totals["output_tokens"] + reserved_output_tokens
                        > global_qwen_text_output_limit
                    ):
                        connection.commit()
                        return ChatUsageUpgradeDecision(
                            False, "global_daily_qwen_text_output_tokens", None
                        )

                cursor = connection.execute(
                    """UPDATE chat_usage_reservations
                    SET provider_name = ?, estimated_input_tokens = ?, reserved_output_tokens = ?,
                        limit_bypassed = ?, bypass_reason = ?
                    WHERE reservation_id = ? AND request_id = ? AND user_id = ?
                      AND local_usage_date = ? AND provider_name = ? AND state = 'reserved'""",
                    (
                        provider_name,
                        estimated_input_tokens,
                        reserved_output_tokens,
                        int(stored.limit_bypassed or bypass_user_token_limit),
                        (
                            "owner_user_scope"
                            if bypass_user_token_limit
                            else stored.bypass_reason
                        ),
                        stored.reservation_id,
                        stored.request_id,
                        stored.user_id,
                        stored.local_usage_date.isoformat(),
                        _REQUEST_ADMISSION_PROVIDER,
                    ),
                )
                if cursor.rowcount != 1:
                    raise UsageRepositoryError("Chat reservation upgrade lost its reserved row.")
                updated = ChatUsageReservation(
                    reservation_id=stored.reservation_id,
                    request_id=stored.request_id,
                    created_at_utc=stored.created_at_utc,
                    expires_at_utc=stored.expires_at_utc,
                    local_usage_date=stored.local_usage_date,
                    guild_id=stored.guild_id,
                    user_id=stored.user_id,
                    provider_name=provider_name,
                    estimated_input_tokens=estimated_input_tokens,
                    reserved_output_tokens=reserved_output_tokens,
                    is_owner=stored.is_owner,
                    limit_bypassed=(stored.limit_bypassed or bypass_user_token_limit),
                    bypass_reason=(
                        "owner_user_scope"
                        if bypass_user_token_limit
                        else stored.bypass_reason
                    ),
                    state="reserved",
                )
                connection.commit()
                return ChatUsageUpgradeDecision(True, None, updated)
            except Exception:
                connection.rollback()
                raise

    def _reserve_premium_gpt_sync(
        self,
        request_id: str,
        now_utc: datetime,
        local_usage_date: date,
        guild_id: int | None,
        user_id: int,
        reservation_ttl_seconds: float,
        cooldown_hours: int,
        user_limit: int,
        guild_limit: int,
        bypass_user_cooldown: bool,
    ) -> PremiumReservationDecision:
        if not request_id or type(user_id) is not int or user_id <= 0:
            raise ValueError("A valid request_id and user_id are required.")
        if any(type(value) is not int or value <= 0 for value in (cooldown_hours, user_limit, guild_limit)):
            raise ValueError("Premium limits must be positive integers.")
        if type(bypass_user_cooldown) is not bool:
            raise TypeError("bypass_user_cooldown must be a boolean.")
        if reservation_ttl_seconds <= 0:
            raise ValueError("reservation_ttl_seconds must be positive.")
        expires_at_utc = datetime.fromtimestamp(
            now_utc.timestamp() + reservation_ttl_seconds, tz=timezone.utc
        )
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._expire_reservations(connection, now_utc)
                duplicate = connection.execute(
                    "SELECT request_id FROM usage_reservations WHERE request_id = ? "
                    "UNION SELECT request_id FROM usage_events WHERE request_id = ?",
                    (request_id, request_id),
                ).fetchone()
                if duplicate is not None:
                    connection.commit()
                    return PremiumReservationDecision(False, "duplicate_request", None)
                if not bypass_user_cooldown:
                    cooldown_cutoff = datetime.fromtimestamp(
                        now_utc.timestamp() - cooldown_hours * 3600, tz=timezone.utc
                    )
                    recent_success = connection.execute(
                        "SELECT 1 FROM usage_events WHERE provider_name = 'openai_gpt' "
                        "AND user_id = ? AND outcome = 'success' AND occurred_at_utc > ? LIMIT 1",
                        (user_id, self._datetime_text(cooldown_cutoff)),
                    ).fetchone()
                    if recent_success is not None:
                        connection.commit()
                        return PremiumReservationDecision(False, "gpt_cooldown", None)
                if self._premium_count(connection, local_usage_date, user_id=user_id, guild_id=None) >= user_limit:
                    connection.commit()
                    return PremiumReservationDecision(False, "gpt_user_daily_limit", None)
                if guild_id is not None and self._premium_count(
                    connection, local_usage_date, user_id=None, guild_id=guild_id
                ) >= guild_limit:
                    connection.commit()
                    return PremiumReservationDecision(False, "gpt_guild_daily_limit", None)
                reservation = PremiumReservation(
                    reservation_id=str(uuid4()), request_id=request_id,
                    created_at_utc=now_utc, expires_at_utc=expires_at_utc,
                    local_usage_date=local_usage_date, guild_id=guild_id, user_id=user_id,
                )
                connection.execute(
                    """INSERT INTO usage_reservations (
                    reservation_id, request_id, created_at_utc, expires_at_utc,
                    local_usage_date, guild_id, user_id, modality, image_count, state
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'premium_gpt', 0, 'reserved')""",
                    (reservation.reservation_id, reservation.request_id,
                     self._datetime_text(reservation.created_at_utc),
                     self._datetime_text(reservation.expires_at_utc),
                     reservation.local_usage_date.isoformat(), reservation.guild_id,
                     reservation.user_id),
                )
                connection.commit()
                return PremiumReservationDecision(True, None, reservation)
            except Exception:
                connection.rollback()
                raise

    def _commit_reservation_sync(
        self, reservation: QuotaReservation, event: UsageEvent
    ) -> bool:
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                cursor = connection.execute(
                    """
                    INSERT OR IGNORE INTO usage_events (
                        request_id, occurred_at_utc, local_usage_date, guild_id, channel_id,
                    user_id, provider_name, model_name, modality, image_count,
                    input_tokens, output_tokens, total_tokens, cached_input_tokens,
                    estimated_cost, currency, outcome, error_category, duration_ms,
                    usage_is_estimated, is_owner, limit_bypassed, bypass_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    self._event_parameters(event),
                )
                connection.execute(
                    """
                    UPDATE usage_reservations
                    SET state = 'committed'
                    WHERE reservation_id = ? AND request_id = ? AND state = 'reserved'
                    """,
                    (reservation.reservation_id, reservation.request_id),
                )
                connection.commit()
                return cursor.rowcount == 1
            except Exception:
                connection.rollback()
                raise

    def _commit_premium_reservation_sync(
        self, reservation: PremiumReservation, event: UsageEvent
    ) -> bool:
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                cursor = connection.execute(
                    """INSERT OR IGNORE INTO usage_events (
                    request_id, occurred_at_utc, local_usage_date, guild_id, channel_id,
                    user_id, provider_name, model_name, modality, image_count,
                    input_tokens, output_tokens, total_tokens, cached_input_tokens,
                    estimated_cost, currency, outcome, error_category, duration_ms,
                    usage_is_estimated, is_owner, limit_bypassed, bypass_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    self._event_parameters(event),
                )
                connection.execute(
                    "UPDATE usage_reservations SET state = 'committed' "
                    "WHERE reservation_id = ? AND request_id = ? AND modality = 'premium_gpt' AND state = 'reserved'",
                    (reservation.reservation_id, reservation.request_id),
                )
                connection.commit()
                return cursor.rowcount == 1
            except Exception:
                connection.rollback()
                raise

    def _commit_chat_usage_reservation_sync(
        self, reservation: ChatUsageReservation, event: UsageEvent
    ) -> bool:
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                cursor = connection.execute(
                    """INSERT OR IGNORE INTO usage_events (
                    request_id, occurred_at_utc, local_usage_date, guild_id, channel_id,
                    user_id, provider_name, model_name, modality, image_count,
                    input_tokens, output_tokens, total_tokens, cached_input_tokens,
                    estimated_cost, currency, outcome, error_category, duration_ms,
                    usage_is_estimated, is_owner, limit_bypassed, bypass_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    self._event_parameters(event),
                )
                connection.execute(
                    "UPDATE chat_usage_reservations SET state = 'committed' "
                    "WHERE reservation_id = ? AND request_id = ? AND state = 'reserved'",
                    (reservation.reservation_id, reservation.request_id),
                )
                connection.commit()
                return cursor.rowcount == 1
            except Exception:
                connection.rollback()
                raise

    def _commit_upgraded_chat_usage_reservation_sync(
        self, reservation: ChatUsageReservation, event: UsageEvent
    ) -> ReservationSettlementDecision:
        if not isinstance(reservation, ChatUsageReservation):
            raise TypeError("chat_reservation must be a ChatUsageReservation.")
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                chat_row = connection.execute(
                    "SELECT * FROM chat_usage_reservations WHERE reservation_id = ?",
                    (reservation.reservation_id,),
                ).fetchone()
                if chat_row is None:
                    connection.commit()
                    return ReservationSettlementDecision(False, "reservation_not_found")
                stored_chat = self._chat_reservation_from_row(chat_row)
                existing_event = connection.execute(
                    "SELECT * FROM usage_events WHERE request_id = ?",
                    (event.request_id,),
                ).fetchone()
                if existing_event is not None:
                    if not self._event_matches_existing_row(existing_event, event):
                        connection.commit()
                        return ReservationSettlementDecision(
                            False, "event_identity_mismatch"
                        )
                    if not self._same_chat_reservation_identity(
                        stored_chat, reservation
                    ) or not self._matching_chat_settlement_identity(
                        reservation, event
                    ):
                        connection.commit()
                        return ReservationSettlementDecision(
                            False, "reservation_identity_mismatch"
                        )
                    rejection_reason = self._single_chat_settlement_rejection_reason(
                        stored_chat, event
                    )
                    if rejection_reason is not None:
                        connection.commit()
                        return ReservationSettlementDecision(False, rejection_reason)
                    if stored_chat.state == "committed":
                        connection.commit()
                        return ReservationSettlementDecision(
                            True, "already_committed", idempotent=True
                        )
                    connection.commit()
                    return ReservationSettlementDecision(
                        False, "event_reservation_mismatch"
                    )

                if not self._same_chat_reservation_identity(
                    stored_chat, reservation
                ) or not self._matching_chat_settlement_identity(reservation, event):
                    connection.commit()
                    return ReservationSettlementDecision(
                        False, "reservation_identity_mismatch"
                    )
                if stored_chat.state != "reserved":
                    connection.commit()
                    return ReservationSettlementDecision(False, "reservation_not_reserved")
                rejection_reason = self._single_chat_settlement_rejection_reason(
                    stored_chat, event
                )
                if rejection_reason is not None:
                    connection.commit()
                    return ReservationSettlementDecision(False, rejection_reason)
                connection.execute(
                    """INSERT INTO usage_events (
                    request_id, occurred_at_utc, local_usage_date, guild_id, channel_id,
                    user_id, provider_name, model_name, modality, image_count,
                    input_tokens, output_tokens, total_tokens, cached_input_tokens,
                    estimated_cost, currency, outcome, error_category, duration_ms,
                    usage_is_estimated, is_owner, limit_bypassed, bypass_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    self._event_parameters(event),
                )
                chat_update = connection.execute(
                    """UPDATE chat_usage_reservations SET state = 'committed'
                    WHERE reservation_id = ? AND request_id = ? AND user_id = ?
                      AND local_usage_date = ? AND state = 'reserved'""",
                    (
                        reservation.reservation_id,
                        reservation.request_id,
                        reservation.user_id,
                        reservation.local_usage_date.isoformat(),
                    ),
                )
                if chat_update.rowcount != 1:
                    raise UsageRepositoryError(
                        "Chat reservation settlement lost its reserved row."
                    )
                connection.commit()
                return ReservationSettlementDecision(True, None)
            except Exception:
                connection.rollback()
                raise

    def _commit_chat_and_feature_reservations_sync(
        self,
        chat_reservation: ChatUsageReservation,
        feature_reservation: QuotaReservation | PremiumReservation,
        event: UsageEvent,
        feature_modality: str,
    ) -> ReservationSettlementDecision:
        if not isinstance(chat_reservation, ChatUsageReservation):
            raise TypeError("chat_reservation must be a ChatUsageReservation.")
        expected_feature_type = (
            QuotaReservation if feature_modality == "image" else PremiumReservation
        )
        if not isinstance(feature_reservation, expected_feature_type):
            raise TypeError("feature reservation type does not match its settlement operation.")
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                chat_row = connection.execute(
                    "SELECT * FROM chat_usage_reservations WHERE reservation_id = ?",
                    (chat_reservation.reservation_id,),
                ).fetchone()
                feature_row = connection.execute(
                    "SELECT * FROM usage_reservations WHERE reservation_id = ? AND modality = ?",
                    (feature_reservation.reservation_id, feature_modality),
                ).fetchone()
                if chat_row is None or feature_row is None:
                    connection.commit()
                    return ReservationSettlementDecision(False, "reservation_not_found")
                stored_chat = self._chat_reservation_from_row(chat_row)
                existing_event = connection.execute(
                    "SELECT * FROM usage_events WHERE request_id = ?",
                    (event.request_id,),
                ).fetchone()
                if existing_event is not None:
                    if not self._event_matches_existing_row(existing_event, event):
                        connection.commit()
                        return ReservationSettlementDecision(
                            False, "event_identity_mismatch"
                        )
                    if not self._matching_settlement_identity(
                        chat_reservation, feature_reservation, event
                    ) or not self._same_chat_reservation_identity(
                        stored_chat, chat_reservation
                    ) or not self._same_feature_reservation_identity(
                        feature_row, feature_reservation
                    ):
                        connection.commit()
                        return ReservationSettlementDecision(
                            False, "reservation_identity_mismatch"
                        )
                    rejection_reason = self._feature_settlement_rejection_reason(
                        feature_modality, stored_chat, feature_row, event
                    )
                    if rejection_reason is not None:
                        connection.commit()
                        return ReservationSettlementDecision(False, rejection_reason)
                    if (
                        stored_chat.state == "committed"
                        and str(feature_row["state"]) == "committed"
                    ):
                        connection.commit()
                        return ReservationSettlementDecision(
                            True, "already_committed", idempotent=True
                        )
                    connection.commit()
                    return ReservationSettlementDecision(
                        False, "event_reservation_mismatch"
                    )

                if not self._matching_settlement_identity(
                    chat_reservation, feature_reservation, event
                ) or not self._same_chat_reservation_identity(
                    stored_chat, chat_reservation
                ) or not self._same_feature_reservation_identity(
                    feature_row, feature_reservation
                ):
                    connection.commit()
                    return ReservationSettlementDecision(
                        False, "reservation_identity_mismatch"
                    )
                if (
                    stored_chat.state != "reserved"
                    or str(feature_row["state"]) != "reserved"
                ):
                    connection.commit()
                    return ReservationSettlementDecision(False, "reservation_not_reserved")
                rejection_reason = self._feature_settlement_rejection_reason(
                    feature_modality, stored_chat, feature_row, event
                )
                if rejection_reason is not None:
                    connection.commit()
                    return ReservationSettlementDecision(False, rejection_reason)
                connection.execute(
                    """INSERT INTO usage_events (
                    request_id, occurred_at_utc, local_usage_date, guild_id, channel_id,
                    user_id, provider_name, model_name, modality, image_count,
                    input_tokens, output_tokens, total_tokens, cached_input_tokens,
                    estimated_cost, currency, outcome, error_category, duration_ms,
                    usage_is_estimated, is_owner, limit_bypassed, bypass_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    self._event_parameters(event),
                )
                chat_update = connection.execute(
                    """UPDATE chat_usage_reservations SET state = 'committed'
                    WHERE reservation_id = ? AND request_id = ? AND user_id = ?
                      AND local_usage_date = ? AND state = 'reserved'""",
                    (
                        chat_reservation.reservation_id,
                        chat_reservation.request_id,
                        chat_reservation.user_id,
                        chat_reservation.local_usage_date.isoformat(),
                    ),
                )
                if chat_update.rowcount != 1:
                    raise UsageRepositoryError("Chat reservation settlement lost its reserved row.")
                feature_update = connection.execute(
                    """UPDATE usage_reservations SET state = 'committed'
                    WHERE reservation_id = ? AND request_id = ? AND user_id = ?
                      AND local_usage_date = ? AND modality = ? AND state = 'reserved'""",
                    (
                        feature_reservation.reservation_id,
                        feature_reservation.request_id,
                        feature_reservation.user_id,
                        feature_reservation.local_usage_date.isoformat(),
                        feature_modality,
                    ),
                )
                if feature_update.rowcount != 1:
                    raise UsageRepositoryError("Feature reservation settlement lost its reserved row.")
                connection.commit()
                return ReservationSettlementDecision(True, None)
            except Exception:
                connection.rollback()
                raise

    def _release_reservation_sync(self, request_id: str) -> bool:
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                "UPDATE usage_reservations SET state = 'released' "
                "WHERE request_id = ? AND state = 'reserved'",
                (request_id,),
            )
            return cursor.rowcount == 1

    def _release_chat_usage_reservation_sync(self, request_id: str) -> bool:
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                "UPDATE chat_usage_reservations SET state = 'released' "
                "WHERE request_id = ? AND state = 'reserved'",
                (request_id,),
            )
            return cursor.rowcount == 1

    def _expire_reservations_sync(self, now_utc: datetime) -> int:
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                count = self._expire_reservations(connection, now_utc)
                connection.commit()
                return count
            except Exception:
                connection.rollback()
                raise

    def _get_events_for_day_sync(
        self, local_usage_date: date, guild_id: int | None, provider_name: str | None
    ) -> tuple[UsageEvent, ...]:
        clauses = ["local_usage_date = ?"]
        parameters: list[object] = [local_usage_date.isoformat()]
        if guild_id is not None:
            clauses.append("guild_id = ?")
            parameters.append(guild_id)
        if provider_name is not None:
            clauses.append("provider_name = ?")
            parameters.append(provider_name)
        query = "SELECT * FROM usage_events WHERE " + " AND ".join(clauses)
        with closing(self._connect()) as connection:
            rows = connection.execute(query, parameters).fetchall()
        return tuple(self._event_from_row(row) for row in rows)

    def _get_image_research_events_for_day_sync(
        self,
        local_usage_date: date,
        guild_id: int | None,
        user_id: int | None,
    ) -> tuple[ImageResearchUsageEvent, ...]:
        clauses = ["local_usage_date = ?"]
        parameters: list[object] = [local_usage_date.isoformat()]
        if guild_id is not None:
            clauses.append("guild_id = ?")
            parameters.append(guild_id)
        if user_id is not None:
            clauses.append("user_id = ?")
            parameters.append(user_id)
        query = (
            "SELECT * FROM image_research_usage_events WHERE "
            + " AND ".join(clauses)
            + " ORDER BY occurred_at_utc ASC, event_id ASC"
        )
        with closing(self._connect()) as connection:
            rows = connection.execute(query, parameters).fetchall()
        return tuple(self._image_research_event_from_row(row) for row in rows)

    def _get_summary_events_for_day_sync(
        self,
        local_usage_date: date,
        guild_id: int | None,
        user_id: int | None,
        provider_name: str | None,
    ) -> tuple[SummaryUsageEvent, ...]:
        clauses = ["local_usage_date = ?"]
        parameters: list[object] = [local_usage_date.isoformat()]
        if guild_id is not None:
            clauses.append("guild_id = ?")
            parameters.append(guild_id)
        if user_id is not None:
            clauses.append("user_id = ?")
            parameters.append(user_id)
        if provider_name is not None:
            clauses.append("provider_name = ?")
            parameters.append(provider_name)
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT * FROM summary_usage_events WHERE "
                + " AND ".join(clauses)
                + " ORDER BY occurred_at_utc ASC, event_id ASC",
                tuple(parameters),
            ).fetchall()
        return tuple(self._summary_event_from_row(row) for row in rows)

    def _get_events_for_user_sync(
        self, user_id: int, start_date: date, end_date: date
    ) -> tuple[UsageEvent, ...]:
        if type(user_id) is not int or user_id <= 0 or end_date < start_date:
            raise ValueError("Invalid user usage query range.")
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT * FROM usage_events
                WHERE user_id = ? AND local_usage_date >= ? AND local_usage_date <= ?
                ORDER BY local_usage_date ASC, occurred_at_utc ASC
                """,
                (user_id, start_date.isoformat(), end_date.isoformat()),
            ).fetchall()
        return tuple(self._event_from_row(row) for row in rows)

    def _get_summary_events_for_user_sync(
        self, user_id: int, start_date: date, end_date: date
    ) -> tuple[SummaryUsageEvent, ...]:
        if type(user_id) is not int or user_id <= 0 or end_date < start_date:
            raise ValueError("Invalid user summary usage query range.")
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """SELECT * FROM summary_usage_events
                WHERE user_id = ? AND local_usage_date >= ? AND local_usage_date <= ?
                ORDER BY local_usage_date ASC, occurred_at_utc ASC""",
                (user_id, start_date.isoformat(), end_date.isoformat()),
            ).fetchall()
        return tuple(self._summary_event_from_row(row) for row in rows)

    def _get_safety_classifier_events_for_day_sync(
        self,
        local_usage_date: date,
        guild_id: int | None,
        user_id: int | None,
        provider_name: str | None,
    ) -> tuple[SafetyClassifierUsageEvent, ...]:
        clauses = ["local_usage_date = ?"]
        parameters: list[object] = [local_usage_date.isoformat()]
        if guild_id is not None:
            clauses.append("guild_id = ?")
            parameters.append(guild_id)
        if user_id is not None:
            clauses.append("user_id = ?")
            parameters.append(user_id)
        if provider_name is not None:
            clauses.append("provider_name = ?")
            parameters.append(provider_name)
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT * FROM safety_classifier_usage_events WHERE "
                + " AND ".join(clauses)
                + " ORDER BY occurred_at_utc ASC, event_id ASC",
                tuple(parameters),
            ).fetchall()
        return tuple(self._safety_classifier_event_from_row(row) for row in rows)

    def _get_safety_classifier_events_for_user_sync(
        self, user_id: int, start_date: date, end_date: date
    ) -> tuple[SafetyClassifierUsageEvent, ...]:
        if type(user_id) is not int or user_id <= 0 or end_date < start_date:
            raise ValueError("Invalid user safety classifier usage query range.")
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """SELECT * FROM safety_classifier_usage_events
                WHERE user_id = ? AND local_usage_date >= ? AND local_usage_date <= ?
                ORDER BY local_usage_date ASC, occurred_at_utc ASC""",
                (user_id, start_date.isoformat(), end_date.isoformat()),
            ).fetchall()
        return tuple(self._safety_classifier_event_from_row(row) for row in rows)

    def _cleanup_before_sync(self, cutoff_date: date, protected_date: date) -> int:
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                cursor = connection.execute(
                    "DELETE FROM usage_events "
                    "WHERE local_usage_date < ? AND local_usage_date <> ?",
                    (cutoff_date.isoformat(), protected_date.isoformat()),
                )
                connection.execute(
                    """
                    DELETE FROM usage_reservations
                    WHERE local_usage_date < ? AND local_usage_date <> ?
                      AND state IN ('committed', 'released', 'expired')
                    """,
                    (cutoff_date.isoformat(), protected_date.isoformat()),
                )
                connection.execute(
                    "DELETE FROM search_usage_events WHERE local_usage_date < ? AND local_usage_date <> ?",
                    (cutoff_date.isoformat(), protected_date.isoformat()),
                )
                connection.execute(
                    "DELETE FROM image_research_usage_events WHERE local_usage_date < ? AND local_usage_date <> ?",
                    (cutoff_date.isoformat(), protected_date.isoformat()),
                )
                connection.execute(
                    "DELETE FROM summary_usage_events WHERE local_usage_date < ? AND local_usage_date <> ?",
                    (cutoff_date.isoformat(), protected_date.isoformat()),
                )
                classifier_cursor = connection.execute(
                    "DELETE FROM safety_classifier_usage_events "
                    "WHERE local_usage_date < ? AND local_usage_date <> ?",
                    (cutoff_date.isoformat(), protected_date.isoformat()),
                )
                connection.execute(
                    "DELETE FROM search_quota_reservations WHERE local_usage_date < ? "
                    "AND local_usage_date <> ? AND state IN ('committed', 'released', 'expired')",
                    (cutoff_date.isoformat(), protected_date.isoformat()),
                )
                connection.execute(
                    "DELETE FROM chat_usage_reservations WHERE local_usage_date < ? "
                    "AND local_usage_date <> ? AND state IN ('committed', 'released', 'expired')",
                    (cutoff_date.isoformat(), protected_date.isoformat()),
                )
                connection.execute(
                    "DELETE FROM reverse_image_search_reservations WHERE local_usage_date < ? "
                    "AND local_usage_date <> ? AND state IN ('committed', 'released', 'expired')",
                    (cutoff_date.isoformat(), protected_date.isoformat()),
                )
                connection.execute(
                    "DELETE FROM summary_usage_reservations WHERE local_usage_date < ? "
                    "AND local_usage_date <> ? AND state IN ('committed', 'released', 'expired')",
                    (cutoff_date.isoformat(), protected_date.isoformat()),
                )
                connection.commit()
                return cursor.rowcount + classifier_cursor.rowcount
            except Exception:
                connection.rollback()
                raise

    def _count_events_before_sync(self, cutoff_date: date, protected_date: date) -> int:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS count FROM usage_events "
                "WHERE local_usage_date < ? AND local_usage_date <> ?",
                (cutoff_date.isoformat(), protected_date.isoformat()),
            ).fetchone()
            search_row = connection.execute(
                "SELECT COUNT(*) AS count FROM search_usage_events "
                "WHERE local_usage_date < ? AND local_usage_date <> ?",
                (cutoff_date.isoformat(), protected_date.isoformat()),
            ).fetchone()
            image_research_row = connection.execute(
                "SELECT COUNT(*) AS count FROM image_research_usage_events "
                "WHERE local_usage_date < ? AND local_usage_date <> ?",
                (cutoff_date.isoformat(), protected_date.isoformat()),
            ).fetchone()
            summary_row = connection.execute(
                "SELECT COUNT(*) AS count FROM summary_usage_events "
                "WHERE local_usage_date < ? AND local_usage_date <> ?",
                (cutoff_date.isoformat(), protected_date.isoformat()),
            ).fetchone()
            classifier_row = connection.execute(
                "SELECT COUNT(*) AS count FROM safety_classifier_usage_events "
                "WHERE local_usage_date < ? AND local_usage_date <> ?",
                (cutoff_date.isoformat(), protected_date.isoformat()),
            ).fetchone()
        return (
            int(row["count"])
            + int(search_row["count"])
            + int(image_research_row["count"])
            + int(summary_row["count"])
            + int(classifier_row["count"])
        )

    def _schema_version_sync(self) -> int:
        with closing(self._connect()) as connection:
            row = connection.execute("SELECT version FROM schema_version LIMIT 1").fetchone()
        if row is None:
            raise UsageRepositoryError("Usage database has no schema version.")
        return int(row["version"])

    def _journal_mode_sync(self) -> str:
        with closing(self._connect()) as connection:
            row = connection.execute("PRAGMA journal_mode").fetchone()
        return str(row[0]).lower()

    @staticmethod
    def _image_usage_with_reservations(
        connection: sqlite3.Connection,
        *,
        local_usage_date: date,
        user_id: int | None,
        guild_id: int | None,
    ) -> int:
        if (user_id is None) == (guild_id is None):
            raise ValueError("Exactly one quota scope is required.")
        column = "user_id" if user_id is not None else "guild_id"
        identifier = user_id if user_id is not None else guild_id
        event_row = connection.execute(
            f"""
            SELECT COALESCE(SUM(image_count), 0) AS count
            FROM usage_events
            WHERE local_usage_date = ? AND {column} = ?
              AND modality = 'image' AND outcome = 'success'
            """,
            (local_usage_date.isoformat(), identifier),
        ).fetchone()
        reservation_row = connection.execute(
            f"""
            SELECT COALESCE(SUM(image_count), 0) AS count
            FROM usage_reservations
            WHERE local_usage_date = ? AND {column} = ?
              AND modality = 'image' AND state = 'reserved'
            """,
            (local_usage_date.isoformat(), identifier),
        ).fetchone()
        return int(event_row["count"]) + int(reservation_row["count"])

    @staticmethod
    def _premium_count(
        connection: sqlite3.Connection, local_usage_date: date, *, user_id: int | None, guild_id: int | None
    ) -> int:
        if (user_id is None) == (guild_id is None):
            raise ValueError("Exactly one premium scope is required.")
        column, identifier = ("user_id", user_id) if user_id is not None else ("guild_id", guild_id)
        events = connection.execute(
            f"SELECT COUNT(*) AS count FROM usage_events WHERE local_usage_date = ? AND {column} = ? "
            "AND provider_name = 'openai_gpt' AND outcome = 'success'",
            (local_usage_date.isoformat(), identifier),
        ).fetchone()
        holds = connection.execute(
            f"SELECT COUNT(*) AS count FROM usage_reservations WHERE local_usage_date = ? AND {column} = ? "
            "AND modality = 'premium_gpt' AND state = 'reserved'",
            (local_usage_date.isoformat(), identifier),
        ).fetchone()
        return int(events["count"]) + int(holds["count"])

    @staticmethod
    def _validate_optional_limit(value: int | None, field_name: str) -> None:
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"{field_name} must be a non-negative integer or None.")

    @staticmethod
    def _insert_chat_usage_reservation(
        connection: sqlite3.Connection, reservation: ChatUsageReservation
    ) -> None:
        connection.execute(
            """INSERT INTO chat_usage_reservations (
                reservation_id, request_id, created_at_utc, expires_at_utc,
                local_usage_date, guild_id, user_id, provider_name,
                estimated_input_tokens, reserved_output_tokens, is_owner,
                limit_bypassed, bypass_reason, state
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                reservation.reservation_id,
                reservation.request_id,
                SQLiteUsageRepository._datetime_text(reservation.created_at_utc),
                SQLiteUsageRepository._datetime_text(reservation.expires_at_utc),
                reservation.local_usage_date.isoformat(),
                reservation.guild_id,
                reservation.user_id,
                reservation.provider_name,
                reservation.estimated_input_tokens,
                reservation.reserved_output_tokens,
                int(reservation.is_owner),
                int(reservation.limit_bypassed),
                reservation.bypass_reason,
                reservation.state,
            ),
        )

    @staticmethod
    def _insert_summary_reservation(
        connection: sqlite3.Connection, reservation: SummaryUsageReservation
    ) -> None:
        connection.execute(
            """INSERT INTO summary_usage_reservations (
                reservation_id, operation_id, parent_request_id, operation_index,
                created_at_utc, expires_at_utc, local_usage_date, guild_id,
                channel_id, user_id, provider_name, estimated_input_tokens,
                reserved_output_tokens, is_owner, limit_bypassed, bypass_reason, state
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                reservation.reservation_id,
                reservation.operation_id,
                reservation.parent_request_id,
                reservation.operation_index,
                SQLiteUsageRepository._datetime_text(reservation.created_at_utc),
                SQLiteUsageRepository._datetime_text(reservation.expires_at_utc),
                reservation.local_usage_date.isoformat(),
                reservation.guild_id,
                reservation.channel_id,
                reservation.user_id,
                reservation.provider_name,
                reservation.estimated_input_tokens,
                reservation.reserved_output_tokens,
                int(reservation.is_owner),
                int(reservation.limit_bypassed),
                reservation.bypass_reason,
                reservation.state,
            ),
        )

    @staticmethod
    def _same_chat_reservation_identity(
        stored: ChatUsageReservation, supplied: ChatUsageReservation
    ) -> bool:
        return (
            stored.reservation_id == supplied.reservation_id
            and stored.request_id == supplied.request_id
            and stored.user_id == supplied.user_id
            and stored.guild_id == supplied.guild_id
            and stored.local_usage_date == supplied.local_usage_date
        )

    @staticmethod
    def _same_feature_reservation_identity(
        row: sqlite3.Row, reservation: QuotaReservation | PremiumReservation
    ) -> bool:
        return (
            str(row["reservation_id"]) == reservation.reservation_id
            and str(row["request_id"]) == reservation.request_id
            and int(row["user_id"]) == reservation.user_id
            and row["guild_id"] == reservation.guild_id
            and str(row["local_usage_date"]) == reservation.local_usage_date.isoformat()
        )

    @staticmethod
    def _matching_settlement_identity(
        chat_reservation: ChatUsageReservation,
        feature_reservation: QuotaReservation | PremiumReservation,
        event: UsageEvent,
    ) -> bool:
        return (
            chat_reservation.request_id == feature_reservation.request_id == event.request_id
            and chat_reservation.user_id == feature_reservation.user_id == event.user_id
            and chat_reservation.guild_id == feature_reservation.guild_id == event.guild_id
            and (
                chat_reservation.local_usage_date
                == feature_reservation.local_usage_date
                == event.local_usage_date
            )
        )

    @staticmethod
    def _matching_chat_settlement_identity(
        chat_reservation: ChatUsageReservation, event: UsageEvent
    ) -> bool:
        return (
            chat_reservation.request_id == event.request_id
            and chat_reservation.user_id == event.user_id
            and chat_reservation.guild_id == event.guild_id
            and chat_reservation.local_usage_date == event.local_usage_date
        )

    @staticmethod
    def _owner_trace_matches(
        stored_chat: ChatUsageReservation, event: UsageEvent
    ) -> bool:
        return (
            event.is_owner == stored_chat.is_owner
            and event.limit_bypassed == stored_chat.limit_bypassed
            and event.bypass_reason == stored_chat.bypass_reason
        )

    @staticmethod
    def _chat_settlement_rejection_reason(
        stored_chat: ChatUsageReservation, event: UsageEvent
    ) -> str | None:
        if stored_chat.provider_name == _REQUEST_ADMISSION_PROVIDER:
            return "chat_reservation_not_upgraded"
        if stored_chat.provider_name != event.provider_name:
            return "provider_identity_mismatch"
        if event.outcome != "success":
            return "event_outcome_mismatch"
        if not SQLiteUsageRepository._owner_trace_matches(stored_chat, event):
            return "owner_trace_mismatch"
        return None

    @staticmethod
    def _single_chat_settlement_rejection_reason(
        stored_chat: ChatUsageReservation, event: UsageEvent
    ) -> str | None:
        chat_rejection_reason = SQLiteUsageRepository._chat_settlement_rejection_reason(
            stored_chat, event
        )
        if chat_rejection_reason is not None:
            return chat_rejection_reason
        if event.modality == "image" or event.image_count > 0:
            return "image_reservation_required"
        if event.modality != "text":
            return "event_modality_mismatch"
        if stored_chat.provider_name == "openai_gpt":
            return "premium_reservation_required"
        if stored_chat.provider_name in {"qwen_vision", "image_research_template"}:
            return "image_reservation_required"
        if stored_chat.provider_name not in {
            "amas_identity_template", "amas_safety_template",
            "continuity_prior_event_template", "deepseek", "qwen_text",
            "qwen_character", "text_search_template",
            "relationship_continuity_memory_template",
            "relationship_continuity_timing_template",
            "relationship_continuity_return_template",
            "relationship_position_template",
            "relationship_category_boundary_template",
            "user_system_claim_clarification_template",
        }:
            return "feature_reservation_required"
        return None

    @staticmethod
    def _feature_settlement_rejection_reason(
        feature_modality: str,
        stored_chat: ChatUsageReservation,
        feature_row: sqlite3.Row,
        event: UsageEvent,
    ) -> str | None:
        chat_rejection_reason = SQLiteUsageRepository._chat_settlement_rejection_reason(
            stored_chat, event
        )
        if chat_rejection_reason is not None:
            return chat_rejection_reason
        if feature_modality == "image":
            if stored_chat.provider_name == "openai_gpt":
                return "premium_reservation_required"
            if stored_chat.provider_name not in {
                "qwen_vision",
                "deepseek",
                "image_research_template",
            }:
                return "feature_reservation_required"
            if event.modality != "image":
                return "event_modality_mismatch"
            if event.image_count != int(feature_row["image_count"]):
                return "image_count_mismatch"
            return None
        if feature_modality == "premium_gpt":
            if (
                event.provider_name != "openai_gpt"
                or stored_chat.provider_name != "openai_gpt"
            ):
                return "provider_identity_mismatch"
            if event.modality == "image" or event.image_count > 0:
                return "image_reservation_required"
            if event.modality != "text":
                return "event_modality_mismatch"
            return None
        return "feature_reservation_required"

    @staticmethod
    def _event_matches_existing_row(row: sqlite3.Row, event: UsageEvent) -> bool:
        """Require a replayed event to equal every persisted content-free field."""
        return (
            str(row["request_id"]) == event.request_id
            and str(row["occurred_at_utc"])
            == SQLiteUsageRepository._datetime_text(event.occurred_at_utc)
            and str(row["local_usage_date"]) == event.local_usage_date.isoformat()
            and row["guild_id"] == event.guild_id
            and row["channel_id"] == event.channel_id
            and int(row["user_id"]) == event.user_id
            and str(row["provider_name"]) == event.provider_name
            and str(row["model_name"]) == event.model_name
            and str(row["modality"]) == event.modality
            and int(row["image_count"]) == event.image_count
            and row["input_tokens"] == event.input_tokens
            and row["output_tokens"] == event.output_tokens
            and row["total_tokens"] == event.total_tokens
            and row["cached_input_tokens"] == event.cached_input_tokens
            and row["estimated_cost"]
            == (str(event.estimated_cost) if event.estimated_cost is not None else None)
            and str(row["currency"]) == event.currency
            and str(row["outcome"]) == event.outcome
            and row["error_category"] == event.error_category
            and row["duration_ms"] == event.duration_ms
            and int(row["usage_is_estimated"]) == int(event.usage_is_estimated)
            and int(row["is_owner"]) == int(event.is_owner)
            and int(row["limit_bypassed"]) == int(event.limit_bypassed)
            and row["bypass_reason"] == event.bypass_reason
        )

    @staticmethod
    def _chat_reservation_from_row(row: sqlite3.Row) -> ChatUsageReservation:
        return ChatUsageReservation(
            reservation_id=str(row["reservation_id"]),
            request_id=str(row["request_id"]),
            created_at_utc=datetime.fromisoformat(str(row["created_at_utc"])),
            expires_at_utc=datetime.fromisoformat(str(row["expires_at_utc"])),
            local_usage_date=date.fromisoformat(str(row["local_usage_date"])),
            guild_id=row["guild_id"],
            user_id=int(row["user_id"]),
            provider_name=str(row["provider_name"]),
            estimated_input_tokens=int(row["estimated_input_tokens"]),
            reserved_output_tokens=int(row["reserved_output_tokens"]),
            is_owner=bool(row["is_owner"]),
            limit_bypassed=bool(row["limit_bypassed"]),
            bypass_reason=row["bypass_reason"],
            state=str(row["state"]),
        )

    @staticmethod
    def _summary_reservation_from_row(row: sqlite3.Row) -> SummaryUsageReservation:
        return SummaryUsageReservation(
            reservation_id=str(row["reservation_id"]),
            operation_id=str(row["operation_id"]),
            parent_request_id=str(row["parent_request_id"]),
            operation_index=int(row["operation_index"]),
            created_at_utc=datetime.fromisoformat(str(row["created_at_utc"])),
            expires_at_utc=datetime.fromisoformat(str(row["expires_at_utc"])),
            local_usage_date=date.fromisoformat(str(row["local_usage_date"])),
            guild_id=row["guild_id"],
            channel_id=row["channel_id"],
            user_id=int(row["user_id"]),
            provider_name=str(row["provider_name"]),
            estimated_input_tokens=int(row["estimated_input_tokens"]),
            reserved_output_tokens=int(row["reserved_output_tokens"]),
            is_owner=bool(row["is_owner"]),
            limit_bypassed=bool(row["limit_bypassed"]),
            bypass_reason=row["bypass_reason"],
            state=str(row["state"]),
        )

    @staticmethod
    def _summary_event_from_row(row: sqlite3.Row) -> SummaryUsageEvent:
        return SummaryUsageEvent(
            event_id=str(row["event_id"]),
            parent_request_id=str(row["parent_request_id"]),
            operation_index=int(row["operation_index"]),
            occurred_at_utc=datetime.fromisoformat(str(row["occurred_at_utc"])),
            local_usage_date=date.fromisoformat(str(row["local_usage_date"])),
            guild_id=row["guild_id"],
            channel_id=row["channel_id"],
            user_id=int(row["user_id"]),
            provider_name=str(row["provider_name"]),
            model_name=str(row["model_name"]),
            operation_type=str(row["operation_type"]),
            summarized_message_count=int(row["summarized_message_count"]),
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
            total_tokens=row["total_tokens"],
            cached_input_tokens=row["cached_input_tokens"],
            estimated_cost=(
                Decimal(str(row["estimated_cost"]))
                if row["estimated_cost"] is not None
                else None
            ),
            currency=str(row["currency"]),
            outcome=str(row["outcome"]),
            error_category=row["error_category"],
            duration_ms=row["duration_ms"],
            usage_is_estimated=bool(row["usage_is_estimated"]),
            is_owner=bool(row["is_owner"]),
            limit_bypassed=bool(row["limit_bypassed"]),
            bypass_reason=row["bypass_reason"],
        )

    @staticmethod
    def _safety_classifier_event_from_row(row: sqlite3.Row) -> SafetyClassifierUsageEvent:
        return SafetyClassifierUsageEvent(
            event_id=str(row["event_id"]),
            parent_request_id=str(row["parent_request_id"]),
            operation_index=int(row["operation_index"]),
            occurred_at_utc=datetime.fromisoformat(str(row["occurred_at_utc"])),
            local_usage_date=date.fromisoformat(str(row["local_usage_date"])),
            guild_id=row["guild_id"],
            channel_id=row["channel_id"],
            user_id=int(row["user_id"]),
            provider_name=str(row["provider_name"]),
            model_name=str(row["model_name"]),
            operation=str(row["operation"]),
            prompt_version=str(row["prompt_version"]),
            provider_call_attempted=bool(row["provider_call_attempted"]),
            outcome=str(row["outcome"]),
            error_category=row["error_category"],
            action=row["action"],
            reason=row["reason"],
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
            total_tokens=row["total_tokens"],
            cached_input_tokens=row["cached_input_tokens"],
            estimated_cost=(
                Decimal(str(row["estimated_cost"]))
                if row["estimated_cost"] is not None
                else None
            ),
            currency=str(row["currency"]),
            duration_ms=int(row["duration_ms"]),
        )

    @staticmethod
    def _summary_settlement_rejection_reason(
        stored: SummaryUsageReservation,
        event: SummaryUsageEvent,
        expected_outcomes: frozenset[str],
    ) -> str | None:
        if (
            stored.operation_id
            != summary_operation_id(
                event.parent_request_id, event.operation_index, event.operation_type
            )
            or stored.reservation_id != f"summary-reservation:{stored.operation_id}"
            or event.event_id != f"summary-event:{stored.operation_id}"
            or stored.parent_request_id != event.parent_request_id
            or stored.operation_index != event.operation_index
            or stored.local_usage_date != event.local_usage_date
            or stored.guild_id != event.guild_id
            or stored.channel_id != event.channel_id
            or stored.user_id != event.user_id
        ):
            return "reservation_identity_mismatch"
        if event.provider_name != "deepseek" or event.operation_type not in {
            "conversation_summary",
            "resonance_relationship_evaluation",
        }:
            return "provider_identity_mismatch"
        if event.outcome not in expected_outcomes:
            return "event_outcome_mismatch"
        if (
            event.is_owner != stored.is_owner
            or event.limit_bypassed != stored.limit_bypassed
            or event.bypass_reason != stored.bypass_reason
        ):
            return "owner_trace_mismatch"
        return None

    @staticmethod
    def _same_summary_reservation_identity(
        stored: SummaryUsageReservation, supplied: SummaryUsageReservation
    ) -> bool:
        """Validate an immutable operation identity without trusting the caller.

        ``state`` is intentionally excluded: an idempotent settlement/recovery
        commonly receives the original in-memory ``reserved`` object after the
        database row has become ``committed`` or ``released``.  All immutable
        scope, provider, token-hold, and owner-trace values must still agree.
        """
        return (
            stored.reservation_id == supplied.reservation_id
            and stored.operation_id == supplied.operation_id
            and stored.parent_request_id == supplied.parent_request_id
            and stored.operation_index == supplied.operation_index
            and SQLiteUsageRepository._datetime_text(stored.created_at_utc)
            == SQLiteUsageRepository._datetime_text(supplied.created_at_utc)
            and SQLiteUsageRepository._datetime_text(stored.expires_at_utc)
            == SQLiteUsageRepository._datetime_text(supplied.expires_at_utc)
            and stored.local_usage_date == supplied.local_usage_date
            and stored.guild_id == supplied.guild_id
            and stored.channel_id == supplied.channel_id
            and stored.user_id == supplied.user_id
            and stored.provider_name == supplied.provider_name
            and stored.estimated_input_tokens == supplied.estimated_input_tokens
            and stored.reserved_output_tokens == supplied.reserved_output_tokens
            and stored.is_owner == supplied.is_owner
            and stored.limit_bypassed == supplied.limit_bypassed
            and stored.bypass_reason == supplied.bypass_reason
        )

    @staticmethod
    def _summary_event_matches_existing_row(
        row: sqlite3.Row, event: SummaryUsageEvent
    ) -> bool:
        return (
            str(row["event_id"]) == event.event_id
            and str(row["parent_request_id"]) == event.parent_request_id
            and int(row["operation_index"]) == event.operation_index
            and str(row["occurred_at_utc"])
            == SQLiteUsageRepository._datetime_text(event.occurred_at_utc)
            and str(row["local_usage_date"]) == event.local_usage_date.isoformat()
            and row["guild_id"] == event.guild_id
            and row["channel_id"] == event.channel_id
            and int(row["user_id"]) == event.user_id
            and str(row["provider_name"]) == event.provider_name
            and str(row["model_name"]) == event.model_name
            and str(row["operation_type"]) == event.operation_type
            and int(row["summarized_message_count"]) == event.summarized_message_count
            and row["input_tokens"] == event.input_tokens
            and row["output_tokens"] == event.output_tokens
            and row["total_tokens"] == event.total_tokens
            and row["cached_input_tokens"] == event.cached_input_tokens
            and row["estimated_cost"]
            == (str(event.estimated_cost) if event.estimated_cost is not None else None)
            and str(row["currency"]) == event.currency
            and str(row["outcome"]) == event.outcome
            and row["error_category"] == event.error_category
            and row["duration_ms"] == event.duration_ms
            and int(row["usage_is_estimated"]) == int(event.usage_is_estimated)
            and int(row["is_owner"]) == int(event.is_owner)
            and int(row["limit_bypassed"]) == int(event.limit_bypassed)
            and row["bypass_reason"] == event.bypass_reason
        )

    @staticmethod
    def _safety_classifier_event_matches_existing_row(
        row: sqlite3.Row, event: SafetyClassifierUsageEvent
    ) -> bool:
        return (
            str(row["event_id"]) == event.event_id
            and str(row["parent_request_id"]) == event.parent_request_id
            and int(row["operation_index"]) == event.operation_index
            and str(row["occurred_at_utc"])
            == SQLiteUsageRepository._datetime_text(event.occurred_at_utc)
            and str(row["local_usage_date"]) == event.local_usage_date.isoformat()
            and row["guild_id"] == event.guild_id
            and row["channel_id"] == event.channel_id
            and int(row["user_id"]) == event.user_id
            and str(row["provider_name"]) == event.provider_name
            and str(row["model_name"]) == event.model_name
            and str(row["operation"]) == event.operation
            and str(row["prompt_version"]) == event.prompt_version
            and bool(row["provider_call_attempted"]) == event.provider_call_attempted
            and str(row["outcome"]) == event.outcome
            and row["error_category"] == event.error_category
            and row["action"] == event.action
            and row["reason"] == event.reason
            and row["input_tokens"] == event.input_tokens
            and row["output_tokens"] == event.output_tokens
            and row["total_tokens"] == event.total_tokens
            and row["cached_input_tokens"] == event.cached_input_tokens
            and row["estimated_cost"]
            == (str(event.estimated_cost) if event.estimated_cost is not None else None)
            and str(row["currency"]) == event.currency
            and int(row["duration_ms"]) == event.duration_ms
        )

    @staticmethod
    def _summary_cost_admission_rejection_reason(
        connection: sqlite3.Connection,
        *,
        local_usage_date: date,
        user_id: int,
        guild_id: int | None,
        proposed_input_tokens: int,
        proposed_output_tokens: int,
        cost_limits_enabled: bool,
        user_daily_cost_limit: Decimal | None,
        guild_daily_cost_limit: Decimal | None,
        global_daily_cost_limit: Decimal | None,
        deepseek_pricing: ProviderPricing,
        bypass_user_cost_limit: bool,
    ) -> str | None:
        """Check cost ceilings with this transaction's active summary holds.

        Summary admission needs a transaction-local cost check because a
        read-then-insert sequence lets concurrent summaries oversell the same
        daily budget.  Only configured DeepSeek pricing can produce a safe
        estimate; a zero/unconfigured price intentionally leaves cost policy
        non-blocking rather than claiming a false zero cost.
        """
        if not cost_limits_enabled or not deepseek_pricing.configured:
            return None

        proposed_cost = SQLiteUsageRepository._summary_hold_estimated_cost(
            proposed_input_tokens,
            proposed_output_tokens,
            deepseek_pricing,
        )
        if proposed_cost is None:
            return None

        global_total = SQLiteUsageRepository._settled_and_pending_summary_cost(
            connection,
            local_usage_date=local_usage_date,
            scope_column=None,
            scope_value=None,
            deepseek_pricing=deepseek_pricing,
        )
        if (
            global_daily_cost_limit is not None
            and global_total + proposed_cost > global_daily_cost_limit
        ):
            return "global_daily_cost"

        if guild_id is not None:
            guild_total = SQLiteUsageRepository._settled_and_pending_summary_cost(
                connection,
                local_usage_date=local_usage_date,
                scope_column="guild_id",
                scope_value=guild_id,
                deepseek_pricing=deepseek_pricing,
            )
            if (
                guild_daily_cost_limit is not None
                and guild_total + proposed_cost > guild_daily_cost_limit
            ):
                return "guild_daily_cost"

        if not bypass_user_cost_limit:
            user_total = SQLiteUsageRepository._settled_and_pending_summary_cost(
                connection,
                local_usage_date=local_usage_date,
                scope_column="user_id",
                scope_value=user_id,
                deepseek_pricing=deepseek_pricing,
            )
            if (
                user_daily_cost_limit is not None
                and user_total + proposed_cost > user_daily_cost_limit
            ):
                return "user_daily_cost"
        return None

    @staticmethod
    def _settled_and_pending_summary_cost(
        connection: sqlite3.Connection,
        *,
        local_usage_date: date,
        scope_column: str | None,
        scope_value: int | None,
        deepseek_pricing: ProviderPricing,
    ) -> Decimal:
        if scope_column is None:
            clause = "1 = 1"
            params: tuple[object, ...] = (local_usage_date.isoformat(),)
        else:
            if scope_column not in {"user_id", "guild_id"} or scope_value is None:
                raise ValueError("Invalid summary cost scope.")
            clause = f"{scope_column} = ?"
            params = (local_usage_date.isoformat(), scope_value)

        settled_primary = connection.execute(
            f"""SELECT estimated_cost FROM usage_events
            WHERE local_usage_date = ? AND {clause}
              AND estimated_cost IS NOT NULL""",
            params,
        ).fetchall()
        settled_summary = connection.execute(
            f"""SELECT estimated_cost FROM summary_usage_events
            WHERE local_usage_date = ? AND {clause}
              AND estimated_cost IS NOT NULL""",
            params,
        ).fetchall()
        settled_search = connection.execute(
            f"""SELECT estimated_cost FROM search_usage_events
            WHERE local_usage_date = ? AND {clause}
              AND estimated_cost IS NOT NULL""",
            params,
        ).fetchall()
        settled_image_research = connection.execute(
            f"""SELECT estimated_cost FROM image_research_usage_events
            WHERE local_usage_date = ? AND {clause}
              AND estimated_cost IS NOT NULL""",
            params,
        ).fetchall()
        holds = connection.execute(
            f"""SELECT estimated_input_tokens, reserved_output_tokens
            FROM summary_usage_reservations
            WHERE local_usage_date = ? AND {clause} AND state = 'reserved'""",
            params,
        ).fetchall()
        settled = sum(
            (
                Decimal(str(row["estimated_cost"]))
                for row in (
                    *settled_primary,
                    *settled_summary,
                    *settled_search,
                    *settled_image_research,
                )
            ),
            Decimal("0"),
        )
        pending = sum(
            (
                SQLiteUsageRepository._summary_hold_estimated_cost(
                    int(row["estimated_input_tokens"]),
                    int(row["reserved_output_tokens"]),
                    deepseek_pricing,
                )
                or Decimal("0")
                for row in holds
            ),
            Decimal("0"),
        )
        return settled + pending

    @staticmethod
    def _summary_hold_estimated_cost(
        input_tokens: int,
        output_tokens: int,
        pricing: ProviderPricing,
    ) -> Decimal | None:
        if not pricing.configured:
            return None
        return (
            Decimal(input_tokens) * pricing.input_per_million_tokens / MILLION
            + Decimal(output_tokens) * pricing.output_per_million_tokens / MILLION
        )

    @staticmethod
    def _chat_usage_totals(
        connection: sqlite3.Connection,
        local_usage_date: date,
        *,
        user_id: int | None,
        provider_name: str | None,
        provider_names: frozenset[str] | None = None,
        exclude_reservation_id: str | None = None,
    ) -> dict[str, int]:
        if provider_name is not None and provider_names is not None:
            raise ValueError("Specify one provider name or a provider-name set, not both.")
        clause = "user_id = ?" if user_id is not None else "1 = 1"
        if provider_name is not None:
            provider_clause = "provider_name = ? AND "
            provider_params = [provider_name]
        elif provider_names is not None:
            if not provider_names or not all(
                isinstance(name, str) and name for name in provider_names
            ):
                raise ValueError("provider_names must be non-blank strings.")
            provider_clause = (
                "provider_name IN ("
                + ", ".join("?" for _ in provider_names)
                + ") AND "
            )
            provider_params = sorted(provider_names)
        else:
            provider_clause = ""
            provider_params = []
        params_list: list[object] = [local_usage_date.isoformat()]
        params_list.extend(provider_params)
        if user_id is not None:
            params_list.append(user_id)
        params = tuple(params_list)
        events = connection.execute(
            f"""SELECT COUNT(*) AS request_count,
                COALESCE(SUM(input_tokens), 0) AS input_tokens,
                COALESCE(SUM(output_tokens), 0) AS output_tokens
            FROM usage_events WHERE local_usage_date = ? AND {provider_clause}{clause}
              AND outcome = 'success'""",
            params,
        ).fetchone()
        reservation_exclusion = ""
        reservation_params: list[object] = list(params)
        if exclude_reservation_id is not None:
            reservation_exclusion = " AND reservation_id <> ?"
            reservation_params.append(exclude_reservation_id)
        reservations = connection.execute(
            f"""SELECT COUNT(*) AS request_count,
                COALESCE(SUM(estimated_input_tokens), 0) AS input_tokens,
                COALESCE(SUM(reserved_output_tokens), 0) AS output_tokens
            FROM chat_usage_reservations WHERE local_usage_date = ? AND {provider_clause}{clause}
              AND state = 'reserved'{reservation_exclusion}""",
            tuple(reservation_params),
        ).fetchone()
        summary_input_tokens = 0
        summary_output_tokens = 0
        if provider_name in {None, "deepseek"}:
            summary_events = connection.execute(
                f"""SELECT COALESCE(SUM(input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(output_tokens), 0) AS output_tokens
                FROM summary_usage_events WHERE local_usage_date = ? AND {clause}
                  AND outcome = 'success'""",
                tuple(
                    [local_usage_date.isoformat()]
                    + ([user_id] if user_id is not None else [])
                ),
            ).fetchone()
            summary_holds = connection.execute(
                f"""SELECT COALESCE(SUM(estimated_input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(reserved_output_tokens), 0) AS output_tokens
                FROM summary_usage_reservations WHERE local_usage_date = ? AND {clause}
                  AND state = 'reserved'""",
                tuple(
                    [local_usage_date.isoformat()]
                    + ([user_id] if user_id is not None else [])
                ),
            ).fetchone()
            summary_input_tokens = int(summary_events["input_tokens"]) + int(
                summary_holds["input_tokens"]
            )
            summary_output_tokens = int(summary_events["output_tokens"]) + int(
                summary_holds["output_tokens"]
            )
        return {
            "request_count": int(events["request_count"]) + int(reservations["request_count"]),
            "input_tokens": (
                int(events["input_tokens"])
                + int(reservations["input_tokens"])
                + summary_input_tokens
            ),
            "output_tokens": (
                int(events["output_tokens"])
                + int(reservations["output_tokens"])
                + summary_output_tokens
            ),
        }

    @staticmethod
    def _expire_reservations(connection: sqlite3.Connection, now_utc: datetime) -> int:
        cursor = connection.execute(
            "UPDATE usage_reservations SET state = 'expired' "
            "WHERE state = 'reserved' AND expires_at_utc <= ?",
            (SQLiteUsageRepository._datetime_text(now_utc),),
        )
        reverse_cursor = connection.execute(
            "UPDATE reverse_image_search_reservations SET state = 'expired' "
            "WHERE state = 'reserved' AND expires_at_utc <= ?",
            (SQLiteUsageRepository._datetime_text(now_utc),),
        )
        chat_cursor = connection.execute(
            "UPDATE chat_usage_reservations SET state = 'expired' "
            "WHERE state = 'reserved' AND expires_at_utc <= ?",
            (SQLiteUsageRepository._datetime_text(now_utc),),
        )
        summary_cursor = connection.execute(
            "UPDATE summary_usage_reservations SET state = 'expired' "
            "WHERE state = 'reserved' AND expires_at_utc <= ?",
            (SQLiteUsageRepository._datetime_text(now_utc),),
        )
        return (
            cursor.rowcount
            + reverse_cursor.rowcount
            + chat_cursor.rowcount
            + summary_cursor.rowcount
        )

    @staticmethod
    def _event_parameters(event: UsageEvent) -> tuple[object, ...]:
        return (
            event.request_id,
            SQLiteUsageRepository._datetime_text(event.occurred_at_utc),
            event.local_usage_date.isoformat(),
            event.guild_id,
            event.channel_id,
            event.user_id,
            event.provider_name,
            event.model_name,
            event.modality,
            event.image_count,
            event.input_tokens,
            event.output_tokens,
            event.total_tokens,
            event.cached_input_tokens,
            str(event.estimated_cost) if event.estimated_cost is not None else None,
            event.currency,
            event.outcome,
            event.error_category,
            event.duration_ms,
            int(event.usage_is_estimated),
            int(event.is_owner),
            int(event.limit_bypassed),
            event.bypass_reason,
        )

    @staticmethod
    def _summary_event_parameters(event: SummaryUsageEvent) -> tuple[object, ...]:
        return (
            event.event_id,
            event.parent_request_id,
            event.operation_index,
            SQLiteUsageRepository._datetime_text(event.occurred_at_utc),
            event.local_usage_date.isoformat(),
            event.guild_id,
            event.channel_id,
            event.user_id,
            event.provider_name,
            event.model_name,
            event.operation_type,
            event.summarized_message_count,
            event.input_tokens,
            event.output_tokens,
            event.total_tokens,
            event.cached_input_tokens,
            str(event.estimated_cost) if event.estimated_cost is not None else None,
            event.currency,
            event.outcome,
            event.error_category,
            event.duration_ms,
            int(event.usage_is_estimated),
            int(event.is_owner),
            int(event.limit_bypassed),
            event.bypass_reason,
        )

    @staticmethod
    def _safety_classifier_event_parameters(
        event: SafetyClassifierUsageEvent,
    ) -> tuple[object, ...]:
        return (
            event.event_id,
            event.parent_request_id,
            event.operation_index,
            SQLiteUsageRepository._datetime_text(event.occurred_at_utc),
            event.local_usage_date.isoformat(),
            event.guild_id,
            event.channel_id,
            event.user_id,
            event.provider_name,
            event.model_name,
            event.operation,
            event.prompt_version,
            int(event.provider_call_attempted),
            event.outcome,
            event.error_category,
            event.action,
            event.reason,
            event.input_tokens,
            event.output_tokens,
            event.total_tokens,
            event.cached_input_tokens,
            str(event.estimated_cost) if event.estimated_cost is not None else None,
            event.currency,
            event.duration_ms,
        )

    @staticmethod
    def _datetime_text(value: datetime) -> str:
        return value.astimezone(timezone.utc).isoformat()

    @staticmethod
    def _event_from_row(row: sqlite3.Row) -> UsageEvent:
        raw_cost = row["estimated_cost"]
        return UsageEvent(
            request_id=row["request_id"],
            occurred_at_utc=datetime.fromisoformat(row["occurred_at_utc"]),
            local_usage_date=date.fromisoformat(row["local_usage_date"]),
            guild_id=row["guild_id"],
            channel_id=row["channel_id"],
            user_id=row["user_id"],
            provider_name=row["provider_name"],
            model_name=row["model_name"],
            modality=row["modality"],
            image_count=row["image_count"],
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
            total_tokens=row["total_tokens"],
            cached_input_tokens=row["cached_input_tokens"],
            estimated_cost=Decimal(raw_cost) if raw_cost is not None else None,
            currency=row["currency"],
            outcome=row["outcome"],
            error_category=row["error_category"],
            duration_ms=row["duration_ms"],
            usage_is_estimated=bool(row["usage_is_estimated"]),
            is_owner=bool(row["is_owner"]),
            limit_bypassed=bool(row["limit_bypassed"]),
            bypass_reason=row["bypass_reason"],
        )

    @staticmethod
    def _search_event_from_row(row: sqlite3.Row) -> SearchUsageEvent:
        raw_cost = row["estimated_cost"]
        return SearchUsageEvent(
            event_id=row["event_id"], parent_request_id=row["parent_request_id"],
            occurred_at_utc=datetime.fromisoformat(row["occurred_at_utc"]),
            local_usage_date=date.fromisoformat(row["local_usage_date"]),
            guild_id=row["guild_id"], user_id=row["user_id"],
            provider_name=row["provider_name"], operation_type=row["operation_type"],
            query_index=row["query_index"], freshness=row["freshness"],
            result_count=row["result_count"], usable_result_count=row["usable_result_count"],
            outcome=row["outcome"], duration_ms=row["duration_ms"],
            estimated_cost=Decimal(raw_cost) if raw_cost is not None else None,
            currency=row["currency"], error_category=row["error_category"],
        )

    @staticmethod
    def _image_research_event_from_row(row: sqlite3.Row) -> ImageResearchUsageEvent:
        raw_cost = row["estimated_cost"]
        return ImageResearchUsageEvent(
            event_id=row["event_id"], parent_request_id=row["parent_request_id"],
            occurred_at_utc=datetime.fromisoformat(row["occurred_at_utc"]),
            local_usage_date=date.fromisoformat(row["local_usage_date"]),
            guild_id=row["guild_id"], channel_id=row["channel_id"], user_id=row["user_id"],
            provider_name=row["provider_name"], operation_type=row["operation_type"],
            image_count=row["image_count"], visible_text_count=row["visible_text_count"],
            candidate_count=row["candidate_count"], query_count=row["query_count"],
            source_count=row["source_count"], resolution_status=row["resolution_status"],
            consistency_level=row["consistency_level"], evidence_status=row["evidence_status"],
            input_tokens=row["input_tokens"], output_tokens=row["output_tokens"],
            cached_input_tokens=row["cached_input_tokens"],
            estimated_cost=Decimal(raw_cost) if raw_cost is not None else None,
            currency=row["currency"], outcome=row["outcome"],
            error_category=row["error_category"], duration_ms=row["duration_ms"],
        )
