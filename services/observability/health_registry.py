"""Concurrency-safe, content-free in-memory operational health metadata."""

import asyncio
from collections import Counter, deque
from dataclasses import dataclass, replace
from datetime import datetime, timezone

from services.application.lifecycle import ApplicationLifecycle, ApplicationState

from .error_classifier import ErrorCategory


@dataclass(frozen=True, slots=True)
class ProviderHealth:
    enabled: bool
    initialized: bool
    model_name: str | None
    last_request_at_utc: datetime | None
    last_success_at_utc: datetime | None
    last_failure_at_utc: datetime | None
    last_error_category: ErrorCategory | None
    recent_success_count: int
    recent_failure_count: int
    last_duration_ms: int | None


@dataclass(frozen=True, slots=True)
class DatabaseHealth:
    initialized: bool
    last_successful_write_at_utc: datetime | None
    last_error_at_utc: datetime | None
    last_error_category: ErrorCategory | None


@dataclass(frozen=True, slots=True)
class MemoryHealth:
    """Safe state for optional durable text memory only."""

    enabled: bool
    initialized: bool
    schema_version: int | None
    loaded_context_count: int
    last_successful_load_at_utc: datetime | None
    last_successful_write_at_utc: datetime | None
    last_cleanup_at_utc: datetime | None
    last_failure_at_utc: datetime | None
    last_error_category: ErrorCategory | None


@dataclass(frozen=True, slots=True)
class DiscordHealth:
    connected: bool
    ready: bool
    last_ready_at_utc: datetime | None
    last_disconnect_at_utc: datetime | None
    latency_ms: int | None


@dataclass(frozen=True, slots=True)
class SearchHealth:
    """Content-free search readiness and finite activity metadata."""

    enabled: bool
    policy_initialized: bool
    explicit_command_enabled: bool
    image_clue_extraction_enabled: bool
    provider_configured: bool
    fake_provider_active: bool
    last_search_mode: str | None
    last_search_request_at_utc: datetime | None
    last_search_success_at_utc: datetime | None
    last_search_failure_at_utc: datetime | None
    last_error_category: ErrorCategory | None
    active_search_requests: int
    provider_name: str | None = None
    provider_initialized: bool = False
    recent_success_count: int = 0
    recent_failure_count: int = 0


@dataclass(frozen=True, slots=True)
class PageFetchHealth:
    """Finite page-fetch metadata; it never holds URLs, text, or addresses."""

    enabled: bool
    initialized: bool
    active_fetches: int
    last_fetch_at_utc: datetime | None
    last_success_at_utc: datetime | None
    last_failure_at_utc: datetime | None
    last_error_category: ErrorCategory | None
    recent_success_count: int
    recent_failure_count: int
    total_bytes_recent_window: int
    prompt_injection_pages_detected: int
    recent_blocked_url_count: int
    recent_unsupported_content_count: int


@dataclass(frozen=True, slots=True)
class ImageResearchHealth:
    """Finite Phase 17D state; it never retains image or candidate content."""

    enabled: bool
    initialized: bool
    active_requests: int
    last_extraction_at_utc: datetime | None
    last_success_at_utc: datetime | None
    last_failure_at_utc: datetime | None
    last_error_category: ErrorCategory | None
    confirmed_count: int
    ambiguous_count: int
    insufficient_count: int
    conflicting_count: int


@dataclass(frozen=True, slots=True)
class HealthSnapshot:
    application_state: ApplicationState
    live: bool
    ready: bool
    degraded: bool
    reasons: tuple[str, ...]
    uptime_seconds: int
    active_requests: int
    discord_status: DiscordHealth
    database_status: DatabaseHealth
    deepseek_status: ProviderHealth
    qwen_text_status: ProviderHealth
    qwen_status: ProviderHealth
    openai_gpt_status: ProviderHealth
    search_status: SearchHealth
    page_fetch_status: PageFetchHealth
    image_research_status: ImageResearchHealth
    memory_status: MemoryHealth
    rate_limits_enabled: bool
    reservation_subsystem_healthy: bool
    expired_reservations_cleaned_count: int
    generated_at_utc: datetime


@dataclass(frozen=True, slots=True)
class RecentErrorSummary:
    category: ErrorCategory
    count: int
    last_occurred_at_utc: datetime


@dataclass(slots=True)
class _MutableProviderHealth:
    enabled: bool = True
    initialized: bool = False
    model_name: str | None = None
    last_request_at_utc: datetime | None = None
    last_success_at_utc: datetime | None = None
    last_failure_at_utc: datetime | None = None
    last_error_category: ErrorCategory | None = None
    recent_success_count: int = 0
    recent_failure_count: int = 0
    last_duration_ms: int | None = None

    def snapshot(self) -> ProviderHealth:
        return ProviderHealth(
            enabled=self.enabled,
            initialized=self.initialized,
            model_name=self.model_name,
            last_request_at_utc=self.last_request_at_utc,
            last_success_at_utc=self.last_success_at_utc,
            last_failure_at_utc=self.last_failure_at_utc,
            last_error_category=self.last_error_category,
            recent_success_count=self.recent_success_count,
            recent_failure_count=self.recent_failure_count,
            last_duration_ms=self.last_duration_ms,
        )


class HealthRegistry:
    """Keep finite metadata only; neither prompts nor response text can enter it."""

    def __init__(
        self,
        lifecycle: ApplicationLifecycle,
        *,
        recent_error_capacity: int,
        rate_limits_enabled: bool,
        memory_enabled: bool = False,
        openai_gpt_enabled: bool = False,
        qwen_text_enabled: bool = False,
        search_enabled: bool = False,
        search_explicit_command_enabled: bool = False,
        search_image_clue_extraction_enabled: bool = False,
        page_fetch_enabled: bool = False,
        image_research_enabled: bool = False,
    ) -> None:
        if type(recent_error_capacity) is not int or recent_error_capacity <= 0:
            raise ValueError("recent_error_capacity must be a positive integer.")
        self._lifecycle = lifecycle
        self._lock = asyncio.Lock()
        self._discord = DiscordHealth(False, False, None, None, None)
        self._database = DatabaseHealth(False, None, None, None)
        self._memory = MemoryHealth(
            enabled=memory_enabled,
            initialized=not memory_enabled,
            schema_version=None,
            loaded_context_count=0,
            last_successful_load_at_utc=None,
            last_successful_write_at_utc=None,
            last_cleanup_at_utc=None,
            last_failure_at_utc=None,
            last_error_category=None,
        )
        self._providers = {
            "deepseek": _MutableProviderHealth(),
            "qwen_text": _MutableProviderHealth(enabled=qwen_text_enabled),
            "qwen_character": _MutableProviderHealth(),
            "qwen_vision": _MutableProviderHealth(),
            "openai_gpt": _MutableProviderHealth(enabled=openai_gpt_enabled),
        }
        self._search = SearchHealth(
            enabled=search_enabled,
            policy_initialized=not search_enabled,
            explicit_command_enabled=search_explicit_command_enabled,
            image_clue_extraction_enabled=search_image_clue_extraction_enabled,
            provider_configured=False,
            fake_provider_active=False,
            last_search_mode=None,
            last_search_request_at_utc=None,
            last_search_success_at_utc=None,
            last_search_failure_at_utc=None,
            last_error_category=None,
            active_search_requests=0,
        )
        self._page_fetch = PageFetchHealth(
            enabled=page_fetch_enabled,
            initialized=not page_fetch_enabled,
            active_fetches=0,
            last_fetch_at_utc=None,
            last_success_at_utc=None,
            last_failure_at_utc=None,
            last_error_category=None,
            recent_success_count=0,
            recent_failure_count=0,
            total_bytes_recent_window=0,
            prompt_injection_pages_detected=0,
            recent_blocked_url_count=0,
            recent_unsupported_content_count=0,
        )
        self._image_research = ImageResearchHealth(
            enabled=image_research_enabled, initialized=not image_research_enabled,
            active_requests=0, last_extraction_at_utc=None, last_success_at_utc=None,
            last_failure_at_utc=None, last_error_category=None, confirmed_count=0,
            ambiguous_count=0, insufficient_count=0, conflicting_count=0,
        )
        self._rate_limits_enabled = rate_limits_enabled
        self._reservation_subsystem_healthy = True
        self._expired_reservations_cleaned_count = 0
        self._recent_errors: deque[tuple[datetime, ErrorCategory]] = deque(
            maxlen=recent_error_capacity
        )

    async def mark_discord_connected(self, *, latency_ms: int | None = None) -> None:
        async with self._lock:
            self._discord = DiscordHealth(
                True,
                self._discord.ready,
                self._discord.last_ready_at_utc,
                self._discord.last_disconnect_at_utc,
                latency_ms,
            )

    async def mark_discord_ready(self, *, latency_ms: int | None = None) -> None:
        now = _utc_now()
        async with self._lock:
            self._discord = DiscordHealth(True, True, now, self._discord.last_disconnect_at_utc, latency_ms)

    async def mark_discord_disconnected(self) -> None:
        now = _utc_now()
        async with self._lock:
            self._discord = DiscordHealth(False, False, self._discord.last_ready_at_utc, now, None)

    async def mark_database_initialized(self) -> None:
        async with self._lock:
            self._database = DatabaseHealth(True, self._database.last_successful_write_at_utc, None, None)

    async def record_database_write(self) -> None:
        async with self._lock:
            self._database = DatabaseHealth(True, _utc_now(), self._database.last_error_at_utc, self._database.last_error_category)

    async def record_database_error(self, category: ErrorCategory = ErrorCategory.DATABASE) -> None:
        now = _utc_now()
        async with self._lock:
            self._database = DatabaseHealth(self._database.initialized, self._database.last_successful_write_at_utc, now, category)
            self._recent_errors.append((now, category))

    async def mark_memory_initialized(self, schema_version: int) -> None:
        """Mark optional memory ready after migration and an integrity check."""
        if type(schema_version) is not int or schema_version <= 0:
            raise ValueError("schema_version must be a positive integer.")
        async with self._lock:
            memory = self._memory
            self._memory = MemoryHealth(
                enabled=memory.enabled,
                initialized=True,
                schema_version=schema_version,
                loaded_context_count=memory.loaded_context_count,
                last_successful_load_at_utc=memory.last_successful_load_at_utc,
                last_successful_write_at_utc=memory.last_successful_write_at_utc,
                last_cleanup_at_utc=memory.last_cleanup_at_utc,
                last_failure_at_utc=None,
                last_error_category=None,
            )

    async def record_memory_load(self, *, loaded_context_count: int) -> None:
        await self._update_memory_success(
            load=True, write=False, cleanup=False, loaded_context_count=loaded_context_count
        )

    async def record_memory_write(self, *, loaded_context_count: int) -> None:
        await self._update_memory_success(
            load=False, write=True, cleanup=False, loaded_context_count=loaded_context_count
        )

    async def record_memory_cleanup(self) -> None:
        await self._update_memory_success(
            load=False, write=False, cleanup=True, loaded_context_count=None
        )

    async def record_memory_error(
        self, category: ErrorCategory = ErrorCategory.DATABASE
    ) -> None:
        now = _utc_now()
        async with self._lock:
            memory = self._memory
            self._memory = MemoryHealth(
                enabled=memory.enabled,
                initialized=memory.initialized,
                schema_version=memory.schema_version,
                loaded_context_count=memory.loaded_context_count,
                last_successful_load_at_utc=memory.last_successful_load_at_utc,
                last_successful_write_at_utc=memory.last_successful_write_at_utc,
                last_cleanup_at_utc=memory.last_cleanup_at_utc,
                last_failure_at_utc=now,
                last_error_category=category,
            )
            self._recent_errors.append((now, category))

    async def _update_memory_success(
        self,
        *,
        load: bool,
        write: bool,
        cleanup: bool,
        loaded_context_count: int | None,
    ) -> None:
        now = _utc_now()
        async with self._lock:
            memory = self._memory
            self._memory = MemoryHealth(
                enabled=memory.enabled,
                initialized=memory.initialized,
                schema_version=memory.schema_version,
                loaded_context_count=(
                    memory.loaded_context_count
                    if loaded_context_count is None
                    else loaded_context_count
                ),
                last_successful_load_at_utc=(
                    now if load else memory.last_successful_load_at_utc
                ),
                last_successful_write_at_utc=(
                    now if write else memory.last_successful_write_at_utc
                ),
                last_cleanup_at_utc=(now if cleanup else memory.last_cleanup_at_utc),
                last_failure_at_utc=memory.last_failure_at_utc,
                last_error_category=memory.last_error_category,
            )

    async def mark_provider_initialized(self, provider_name: str, model_name: str) -> None:
        async with self._lock:
            provider = self._provider(provider_name)
            provider.initialized = True
            provider.model_name = model_name

    async def mark_search_initialized(
        self, *, provider_configured: bool, fake_provider_active: bool,
        provider_name: str | None = None,
    ) -> None:
        """Mark local policy readiness without contacting a search service."""
        if type(provider_configured) is not bool or type(fake_provider_active) is not bool:
            raise TypeError("search readiness flags must be booleans.")
        async with self._lock:
            status = self._search
            self._search = SearchHealth(
                enabled=status.enabled,
                policy_initialized=True,
                explicit_command_enabled=status.explicit_command_enabled,
                image_clue_extraction_enabled=status.image_clue_extraction_enabled,
                provider_configured=provider_configured,
                fake_provider_active=fake_provider_active,
                last_search_mode=status.last_search_mode,
                last_search_request_at_utc=status.last_search_request_at_utc,
                last_search_success_at_utc=status.last_search_success_at_utc,
                last_search_failure_at_utc=status.last_search_failure_at_utc,
                last_error_category=status.last_error_category,
                active_search_requests=status.active_search_requests,
                provider_name=provider_name,
                provider_initialized=provider_configured,
                recent_success_count=status.recent_success_count,
                recent_failure_count=status.recent_failure_count,
            )

    async def record_search_request(self, mode: str) -> None:
        if mode not in {"none", "auto", "required", "insufficient_evidence"}:
            raise ValueError("mode must be a known search mode.")
        async with self._lock:
            status = self._search
            self._search = replace(
                status,
                last_search_request_at_utc=_utc_now(),
                active_search_requests=status.active_search_requests + 1,
                last_search_mode=mode,
            )

    async def record_search_success(self) -> None:
        async with self._lock:
            status = self._search
            self._search = replace(
                status,
                last_search_success_at_utc=_utc_now(),
                active_search_requests=max(0, status.active_search_requests - 1),
                last_error_category=None,
                recent_success_count=status.recent_success_count + 1,
            )

    async def record_search_failure(self, category: ErrorCategory) -> None:
        async with self._lock:
            status = self._search
            now = _utc_now()
            self._search = replace(
                status,
                last_search_failure_at_utc=now,
                last_error_category=category,
                active_search_requests=max(0, status.active_search_requests - 1),
                recent_failure_count=status.recent_failure_count + 1,
            )
            self._recent_errors.append((now, category))

    async def mark_page_fetch_initialized(self) -> None:
        async with self._lock:
            self._page_fetch = replace(self._page_fetch, initialized=True)

    async def record_page_fetch_started(self, count: int = 1) -> None:
        if type(count) is not int or count <= 0:
            raise ValueError("count must be positive.")
        async with self._lock:
            self._page_fetch = replace(
                self._page_fetch,
                active_fetches=self._page_fetch.active_fetches + count,
            )

    async def record_page_fetch_result(
        self,
        *,
        status: str,
        raw_bytes: int,
        injection_detected: bool = False,
    ) -> None:
        """Record only finite operational counters after one attempted source."""
        if type(raw_bytes) is not int or raw_bytes < 0:
            raise ValueError("raw_bytes must be non-negative.")
        now = _utc_now()
        successful = status == "success"
        blocked = status in {"blocked_url", "redirect_blocked"}
        unsupported = status == "unsupported_content_type"
        async with self._lock:
            page = self._page_fetch
            self._page_fetch = replace(
                page,
                last_fetch_at_utc=now,
                active_fetches=max(0, page.active_fetches - 1),
                last_success_at_utc=(now if successful else page.last_success_at_utc),
                last_failure_at_utc=(None if successful else now),
                # A blocked URL/PDF is an expected safety outcome, not an app error.
                last_error_category=(
                    None if successful or blocked or unsupported else ErrorCategory.PROVIDER_CONNECTION
                ),
                recent_success_count=page.recent_success_count + int(successful),
                recent_failure_count=page.recent_failure_count + int(not successful),
                total_bytes_recent_window=page.total_bytes_recent_window + raw_bytes,
                prompt_injection_pages_detected=(
                    page.prompt_injection_pages_detected + int(injection_detected)
                ),
                recent_blocked_url_count=page.recent_blocked_url_count + int(blocked),
                recent_unsupported_content_count=(
                    page.recent_unsupported_content_count + int(unsupported)
                ),
            )

    async def mark_image_research_initialized(self) -> None:
        async with self._lock:
            self._image_research = replace(self._image_research, initialized=True)

    async def record_image_research_started(self) -> None:
        async with self._lock:
            state = self._image_research
            self._image_research = replace(
                state, active_requests=state.active_requests + 1,
                last_extraction_at_utc=_utc_now(),
            )

    async def record_image_research_result(
        self, *, resolution_status: str, consistency_level: str | None = None
    ) -> None:
        if resolution_status not in {"confirmed", "probable", "ambiguous", "rejected", "insufficient"}:
            raise ValueError("resolution_status is invalid.")
        now = _utc_now()
        async with self._lock:
            state = self._image_research
            self._image_research = replace(
                state, active_requests=max(0, state.active_requests - 1),
                last_success_at_utc=now, last_error_category=None,
                confirmed_count=state.confirmed_count + int(resolution_status == "confirmed"),
                ambiguous_count=state.ambiguous_count + int(resolution_status == "ambiguous"),
                insufficient_count=state.insufficient_count + int(resolution_status == "insufficient"),
                conflicting_count=state.conflicting_count + int(consistency_level == "conflicting"),
            )

    async def record_image_research_failure(
        self, category: ErrorCategory, *, insufficient: bool = False
    ) -> None:
        now = _utc_now()
        async with self._lock:
            state = self._image_research
            # Insufficient evidence is a normal user-visible outcome, not a
            # health failure. Schema/transport failures retain their category.
            self._image_research = replace(
                state, active_requests=max(0, state.active_requests - 1),
                last_failure_at_utc=(None if insufficient else now),
                last_error_category=(None if insufficient else category),
                insufficient_count=state.insufficient_count + int(insufficient),
            )
            if not insufficient:
                self._recent_errors.append((now, category))

    async def record_provider_request(self, provider_name: str) -> None:
        async with self._lock:
            self._provider(provider_name).last_request_at_utc = _utc_now()

    async def record_provider_success(
        self, provider_name: str, *, duration_ms: int | None = None
    ) -> None:
        if duration_ms is not None and (
            type(duration_ms) is not int or duration_ms < 0
        ):
            raise ValueError("duration_ms must be a non-negative integer or None.")
        async with self._lock:
            provider = self._provider(provider_name)
            provider.last_success_at_utc = _utc_now()
            provider.recent_success_count += 1
            provider.last_duration_ms = duration_ms

    async def record_provider_failure(self, provider_name: str, category: ErrorCategory) -> None:
        now = _utc_now()
        async with self._lock:
            provider = self._provider(provider_name)
            provider.last_failure_at_utc = now
            provider.last_error_category = category
            provider.recent_failure_count += 1
            self._recent_errors.append((now, category))

    async def provider_snapshot(self, provider_name: str) -> ProviderHealth:
        """Return one provider identity without widening the legacy admin snapshot."""
        async with self._lock:
            return self._provider(provider_name).snapshot()

    async def record_error(self, category: ErrorCategory) -> None:
        async with self._lock:
            self._recent_errors.append((_utc_now(), category))

    async def record_expired_reservations_cleaned(self, count: int) -> None:
        if type(count) is not int or count < 0:
            raise ValueError("count must be a non-negative integer.")
        async with self._lock:
            self._expired_reservations_cleaned_count += count

    async def recent_errors(self, *, hours: int) -> tuple[RecentErrorSummary, ...]:
        if type(hours) is not int or not 1 <= hours <= 24:
            raise ValueError("hours must be between 1 and 24.")
        cutoff = _utc_now().timestamp() - hours * 3600
        async with self._lock:
            selected = tuple(
                (occurred_at, category)
                for occurred_at, category in self._recent_errors
                if occurred_at.timestamp() >= cutoff
            )
        counts = Counter(category for _, category in selected)
        last_times = {
            category: max(occurred_at for occurred_at, item in selected if item == category)
            for category in counts
        }
        return tuple(
            RecentErrorSummary(category, counts[category], last_times[category])
            for category in sorted(counts, key=lambda item: item.value)
        )

    async def snapshot(self) -> HealthSnapshot:
        """Read in-memory metadata only: no network, database or provider access."""
        state = await self._lifecycle.state()
        active_requests = await self._lifecycle.active_request_count()
        async with self._lock:
            discord = self._discord
            database = self._database
            memory = self._memory
            deepseek = self._providers["deepseek"].snapshot()
            qwen_text = self._providers["qwen_text"].snapshot()
            qwen = self._providers["qwen_vision"].snapshot()
            openai_gpt = self._providers["openai_gpt"].snapshot()
            search = self._search
            page_fetch = self._page_fetch
            image_research = self._image_research
            reservation_healthy = self._reservation_subsystem_healthy
            cleaned_count = self._expired_reservations_cleaned_count
            rate_limits_enabled = self._rate_limits_enabled
        reasons: list[str] = []
        if state is ApplicationState.DRAINING:
            reasons.append("application_draining")
        elif state is ApplicationState.STOPPED:
            reasons.append("application_stopped")
        if not discord.ready:
            reasons.append("discord_not_ready")
        if not database.initialized:
            reasons.append("usage_database_not_initialized")
        if memory.enabled and not memory.initialized:
            reasons.append("memory_database_not_initialized")
        if not deepseek.initialized:
            reasons.append("deepseek_not_initialized")
        if qwen_text.enabled and not qwen_text.initialized:
            reasons.append("qwen_text_not_initialized")
        if not qwen.initialized:
            reasons.append("qwen_not_initialized")
        if openai_gpt.enabled and not openai_gpt.initialized:
            reasons.append("openai_gpt_not_initialized")
        if not reservation_healthy:
            reasons.append("quota_reservation_unhealthy")
        if search.provider_configured and search.last_search_failure_at_utc is not None:
            reasons.append("search_degraded")
        if page_fetch.enabled and page_fetch.last_error_category is not None:
            reasons.append("page_fetch_degraded")
        if image_research.enabled and image_research.last_error_category is not None:
            reasons.append("image_research_degraded")
        ready = (
            state in {ApplicationState.READY, ApplicationState.DEGRADED}
            and discord.ready
            and database.initialized
            and (not memory.enabled or memory.initialized)
            and deepseek.initialized
            and (not qwen_text.enabled or qwen_text.initialized)
            and qwen.initialized
            and (not openai_gpt.enabled or openai_gpt.initialized)
            and reservation_healthy
        )
        degraded = state is ApplicationState.DEGRADED or bool(
            deepseek.last_failure_at_utc
            or (qwen_text.enabled and qwen_text.last_failure_at_utc)
            or qwen.last_failure_at_utc
            or (openai_gpt.enabled and openai_gpt.last_failure_at_utc)
            or memory.last_failure_at_utc
            or (search.provider_configured and search.last_search_failure_at_utc)
            or (page_fetch.enabled and page_fetch.last_error_category is not None)
            or (image_research.enabled and image_research.last_error_category is not None)
        )
        return HealthSnapshot(
            application_state=state,
            live=state is not ApplicationState.STOPPED,
            ready=ready,
            degraded=degraded,
            reasons=tuple(reasons),
            uptime_seconds=max(0, int((_utc_now() - self._lifecycle.started_at_utc).total_seconds())),
            active_requests=active_requests,
            discord_status=discord,
            database_status=database,
            deepseek_status=deepseek,
            qwen_text_status=qwen_text,
            qwen_status=qwen,
            openai_gpt_status=openai_gpt,
            search_status=search,
            page_fetch_status=page_fetch,
            image_research_status=image_research,
            memory_status=memory,
            rate_limits_enabled=rate_limits_enabled,
            reservation_subsystem_healthy=reservation_healthy,
            expired_reservations_cleaned_count=cleaned_count,
            generated_at_utc=_utc_now(),
        )

    def _provider(self, provider_name: str) -> _MutableProviderHealth:
        try:
            return self._providers[provider_name]
        except KeyError as error:
            raise ValueError(f"Unsupported provider name: {provider_name}") from error


def _utc_now() -> datetime:
    return datetime.now(tz=timezone.utc)
