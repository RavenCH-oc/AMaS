"""Repository and service regression tests for the isolated summary ledger."""

import asyncio
import sqlite3
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

from services.config_loader import (
    CostLimitSettings,
    ContextSettings,
    DailyUsageLimitSettings,
    GlobalUsageLimitSettings,
    RateLimitSettings,
    UsagePricingSettings,
    UsageSettings,
)
from services.context_manager import ContextManager, ConversationKey
from services.llm.base import LLMRequest
from services.llm.content import MultimodalMessage, TextContent
from services.llm.base import ConversationMessage
from services.llm.provider_error_classification import ProviderFailureCode
from services.llm.provider_errors import ProviderCallNotAttemptedError
from services.summary_provider_executor import (
    SummaryProviderCallAttemptedError,
    SummaryProviderExecutor,
)
from services.summary_coordinator import SummaryCoordinator
from services.summary_service import SummaryService
from services.token_estimator import ConservativeTokenEstimator
from services.usage.cost_calculator import ProviderPricing
import services.usage.models as usage_models
from services.usage.models import (
    ImageResearchUsageEvent,
    LLMResult,
    ProviderUsage,
    SearchUsageEvent,
    SummaryExecutionContext,
    SummaryUsageEvent,
    SummaryUsageReservation,
    UsageEvent,
)
from services.usage.owner_bypass import UsageAdmissionContext
from services.usage.provider_circuit_breaker import ProviderCircuitBreaker
from services.usage.provider_concurrency import (
    ProviderConcurrencyLimiter,
    ProviderConcurrencyLimits,
)
from services.usage.sqlite_usage_repository import SQLiteUsageRepository
from services.usage.summary_usage import SummaryUsageAccountingService
from services.usage.usage_query_service import UsageQueryService


NOW = datetime(2026, 8, 5, 12, tzinfo=timezone.utc)
DAY = date(2026, 8, 5)


class _UsageGeneration(Enum):
    LEGACY_V4 = 4
    SAFETY_CLASSIFIER_V5 = 5


def _detect_usage_generation() -> _UsageGeneration:
    """Identify the closed Usage generation from source capability alone."""
    capabilities = (
        find_spec("services.usage.safety_classifier_usage") is not None,
        isinstance(getattr(usage_models, "SafetyClassifierUsageEvent", None), type),
        callable(getattr(SQLiteUsageRepository, "insert_safety_classifier_event", None)),
    )
    if capabilities == (False, False, False):
        return _UsageGeneration.LEGACY_V4
    if capabilities == (True, True, True):
        return _UsageGeneration.SAFETY_CLASSIFIER_V5
    raise AssertionError("Unsupported or mixed Usage source capability surface.")


def _assert_usage_schema_matches_generation(
    observed_schema_version: int,
    generation: _UsageGeneration | None = None,
) -> None:
    expected_generation = generation or _detect_usage_generation()
    if observed_schema_version != expected_generation.value:
        raise AssertionError(
            "Usage schema version does not match the detected source generation."
        )


def settings(
    path: Path,
    *,
    user_limit: int = 1_000,
    global_limit: int = 10_000,
    cost_limits: CostLimitSettings | None = None,
    deepseek_pricing: ProviderPricing | None = None,
) -> UsageSettings:
    pricing = UsagePricingSettings(
        "USD",
        deepseek_pricing or ProviderPricing(Decimal("1"), Decimal("2"), None),
        ProviderPricing(Decimal("1"), Decimal("1"), None),
    )
    return UsageSettings(
        database_path=path,
        timezone=ZoneInfo("UTC"),
        retention_days=30,
        rate_limits=RateLimitSettings(True, 10, 10, 10, 10, 2, 2),
        pricing=pricing,
        cost_limits=cost_limits or CostLimitSettings(False, None, None, None),
        daily_limits=DailyUsageLimitSettings(100, user_limit, user_limit),
        global_limits=GlobalUsageLimitSettings(
            None, global_limit, global_limit, None
        ),
    )


def context(
    *, parent: str = "parent-1", index: int = 1, user_id: int = 42,
    owner: bool = False, bypass: bool = False, bypass_cost: bool = False,
    started_at_utc: datetime = NOW,
    operation_type: str = "conversation_summary",
) -> SummaryExecutionContext:
    return SummaryExecutionContext(
        parent_request_id=parent,
        operation_index=index,
        guild_id=7,
        channel_id=8,
        user_id=user_id,
        started_at_utc=started_at_utc,
        admission=UsageAdmissionContext(
            is_owner=owner,
            bypass_user_rate_limits=False,
            bypass_user_daily_limits=False,
            bypass_user_token_limits=bypass,
            bypass_user_cost_limits=bypass_cost,
            bypass_gpt_cooldown=False,
        ),
        operation_type=operation_type,
    )


def result(*, usage_available: bool = True) -> LLMResult:
    usage = ProviderUsage(
        provider_name="deepseek",
        model_name="deepseek-model",
        input_tokens=11 if usage_available else None,
        output_tokens=5 if usage_available else None,
        total_tokens=16 if usage_available else None,
        cached_input_tokens=1 if usage_available else None,
        image_count=0,
        usage_available=usage_available,
    )
    return LLMResult(
        text="summary",
        provider_name="deepseek",
        model_name="deepseek-model",
        usage=usage,
        finish_reason="stop",
        duration_ms=4,
    )


def search_cost_event(*, event_id: str, cost: Decimal, user_id: int = 42) -> SearchUsageEvent:
    return SearchUsageEvent(
        event_id=event_id,
        parent_request_id=f"request-{event_id}",
        occurred_at_utc=NOW,
        local_usage_date=DAY,
        guild_id=7,
        user_id=user_id,
        provider_name="brave",
        operation_type="web_search",
        query_index=1,
        freshness=None,
        result_count=1,
        usable_result_count=1,
        outcome="success",
        duration_ms=1,
        estimated_cost=cost,
        currency="USD",
        error_category=None,
    )


def image_cost_event(*, event_id: str, cost: Decimal, user_id: int = 42) -> ImageResearchUsageEvent:
    return ImageResearchUsageEvent(
        event_id=event_id,
        parent_request_id=f"request-{event_id}",
        occurred_at_utc=NOW,
        local_usage_date=DAY,
        guild_id=7,
        channel_id=8,
        user_id=user_id,
        provider_name="qwen_vision",
        operation_type="visual_evidence_extraction",
        image_count=1,
        visible_text_count=0,
        candidate_count=0,
        query_count=0,
        source_count=0,
        resolution_status=None,
        consistency_level=None,
        evidence_status=None,
        input_tokens=1,
        output_tokens=1,
        cached_input_tokens=None,
        estimated_cost=cost,
        currency="USD",
        outcome="success",
        error_category=None,
        duration_ms=1,
    )


def summary_event(
    execution: SummaryExecutionContext,
    reservation: SummaryUsageReservation,
) -> SummaryUsageEvent:
    """Create only content-free, fully matching success event test data."""
    return SummaryUsageEvent(
        event_id=f"summary-event:{reservation.operation_id}",
        parent_request_id=execution.parent_request_id,
        operation_index=execution.operation_index,
        occurred_at_utc=execution.started_at_utc,
        local_usage_date=execution.started_at_utc.date(),
        guild_id=execution.guild_id,
        channel_id=execution.channel_id,
        user_id=execution.user_id,
        provider_name="deepseek",
        model_name="deepseek-model",
        operation_type=execution.operation_type,
        summarized_message_count=2,
        input_tokens=11,
        output_tokens=5,
        total_tokens=16,
        cached_input_tokens=1,
        estimated_cost=Decimal("0.000021"),
        currency="USD",
        outcome="success",
        error_category=None,
        duration_ms=4,
        usage_is_estimated=False,
        is_owner=reservation.is_owner,
        limit_bypassed=reservation.limit_bypassed,
        bypass_reason=reservation.bypass_reason,
    )


class _SummaryProvider:
    provider_name = "deepseek"
    model_name = "deepseek-model"

    def __init__(self, provider_result: LLMResult | None = None) -> None:
        self.calls = 0
        self._provider_result = provider_result or result()

    async def generate_request(self, _request: LLMRequest) -> LLMResult:
        self.calls += 1
        return self._provider_result


class _SlowSummaryProvider(_SummaryProvider):
    async def generate_request(self, _request: LLMRequest) -> LLMResult:
        self.calls += 1
        await asyncio.sleep(1)
        return result()


class _ImmediateTimeoutSummaryProvider(_SummaryProvider):
    """Force the attempted-provider timeout path without a wall-clock race."""

    async def generate_request(self, _request: LLMRequest) -> LLMResult:
        self.calls += 1
        raise asyncio.TimeoutError


class _SummaryHealth:
    def __init__(self) -> None:
        self.request_count = 0
        self.success_count = 0
        self.failure_count = 0

    async def record_provider_request(self, _provider_name: str) -> None:
        self.request_count += 1

    async def record_provider_success(self, _provider_name: str) -> None:
        self.success_count += 1

    async def record_provider_failure(
        self, _provider_name: str, _error_category: object
    ) -> None:
        self.failure_count += 1


class _FailingSummaryHealth(_SummaryHealth):
    def __init__(self, *failing_methods: str) -> None:
        super().__init__()
        self._failing_methods = frozenset(failing_methods)

    async def record_provider_request(self, provider_name: str) -> None:
        if "provider_request" in self._failing_methods:
            raise RuntimeError("health request unavailable")
        await super().record_provider_request(provider_name)

    async def record_provider_success(self, provider_name: str) -> None:
        if "provider_success" in self._failing_methods:
            raise RuntimeError("health success unavailable")
        await super().record_provider_success(provider_name)

    async def record_provider_failure(
        self, provider_name: str, error_category: object
    ) -> None:
        if "provider_failure" in self._failing_methods:
            raise RuntimeError("health failure unavailable")
        await super().record_provider_failure(provider_name, error_category)

    async def record_database_write(self) -> None:
        if "database_write" in self._failing_methods:
            raise RuntimeError("database write health unavailable")

    async def record_database_error(self, _error_category: object) -> None:
        if "database_error" in self._failing_methods:
            raise RuntimeError("database error health unavailable")


class _FailingCircuit(ProviderCircuitBreaker):
    def __init__(self, *failing_methods: str) -> None:
        super().__init__()
        self._failing_methods = frozenset(failing_methods)

    async def allow_request(self, provider_name: str, **kwargs: object):  # type: ignore[override]
        if "allow" in self._failing_methods:
            raise RuntimeError("circuit admission unavailable")
        return await super().allow_request(provider_name, **kwargs)

    async def record_success(self, provider_name: str):  # type: ignore[override]
        if "success" in self._failing_methods:
            raise RuntimeError("circuit success unavailable")
        return await super().record_success(provider_name)

    async def record_failure(self, provider_name: str, code: object, **kwargs: object):  # type: ignore[override]
        if "failure" in self._failing_methods:
            raise RuntimeError("circuit failure unavailable")
        return await super().record_failure(provider_name, code, **kwargs)  # type: ignore[arg-type]


class _CommitFailingContextManager(ContextManager):
    async def commit_summary(self, *args: object, **kwargs: object) -> bool:
        del args, kwargs
        return False


class SummaryUsageTests(unittest.IsolatedAsyncioTestCase):
    def test_v5_generation_rejects_schema_v4_mismatch(self) -> None:
        with self.assertRaises(AssertionError):
            _assert_usage_schema_matches_generation(
                4,
                _UsageGeneration.SAFETY_CLASSIFIER_V5,
            )

    async def asyncSetUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.path = Path(self._temporary_directory.name) / "usage.sqlite3"
        self.repository = SQLiteUsageRepository(self.path)
        self.settings = settings(self.path)
        self.query = UsageQueryService(
            self.repository,
            timezone=ZoneInfo("UTC"),
            retention_days=30,
            pricing=self.settings.pricing,
            cost_limits=self.settings.cost_limits,
        )
        self.accounting = SummaryUsageAccountingService(
            self.repository, self.settings, self.query
        )

    async def asyncTearDown(self) -> None:
        await self.repository.aclose()
        self._temporary_directory.cleanup()

    async def test_reservation_is_idempotent_and_does_not_consume_chat_request(self) -> None:
        execution = context()
        first = await self.accounting.reserve(
            context=execution,
            estimated_input_tokens=20,
            reserved_output_tokens=30,
            reservation_ttl_seconds=60,
        )
        replay = await self.accounting.reserve(
            context=execution,
            estimated_input_tokens=20,
            reserved_output_tokens=30,
            reservation_ttl_seconds=60,
        )
        self.assertTrue(first.allowed)
        self.assertTrue(replay.allowed)
        self.assertTrue(replay.idempotent)
        assert first.reservation is not None
        self.assertEqual(first.reservation.operation_id, replay.reservation.operation_id)

        settled = await self.accounting.commit_success(
            context=execution,
            reservation=first.reservation,
            result=result(),
            summarized_message_count=4,
        )
        self.assertTrue(settled.committed)
        daily = await self.query.get_daily_summary(DAY)
        self.assertEqual(daily.total_requests, 0)
        self.assertEqual(daily.success_count, 0)
        self.assertEqual(daily.summary_operation_count, 1)
        self.assertEqual(daily.deepseek_requests, 1)
        self.assertEqual(daily.input_tokens, 11)
        self.assertEqual(daily.output_tokens, 5)

    async def test_unavailable_provider_usage_uses_the_conservative_reservation(self) -> None:
        execution = context(parent="parent-estimated")
        admission = await self.accounting.reserve(
            context=execution,
            estimated_input_tokens=31,
            reserved_output_tokens=17,
            reservation_ttl_seconds=60,
        )
        assert admission.reservation is not None
        settled = await self.accounting.commit_success(
            context=execution,
            reservation=admission.reservation,
            result=result(usage_available=False),
            summarized_message_count=2,
        )
        self.assertTrue(settled.committed)
        events = await self.repository.get_summary_events_for_day(DAY)
        self.assertTrue(events[0].usage_is_estimated)
        self.assertEqual(events[0].input_tokens, 31)
        self.assertEqual(events[0].output_tokens, 17)
        self.assertIsNone(events[0].cached_input_tokens)

    async def test_rejects_non_deepseek_or_inconsistent_result_before_pricing(self) -> None:
        execution = context(parent="identity-rejected")
        admission = await self.accounting.reserve(
            context=execution,
            estimated_input_tokens=20,
            reserved_output_tokens=30,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        assert admission.reservation is not None
        bad_result = result()
        object.__setattr__(bad_result.usage, "provider_name", "qwen_vision")

        with self.assertLogs("services.usage.summary_usage", level="CRITICAL"):
            settled = await self.accounting.commit_success(
                context=execution,
                reservation=admission.reservation,
                result=bad_result,
                summarized_message_count=2,
            )

        self.assertFalse(settled.committed)
        self.assertEqual(settled.reason, "provider_identity_mismatch")
        self.assertEqual(await self.repository.get_summary_events_for_day(DAY), ())
        replay = await self.accounting.reserve(
            context=execution,
            estimated_input_tokens=20,
            reserved_output_tokens=30,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        self.assertFalse(replay.allowed)
        self.assertEqual(replay.reason, "reservation_not_reserved")

    async def test_rejects_every_non_deepseek_provider_identity(self) -> None:
        for provider_name in (
            "qwen_vision",
            "openai_gpt",
            "text_search_template",
            "image_research_template",
        ):
            with self.subTest(provider_name=provider_name):
                execution = context(parent=f"identity-{provider_name}")
                admission = await self.accounting.reserve(
                    context=execution,
                    estimated_input_tokens=20,
                    reserved_output_tokens=30,
                    reservation_ttl_seconds=60,
                    reservation_now_utc=NOW,
                )
                assert admission.reservation is not None
                bad_result = result()
                object.__setattr__(bad_result, "provider_name", provider_name)
                object.__setattr__(bad_result.usage, "provider_name", provider_name)
                settled = await self.accounting.commit_success(
                    context=execution,
                    reservation=admission.reservation,
                    result=bad_result,
                    summarized_message_count=2,
                )
                self.assertFalse(settled.committed)
                self.assertEqual(settled.reason, "provider_identity_mismatch")
        self.assertEqual(await self.repository.get_summary_events_for_day(DAY), ())

    async def test_reservation_uses_current_clock_but_event_uses_parent_clock(self) -> None:
        parent_started = NOW - timedelta(days=1, hours=2)
        current_reservation_time = NOW
        execution = context(
            parent="separate-clocks", started_at_utc=parent_started
        )
        admission = await self.accounting.reserve(
            context=execution,
            estimated_input_tokens=20,
            reserved_output_tokens=30,
            reservation_ttl_seconds=120,
            reservation_now_utc=current_reservation_time,
        )
        assert admission.reservation is not None
        self.assertEqual(admission.reservation.created_at_utc, current_reservation_time)
        self.assertEqual(
            admission.reservation.expires_at_utc,
            current_reservation_time + timedelta(seconds=120),
        )
        settled = await self.accounting.commit_success(
            context=execution,
            reservation=admission.reservation,
            result=result(),
            summarized_message_count=2,
        )
        self.assertTrue(settled.committed)
        events = await self.repository.get_summary_events_for_day(parent_started.date())
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].occurred_at_utc, parent_started)

    async def test_reservation_replay_ignores_reservation_clock_in_identity(self) -> None:
        execution = context(parent="clock-idempotency")
        first = await self.accounting.reserve(
            context=execution,
            estimated_input_tokens=20,
            reserved_output_tokens=30,
            reservation_ttl_seconds=120,
            reservation_now_utc=NOW,
        )
        replay = await self.accounting.reserve(
            context=execution,
            estimated_input_tokens=20,
            reserved_output_tokens=30,
            reservation_ttl_seconds=120,
            reservation_now_utc=NOW + timedelta(seconds=30),
        )
        self.assertTrue(first.allowed)
        self.assertTrue(replay.allowed)
        self.assertTrue(replay.idempotent)
        assert first.reservation is not None
        assert replay.reservation is not None
        self.assertEqual(replay.reservation.created_at_utc, first.reservation.created_at_utc)

    async def test_owner_cost_bypasses_only_user_scope_and_is_traced(self) -> None:
        high_price = ProviderPricing(Decimal("1000000"), Decimal("0"), None)
        owner_settings = settings(
            self.path,
            cost_limits=CostLimitSettings(
                True, Decimal("5"), Decimal("5"), Decimal("0")
            ),
            deepseek_pricing=high_price,
        )
        owner_accounting = SummaryUsageAccountingService(
            self.repository,
            owner_settings,
            UsageQueryService(
                self.repository,
                timezone=ZoneInfo("UTC"),
                retention_days=30,
                pricing=owner_settings.pricing,
                cost_limits=owner_settings.cost_limits,
            ),
        )
        admitted = await owner_accounting.reserve(
            context=context(parent="owner-cost", owner=True, bypass_cost=True),
            estimated_input_tokens=1,
            reserved_output_tokens=0,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        self.assertTrue(admitted.allowed)
        assert admitted.reservation is not None
        self.assertTrue(admitted.reservation.limit_bypassed)
        self.assertEqual(admitted.reservation.bypass_reason, "owner_user_scope")

        guild_limited = settings(
            self.path,
            cost_limits=CostLimitSettings(
                True, Decimal("5"), Decimal("0"), Decimal("0")
            ),
            deepseek_pricing=high_price,
        )
        guild_accounting = SummaryUsageAccountingService(
            self.repository,
            guild_limited,
            UsageQueryService(
                self.repository,
                timezone=ZoneInfo("UTC"),
                retention_days=30,
                pricing=guild_limited.pricing,
                cost_limits=guild_limited.cost_limits,
            ),
        )
        denied = await guild_accounting.reserve(
            context=context(parent="owner-guild-cost", owner=True, bypass_cost=True),
            estimated_input_tokens=1,
            reserved_output_tokens=0,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.reason, "guild_daily_cost")

    async def test_atomic_cost_admission_counts_pending_and_released_or_expired_holds(self) -> None:
        high_price = ProviderPricing(Decimal("1000000"), Decimal("0"), None)
        limited_settings = settings(
            self.path,
            cost_limits=CostLimitSettings(
                True, Decimal("1"), Decimal("100"), Decimal("100")
            ),
            deepseek_pricing=high_price,
        )
        limited = SummaryUsageAccountingService(
            self.repository,
            limited_settings,
            UsageQueryService(
                self.repository,
                timezone=ZoneInfo("UTC"),
                retention_days=30,
                pricing=limited_settings.pricing,
                cost_limits=limited_settings.cost_limits,
            ),
        )
        first, second = await asyncio.gather(
            limited.reserve(
                context=context(parent="cost-a", user_id=101),
                estimated_input_tokens=1,
                reserved_output_tokens=0,
                reservation_ttl_seconds=60,
                reservation_now_utc=NOW,
            ),
            limited.reserve(
                context=context(parent="cost-b", user_id=102),
                estimated_input_tokens=1,
                reserved_output_tokens=0,
                reservation_ttl_seconds=60,
                reservation_now_utc=NOW,
            ),
        )
        self.assertEqual(sum(item.allowed for item in (first, second)), 1)
        denied = first if not first.allowed else second
        self.assertEqual(denied.reason, "global_daily_cost")

        allowed = first if first.allowed else second
        assert allowed.reservation is not None
        self.assertTrue(await limited.release(allowed.reservation))
        retry = await limited.reserve(
            context=context(parent="cost-retry", user_id=103),
            estimated_input_tokens=1,
            reserved_output_tokens=0,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        self.assertTrue(retry.allowed)
        assert retry.reservation is not None
        self.assertTrue(await limited.release(retry.reservation))

        expired = await limited.reserve(
            context=context(parent="cost-expired", user_id=104),
            estimated_input_tokens=1,
            reserved_output_tokens=0,
            reservation_ttl_seconds=1,
            reservation_now_utc=NOW - timedelta(minutes=2),
        )
        self.assertTrue(expired.allowed)
        after_expiry = await limited.reserve(
            context=context(parent="cost-after-expiry", user_id=105),
            estimated_input_tokens=1,
            reserved_output_tokens=0,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        self.assertTrue(after_expiry.allowed)

    async def test_search_ledger_cost_blocks_summary_global_admission(self) -> None:
        high_price = ProviderPricing(Decimal("1000000"), Decimal("0"), None)
        cost_settings = settings(
            self.path,
            cost_limits=CostLimitSettings(
                True, Decimal("1"), Decimal("100"), Decimal("100")
            ),
            deepseek_pricing=high_price,
        )
        await self.repository.insert_search_event(
            search_cost_event(event_id="search-cost", cost=Decimal("1"))
        )
        accounting = SummaryUsageAccountingService(
            self.repository,
            cost_settings,
            UsageQueryService(
                self.repository,
                timezone=ZoneInfo("UTC"),
                retention_days=30,
                pricing=cost_settings.pricing,
                cost_limits=cost_settings.cost_limits,
            ),
        )
        denied = await accounting.reserve(
            context=context(parent="search-cost-summary"),
            estimated_input_tokens=1,
            reserved_output_tokens=0,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.reason, "global_daily_cost")

    async def test_cost_admission_counts_a_settled_external_failure_when_cost_is_known(self) -> None:
        """Known billed costs must not disappear merely because an HTTP call failed."""
        high_price = ProviderPricing(Decimal("1000000"), Decimal("0"), None)
        cost_settings = settings(
            self.path,
            cost_limits=CostLimitSettings(
                True, Decimal("1"), Decimal("100"), Decimal("100")
            ),
            deepseek_pricing=high_price,
        )
        failed_search = replace(
            search_cost_event(event_id="billed-search-failure", cost=Decimal("1")),
            outcome="provider_error",
            error_category="provider_5xx",
        )
        await self.repository.insert_search_event(failed_search)
        accounting = SummaryUsageAccountingService(
            self.repository,
            cost_settings,
            UsageQueryService(
                self.repository,
                timezone=ZoneInfo("UTC"),
                retention_days=30,
                pricing=cost_settings.pricing,
                cost_limits=cost_settings.cost_limits,
            ),
        )

        denied = await accounting.reserve(
            context=context(parent="billed-failure-summary"),
            estimated_input_tokens=1,
            reserved_output_tokens=0,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )

        self.assertFalse(denied.allowed)
        self.assertEqual(denied.reason, "global_daily_cost")

    async def test_image_ledger_cost_blocks_guild_limit_for_owner(self) -> None:
        high_price = ProviderPricing(Decimal("1000000"), Decimal("0"), None)
        cost_settings = settings(
            self.path,
            cost_limits=CostLimitSettings(
                True, Decimal("100"), Decimal("1"), Decimal("100")
            ),
            deepseek_pricing=high_price,
        )
        await self.repository.insert_image_research_event(
            image_cost_event(event_id="image-cost", cost=Decimal("1"))
        )
        accounting = SummaryUsageAccountingService(
            self.repository,
            cost_settings,
            UsageQueryService(
                self.repository,
                timezone=ZoneInfo("UTC"),
                retention_days=30,
                pricing=cost_settings.pricing,
                cost_limits=cost_settings.cost_limits,
            ),
        )
        denied = await accounting.reserve(
            context=context(parent="owner-image-cost", owner=True, bypass_cost=True),
            estimated_input_tokens=1,
            reserved_output_tokens=0,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.reason, "guild_daily_cost")

    async def test_failure_releases_hold_and_is_idempotent(self) -> None:
        execution = context(parent="parent-failure")
        admission = await self.accounting.reserve(
            context=execution,
            estimated_input_tokens=21,
            reserved_output_tokens=30,
            reservation_ttl_seconds=60,
        )
        assert admission.reservation is not None
        first = await self.accounting.record_failure_and_release(
            context=execution,
            reservation=admission.reservation,
            model_name="deepseek-model",
            summarized_message_count=2,
            outcome="timeout",
            error_category="timeout",
            duration_ms=10,
        )
        replay = await self.accounting.record_failure_and_release(
            context=execution,
            reservation=admission.reservation,
            model_name="deepseek-model",
            summarized_message_count=2,
            outcome="timeout",
            error_category="timeout",
            duration_ms=10,
        )
        self.assertTrue(first.committed)
        self.assertTrue(replay.committed)
        self.assertTrue(replay.idempotent)
        events = await self.repository.get_summary_events_for_day(DAY)
        self.assertEqual(events[0].outcome, "timeout")
        self.assertIsNone(events[0].input_tokens)

    async def test_relationship_evaluation_is_a_distinct_internal_deepseek_operation(self) -> None:
        execution = context(
            parent="relationship-evaluation-parent",
            index=987654321,
            operation_type="resonance_relationship_evaluation",
        )
        admission = await self.accounting.reserve(
            context=execution,
            estimated_input_tokens=21,
            reserved_output_tokens=96,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        self.assertTrue(admission.allowed)
        assert admission.reservation is not None
        settled = await self.accounting.commit_success(
            context=execution,
            reservation=admission.reservation,
            result=result(),
            summarized_message_count=4,
        )
        replay = await self.accounting.commit_success(
            context=execution,
            reservation=admission.reservation,
            result=result(),
            summarized_message_count=4,
        )
        self.assertTrue(settled.committed)
        self.assertTrue(replay.committed)
        self.assertTrue(replay.idempotent)
        events = await self.repository.get_summary_events_for_day(DAY)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].operation_type, "resonance_relationship_evaluation")
        self.assertEqual(events[0].input_tokens, 11)
        self.assertEqual(events[0].output_tokens, 5)

    async def test_summary_release_requires_full_immutable_reservation_identity(self) -> None:
        execution = context(parent="strict-summary-release")
        admission = await self.accounting.reserve(
            context=execution,
            estimated_input_tokens=21,
            reserved_output_tokens=30,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        assert admission.reservation is not None
        reservation = admission.reservation
        mutations = (
            replace(reservation, user_id=99),
            replace(reservation, estimated_input_tokens=22),
            replace(reservation, is_owner=True),
            replace(reservation, created_at_utc=reservation.created_at_utc + timedelta(seconds=1)),
            replace(reservation, expires_at_utc=reservation.expires_at_utc + timedelta(seconds=1)),
        )

        for mutated in mutations:
            with self.subTest(mutation=mutated):
                decision = await self.repository.release_summary_usage_reservation(
                    mutated
                )
                self.assertFalse(decision.committed)
                self.assertEqual(decision.reason, "reservation_identity_mismatch")
                self.assertEqual(
                    self._summary_reservation_state("strict-summary-release"),
                    "reserved",
                )
                self.assertEqual(await self.repository.get_summary_events_for_day(DAY), ())

        released = await self.repository.release_summary_usage_reservation(reservation)
        replay = await self.repository.release_summary_usage_reservation(reservation)
        self.assertTrue(released.committed)
        self.assertEqual(released.reason, "released")
        self.assertTrue(replay.committed)
        self.assertTrue(replay.idempotent)
        self.assertEqual(replay.reason, "already_released")

    async def test_summary_operation_count_includes_attempted_failures_but_tokens_stay_success_only(self) -> None:
        success_context = context(parent="summary-count-success")
        success_admission = await self.accounting.reserve(
            context=success_context,
            estimated_input_tokens=20,
            reserved_output_tokens=30,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        assert success_admission.reservation is not None
        self.assertTrue(
            (
                await self.accounting.commit_success(
                    context=success_context,
                    reservation=success_admission.reservation,
                    result=result(),
                    summarized_message_count=2,
                )
            ).committed
        )

        timeout_context = context(parent="summary-count-timeout")
        timeout_admission = await self.accounting.reserve(
            context=timeout_context,
            estimated_input_tokens=20,
            reserved_output_tokens=30,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        assert timeout_admission.reservation is not None
        self.assertTrue(
            (
                await self.accounting.record_failure_and_release(
                    context=timeout_context,
                    reservation=timeout_admission.reservation,
                    model_name="deepseek-model",
                    summarized_message_count=2,
                    outcome="timeout",
                    error_category="timeout",
                    duration_ms=1,
                )
            ).committed
        )

        daily = await self.query.get_daily_summary(DAY)
        user = await self.query.get_user_summary(42, DAY, DAY)
        self.assertEqual(daily.summary_operation_count, 2)
        self.assertEqual(user.summary_operation_count, 2)
        self.assertEqual(daily.summary_input_tokens, 11)
        self.assertEqual(daily.summary_output_tokens, 5)
        self.assertEqual(daily.summary_estimated_cost, Decimal("0.000021"))
        self.assertEqual(user.summary_input_tokens, 11)
        self.assertEqual(user.summary_output_tokens, 5)
        self.assertEqual(user.summary_estimated_cost, Decimal("0.000021"))
        self.assertEqual(daily.total_requests, 0)

    async def test_relationship_operations_count_in_overall_deepseek_usage_not_summary_metrics(self) -> None:
        summary_context = context(parent="mixed-summary")
        summary_admission = await self.accounting.reserve(
            context=summary_context,
            estimated_input_tokens=20,
            reserved_output_tokens=30,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        assert summary_admission.reservation is not None
        self.assertTrue(
            (
                await self.accounting.commit_success(
                    context=summary_context,
                    reservation=summary_admission.reservation,
                    result=result(),
                    summarized_message_count=2,
                )
            ).committed
        )

        relationship_context = context(
            parent="mixed-relationship",
            index=2,
            operation_type="resonance_relationship_evaluation",
        )
        relationship_admission = await self.accounting.reserve(
            context=relationship_context,
            estimated_input_tokens=20,
            reserved_output_tokens=30,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        assert relationship_admission.reservation is not None
        settled = await self.accounting.commit_success(
            context=relationship_context,
            reservation=relationship_admission.reservation,
            result=result(),
            summarized_message_count=4,
        )
        self.assertTrue(settled.committed)
        replay = await self.accounting.commit_success(
            context=relationship_context,
            reservation=relationship_admission.reservation,
            result=result(),
            summarized_message_count=4,
        )
        self.assertTrue(replay.committed)
        self.assertTrue(replay.idempotent)

        self.assertTrue(
            await self.repository.insert_event(
                UsageEvent(
                    request_id="mixed-normal-deepseek-chat",
                    occurred_at_utc=NOW,
                    local_usage_date=DAY,
                    guild_id=7,
                    channel_id=8,
                    user_id=42,
                    provider_name="deepseek",
                    model_name="deepseek-model",
                    modality="text",
                    image_count=0,
                    input_tokens=7,
                    output_tokens=3,
                    total_tokens=10,
                    cached_input_tokens=0,
                    estimated_cost=Decimal("0.000013"),
                    currency="USD",
                    outcome="success",
                    error_category=None,
                    duration_ms=1,
                )
            )
        )

        daily = await self.query.get_daily_summary(DAY, provider="deepseek")
        user = await self.query.get_user_summary(42, DAY, DAY)
        for report in (daily, user):
            self.assertEqual(report.input_tokens, 29)
            self.assertEqual(report.output_tokens, 13)
            self.assertEqual(report.estimated_cost, Decimal("0.000055"))
            self.assertEqual(report.summary_operation_count, 1)
            self.assertEqual(report.summary_input_tokens, 11)
            self.assertEqual(report.summary_output_tokens, 5)
            self.assertEqual(report.summary_estimated_cost, Decimal("0.000021"))
        self.assertEqual(daily.deepseek_requests, 3)
        self.assertEqual(daily.total_requests, 1)
        self.assertEqual(user.successful_text_requests, 1)

    async def test_relationship_operations_share_internal_deepseek_cost_admission(self) -> None:
        restricted_settings = settings(
            self.path,
            cost_limits=CostLimitSettings(
                True,
                None,
                None,
                Decimal("0.000022"),
            ),
        )
        restricted_accounting = SummaryUsageAccountingService(
            self.repository,
            restricted_settings,
            self.query,
        )
        first_context = context(
            parent="relationship-cost-first",
            operation_type="resonance_relationship_evaluation",
        )
        first = await restricted_accounting.reserve(
            context=first_context,
            estimated_input_tokens=11,
            reserved_output_tokens=5,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        self.assertTrue(first.allowed)
        assert first.reservation is not None
        self.assertTrue(
            (
                await restricted_accounting.commit_success(
                    context=first_context,
                    reservation=first.reservation,
                    result=result(),
                    summarized_message_count=4,
                )
            ).committed
        )
        denied = await restricted_accounting.reserve(
            context=context(
                parent="relationship-cost-second",
                index=2,
                operation_type="resonance_relationship_evaluation",
            ),
            estimated_input_tokens=1,
            reserved_output_tokens=1,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.reason, "user_daily_cost")

    async def test_success_settlement_reconciles_ambiguous_post_commit_exception(self) -> None:
        execution = context(parent="success-reconcile")
        admission = await self.accounting.reserve(
            context=execution,
            estimated_input_tokens=20,
            reserved_output_tokens=30,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        assert admission.reservation is not None
        original_commit = self.repository.commit_summary_usage_reservation

        async def commit_then_raise(*args: object, **kwargs: object):
            decision = await original_commit(*args, **kwargs)  # type: ignore[arg-type]
            self.assertTrue(decision.committed)
            raise RuntimeError("transport lost after commit")

        with patch.object(
            self.repository,
            "commit_summary_usage_reservation",
            side_effect=commit_then_raise,
        ):
            settled = await self.accounting.commit_success(
                context=execution,
                reservation=admission.reservation,
                result=result(),
                summarized_message_count=2,
            )
        self.assertTrue(settled.committed)
        self.assertTrue(settled.idempotent)
        state = await self.repository.get_summary_operation_state(
            admission.reservation.operation_id
        )
        assert state is not None
        self.assertEqual(state.state, "committed")
        self.assertEqual(len(await self.repository.get_summary_events_for_day(DAY)), 1)

    async def test_settlement_rejects_a_supplied_reservation_with_mutated_identity(self) -> None:
        execution = context(parent="mismatched-supplied-reservation")
        admission = await self.accounting.reserve(
            context=execution,
            estimated_input_tokens=20,
            reserved_output_tokens=30,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        assert admission.reservation is not None
        decision = await self.repository.commit_summary_usage_reservation(
            replace(admission.reservation, estimated_input_tokens=21),
            summary_event(execution, admission.reservation),
        )

        self.assertFalse(decision.committed)
        self.assertEqual(decision.reason, "reservation_identity_mismatch")
        state = await self.repository.get_summary_operation_state(
            admission.reservation.operation_id
        )
        assert state is not None
        self.assertEqual(state.state, "reserved")
        self.assertEqual(await self.repository.get_summary_events_for_day(DAY), ())

    async def test_unsettled_success_failure_releases_hold_without_context_ledger_success(self) -> None:
        execution = context(parent="success-unsettled")
        admission = await self.accounting.reserve(
            context=execution,
            estimated_input_tokens=20,
            reserved_output_tokens=30,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        assert admission.reservation is not None
        with patch.object(
            self.repository,
            "commit_summary_usage_reservation",
            side_effect=RuntimeError("transaction failed"),
        ):
            settled = await self.accounting.commit_success(
                context=execution,
                reservation=admission.reservation,
                result=result(),
                summarized_message_count=2,
            )
        self.assertFalse(settled.committed)
        state = await self.repository.get_summary_operation_state(
            admission.reservation.operation_id
        )
        assert state is not None
        self.assertEqual(state.state, "released")
        self.assertEqual(await self.repository.get_summary_events_for_day(DAY), ())

    async def test_failure_settlement_reconciles_ambiguous_post_commit_exception(self) -> None:
        execution = context(parent="failure-reconcile")
        admission = await self.accounting.reserve(
            context=execution,
            estimated_input_tokens=20,
            reserved_output_tokens=30,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        assert admission.reservation is not None
        original_record = self.repository.record_summary_failure_and_release

        async def record_then_raise(*args: object, **kwargs: object):
            decision = await original_record(*args, **kwargs)  # type: ignore[arg-type]
            self.assertTrue(decision.committed)
            raise RuntimeError("transport lost after failure commit")

        with patch.object(
            self.repository,
            "record_summary_failure_and_release",
            side_effect=record_then_raise,
        ):
            settled = await self.accounting.record_failure_and_release(
                context=execution,
                reservation=admission.reservation,
                model_name="deepseek-model",
                summarized_message_count=2,
                outcome="timeout",
                error_category="timeout",
                duration_ms=1,
            )
        self.assertTrue(settled.committed)
        self.assertTrue(settled.idempotent)
        state = await self.repository.get_summary_operation_state(
            admission.reservation.operation_id
        )
        assert state is not None
        self.assertEqual(state.state, "released")
        events = await self.repository.get_summary_events_for_day(DAY)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].outcome, "timeout")

    async def test_user_limit_denial_prevents_summary_provider_admission(self) -> None:
        limited = SummaryUsageAccountingService(
            self.repository,
            settings(self.path, user_limit=20),
            self.query,
        )
        denial = await limited.reserve(
            context=context(parent="parent-denied"),
            estimated_input_tokens=21,
            reserved_output_tokens=1,
            reservation_ttl_seconds=60,
        )
        self.assertFalse(denial.allowed)
        self.assertEqual(denial.reason, "user_daily_input_token_quota")
        self.assertEqual(await self.repository.get_summary_events_for_day(DAY), ())

    async def test_owner_bypasses_user_but_not_global_deepseek_limits(self) -> None:
        owner = context(parent="owner", owner=True, bypass=True)
        limited = SummaryUsageAccountingService(
            self.repository,
            settings(self.path, user_limit=1, global_limit=20),
            self.query,
        )
        denied = await limited.reserve(
            context=owner,
            estimated_input_tokens=21,
            reserved_output_tokens=0,
            reservation_ttl_seconds=60,
        )
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.reason, "global_daily_deepseek_input_tokens")

    async def test_concurrent_summary_admissions_do_not_oversell_global_deepseek_capacity(self) -> None:
        limited = SummaryUsageAccountingService(
            self.repository,
            settings(self.path, user_limit=100, global_limit=30),
            self.query,
        )

        first, second = await asyncio.gather(
            limited.reserve(
                context=context(parent="concurrent-a", user_id=101),
                estimated_input_tokens=20,
                reserved_output_tokens=0,
                reservation_ttl_seconds=60,
            ),
            limited.reserve(
                context=context(parent="concurrent-b", user_id=102),
                estimated_input_tokens=20,
                reserved_output_tokens=0,
                reservation_ttl_seconds=60,
            ),
        )

        self.assertEqual(sum(item.allowed for item in (first, second)), 1)
        denied = first if not first.allowed else second
        self.assertEqual(denied.reason, "global_daily_deepseek_input_tokens")

    async def test_open_summary_provider_circuit_prevents_an_outbound_call(self) -> None:
        provider = _SummaryProvider()
        circuit = ProviderCircuitBreaker()
        await circuit.record_failure("deepseek", ProviderFailureCode.QUOTA_EXHAUSTED)
        executor = SummaryProviderExecutor(
            provider,  # type: ignore[arg-type]
            concurrency_limiter=ProviderConcurrencyLimiter(
                ProviderConcurrencyLimits(1, 1)
            ),
            circuit_breaker=circuit,
            health_registry=_SummaryHealth(),  # type: ignore[arg-type]
            timeout_seconds=5,
        )
        request = LLMRequest("system", (), MultimodalMessage(
            role="user",
            parts=(TextContent("source"),),
        ))

        with self.assertRaises(ProviderCallNotAttemptedError):
            await executor.generate(request)

        self.assertEqual(provider.calls, 0)

    async def test_open_circuit_releases_summary_hold_without_an_event(self) -> None:
        provider = _SummaryProvider()
        circuit = ProviderCircuitBreaker()
        await circuit.record_failure("deepseek", ProviderFailureCode.QUOTA_EXHAUSTED)
        outcome = await self._run_summary_lifecycle(
            provider,
            SummaryProviderExecutor(
                provider,  # type: ignore[arg-type]
                concurrency_limiter=ProviderConcurrencyLimiter(
                    ProviderConcurrencyLimits(1, 1)
                ),
                circuit_breaker=circuit,
                health_registry=_SummaryHealth(),  # type: ignore[arg-type]
                timeout_seconds=0.01,
            ),
            parent_request_id="open-circuit-lifecycle",
        )
        self.assertFalse(outcome.attempted)
        self.assertEqual(provider.calls, 0)
        self.assertEqual(await self.repository.get_summary_events_for_day(DAY), ())
        self.assertEqual(
            self._summary_reservation_state("open-circuit-lifecycle"), "released"
        )

    async def test_pre_provider_health_failure_releases_hold_without_provider_attempt(self) -> None:
        """Request-observation telemetry is best effort, not provider admission."""
        provider = _SummaryProvider()
        outcome = await self._run_summary_lifecycle(
            provider,
            SummaryProviderExecutor(
                provider,  # type: ignore[arg-type]
                concurrency_limiter=ProviderConcurrencyLimiter(
                    ProviderConcurrencyLimits(1, 1)
                ),
                circuit_breaker=ProviderCircuitBreaker(),
                health_registry=_FailingSummaryHealth("provider_request"),  # type: ignore[arg-type]
                timeout_seconds=1,
            ),
            parent_request_id="pre-provider-health",
        )
        self.assertTrue(outcome.attempted)
        self.assertTrue(outcome.committed)
        self.assertEqual(provider.calls, 1)
        events = await self.repository.get_summary_events_for_day(DAY)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].outcome, "success")
        self.assertEqual(
            self._summary_reservation_state("pre-provider-health"), "committed"
        )

    async def test_post_result_conversion_failure_commits_usage_without_context_mutation(self) -> None:
        provider = _SummaryProvider()
        manager = ContextManager(max_messages=20)
        key = ConversationKey(7, 8, 42)
        await manager.append_exchange(
            key, ConversationMessage("user", "old"), ConversationMessage("assistant", "old")
        )
        await manager.append_exchange(
            key, ConversationMessage("user", "latest"), ConversationMessage("assistant", "latest")
        )
        coordinator = SummaryCoordinator(
            manager,
            SummaryService(
                provider,  # type: ignore[arg-type]
                ConservativeTokenEstimator(),
                10,
                generate_request=SummaryProviderExecutor(
                    provider,  # type: ignore[arg-type]
                    concurrency_limiter=ProviderConcurrencyLimiter(
                        ProviderConcurrencyLimits(1, 1)
                    ),
                    circuit_breaker=ProviderCircuitBreaker(),
                    health_registry=_SummaryHealth(),  # type: ignore[arg-type]
                    timeout_seconds=1,
                ).generate,
            ),
            ConservativeTokenEstimator(),
            ContextSettings(20, 1000, 100, 100, 1, 10, 4),
            summary_usage_accounting=self.accounting,
        )
        before = await manager.get_messages(key)
        with patch(
            "services.summary_service.ConversationSummary",
            side_effect=ValueError("invalid summary fixture"),
        ):
            outcome = await coordinator.maybe_summarize(
                key,
                execution_context=context(parent="post-result-conversion"),
            )

        self.assertTrue(outcome.attempted)
        self.assertFalse(outcome.committed)
        self.assertEqual(provider.calls, 1)
        self.assertEqual(await manager.get_messages(key), before)
        self.assertIsNone(await manager.get_summary(key))
        events = await self.repository.get_summary_events_for_day(DAY)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].outcome, "success")
        self.assertEqual(events[0].input_tokens, 11)
        self.assertEqual(
            self._summary_reservation_state("post-result-conversion"), "committed"
        )

    async def test_invalid_provider_result_is_an_attempted_failure(self) -> None:
        provider = _SummaryProvider()  # type: ignore[assignment]
        provider._provider_result = object()  # type: ignore[assignment]
        outcome = await self._run_summary_lifecycle(
            provider,
            SummaryProviderExecutor(
                provider,  # type: ignore[arg-type]
                concurrency_limiter=ProviderConcurrencyLimiter(
                    ProviderConcurrencyLimits(1, 1)
                ),
                circuit_breaker=ProviderCircuitBreaker(),
                health_registry=_SummaryHealth(),  # type: ignore[arg-type]
                timeout_seconds=1,
            ),
            parent_request_id="invalid-provider-result",
        )

        self.assertTrue(outcome.attempted)
        self.assertFalse(outcome.committed)
        self.assertEqual(provider.calls, 1)
        events = await self.repository.get_summary_events_for_day(DAY)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].outcome, "provider_error")
        self.assertEqual(events[0].error_category, "invalid_provider_result")
        self.assertEqual(
            self._summary_reservation_state("invalid-provider-result"), "released"
        )

    async def test_pre_provider_circuit_failure_releases_hold_without_provider_attempt(self) -> None:
        provider = _SummaryProvider()
        outcome = await self._run_summary_lifecycle(
            provider,
            SummaryProviderExecutor(
                provider,  # type: ignore[arg-type]
                concurrency_limiter=ProviderConcurrencyLimiter(
                    ProviderConcurrencyLimits(1, 1)
                ),
                circuit_breaker=_FailingCircuit("allow"),
                health_registry=_SummaryHealth(),  # type: ignore[arg-type]
                timeout_seconds=1,
            ),
            parent_request_id="pre-provider-circuit",
        )
        self.assertFalse(outcome.attempted)
        self.assertEqual(provider.calls, 0)
        self.assertEqual(await self.repository.get_summary_events_for_day(DAY), ())
        self.assertEqual(
            self._summary_reservation_state("pre-provider-circuit"), "released"
        )

    async def test_local_request_construction_failure_releases_hold_without_event(self) -> None:
        provider = _SummaryProvider()
        with patch("services.summary_service.LLMRequest", side_effect=ValueError("invalid")):
            outcome = await self._run_summary_lifecycle(
                provider,
                SummaryProviderExecutor(
                    provider,  # type: ignore[arg-type]
                    concurrency_limiter=ProviderConcurrencyLimiter(
                        ProviderConcurrencyLimits(1, 1)
                    ),
                    circuit_breaker=ProviderCircuitBreaker(),
                    health_registry=_SummaryHealth(),  # type: ignore[arg-type]
                    timeout_seconds=1,
                ),
                parent_request_id="summary-request-construction",
            )
        self.assertFalse(outcome.attempted)
        self.assertEqual(provider.calls, 0)
        self.assertEqual(await self.repository.get_summary_events_for_day(DAY), ())
        self.assertEqual(
            self._summary_reservation_state("summary-request-construction"),
            "released",
        )

    async def test_success_observability_failure_does_not_discard_result_or_context(self) -> None:
        provider = _SummaryProvider()
        outcome = await self._run_summary_lifecycle(
            provider,
            SummaryProviderExecutor(
                provider,  # type: ignore[arg-type]
                concurrency_limiter=ProviderConcurrencyLimiter(
                    ProviderConcurrencyLimits(1, 1)
                ),
                circuit_breaker=_FailingCircuit("success"),
                health_registry=_FailingSummaryHealth("provider_success"),  # type: ignore[arg-type]
                timeout_seconds=1,
            ),
            parent_request_id="success-observability",
        )
        self.assertTrue(outcome.committed)
        self.assertEqual(provider.calls, 1)
        events = await self.repository.get_summary_events_for_day(DAY)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].input_tokens, 11)
        self.assertEqual(events[0].estimated_cost, Decimal("0.000021"))
        self.assertEqual(
            self._summary_reservation_state("success-observability"), "committed"
        )

    async def test_database_health_failure_does_not_change_committed_settlement(self) -> None:
        accounting = SummaryUsageAccountingService(
            self.repository,
            self.settings,
            self.query,
            health_registry=_FailingSummaryHealth("database_write"),  # type: ignore[arg-type]
        )
        execution = context(parent="database-health-observability")
        admission = await accounting.reserve(
            context=execution,
            estimated_input_tokens=20,
            reserved_output_tokens=30,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        assert admission.reservation is not None
        settled = await accounting.commit_success(
            context=execution,
            reservation=admission.reservation,
            result=result(),
            summarized_message_count=2,
        )
        self.assertTrue(settled.committed)
        self.assertEqual(len(await self.repository.get_summary_events_for_day(DAY)), 1)
        self.assertEqual(
            self._summary_reservation_state("database-health-observability"),
            "committed",
        )

    async def test_database_error_observability_failure_does_not_hide_release_path(self) -> None:
        accounting = SummaryUsageAccountingService(
            self.repository,
            self.settings,
            self.query,
            health_registry=_FailingSummaryHealth("database_error"),  # type: ignore[arg-type]
        )
        execution = context(parent="database-error-observability")
        admission = await accounting.reserve(
            context=execution,
            estimated_input_tokens=20,
            reserved_output_tokens=30,
            reservation_ttl_seconds=60,
            reservation_now_utc=NOW,
        )
        assert admission.reservation is not None

        with patch.object(
            self.repository,
            "commit_summary_usage_reservation",
            side_effect=RuntimeError("simulated repository failure"),
        ):
            decision = await accounting.commit_success(
                context=execution,
                reservation=admission.reservation,
                result=result(),
                summarized_message_count=2,
            )

        self.assertFalse(decision.committed)
        self.assertEqual(
            self._summary_reservation_state("database-error-observability"),
            "released",
        )
        self.assertEqual(await self.repository.get_summary_events_for_day(DAY), ())

    async def test_queue_timeout_is_not_recorded_as_an_attempted_summary_call(self) -> None:
        provider = _SummaryProvider()
        limiter = ProviderConcurrencyLimiter(ProviderConcurrencyLimits(1, 1))
        await limiter._semaphores["deepseek"].acquire()  # type: ignore[attr-defined]
        circuit = ProviderCircuitBreaker()
        health = _SummaryHealth()
        executor = SummaryProviderExecutor(
            provider,  # type: ignore[arg-type]
            concurrency_limiter=limiter,
            circuit_breaker=circuit,
            health_registry=health,  # type: ignore[arg-type]
            timeout_seconds=0.01,
        )
        request = LLMRequest("system", (), MultimodalMessage(
            role="user", parts=(TextContent("source"),),
        ))
        try:
            with self.assertRaises(ProviderCallNotAttemptedError):
                await executor.generate(request)
        finally:
            limiter._semaphores["deepseek"].release()  # type: ignore[attr-defined]
        self.assertEqual(provider.calls, 0)
        self.assertEqual(health.request_count, 1)
        self.assertEqual(health.failure_count, 1)
        self.assertEqual((await circuit.snapshot("deepseek")).reason, ProviderFailureCode.TIMEOUT)

    async def test_queue_timeout_releases_hold_without_summary_event(self) -> None:
        provider = _SummaryProvider()
        limiter = ProviderConcurrencyLimiter(ProviderConcurrencyLimits(1, 1))
        await limiter._semaphores["deepseek"].acquire()  # type: ignore[attr-defined]
        try:
            outcome = await self._run_summary_lifecycle(
                provider,
                SummaryProviderExecutor(
                    provider,  # type: ignore[arg-type]
                    concurrency_limiter=limiter,
                    circuit_breaker=ProviderCircuitBreaker(),
                    health_registry=_SummaryHealth(),  # type: ignore[arg-type]
                    timeout_seconds=0.01,
                ),
                parent_request_id="queue-timeout-lifecycle",
            )
        finally:
            limiter._semaphores["deepseek"].release()  # type: ignore[attr-defined]
        self.assertFalse(outcome.attempted)
        self.assertEqual(provider.calls, 0)
        self.assertEqual(await self.repository.get_summary_events_for_day(DAY), ())
        self.assertEqual(
            self._summary_reservation_state("queue-timeout-lifecycle"), "released"
        )

    async def test_actual_provider_timeout_is_an_attempted_failure(self) -> None:
        provider = _SlowSummaryProvider()
        circuit = ProviderCircuitBreaker()
        health = _SummaryHealth()
        executor = SummaryProviderExecutor(
            provider,  # type: ignore[arg-type]
            concurrency_limiter=ProviderConcurrencyLimiter(
                ProviderConcurrencyLimits(1, 1)
            ),
            circuit_breaker=circuit,
            health_registry=health,  # type: ignore[arg-type]
            timeout_seconds=0.01,
        )
        request = LLMRequest("system", (), MultimodalMessage(
            role="user", parts=(TextContent("source"),),
        ))
        with self.assertRaises(SummaryProviderCallAttemptedError) as raised:
            await executor.generate(request)
        self.assertEqual(provider.calls, 1)
        self.assertEqual(raised.exception.outcome, "timeout")
        self.assertEqual(raised.exception.error_category, "timeout")
        self.assertEqual(health.request_count, 1)
        self.assertEqual(health.failure_count, 1)
        self.assertEqual((await circuit.snapshot("deepseek")).reason, ProviderFailureCode.TIMEOUT)

    async def test_provider_timeout_records_timeout_event_and_releases_hold(self) -> None:
        provider = _SlowSummaryProvider()
        outcome = await self._run_summary_lifecycle(
            provider,
            SummaryProviderExecutor(
                provider,  # type: ignore[arg-type]
                concurrency_limiter=ProviderConcurrencyLimiter(
                    ProviderConcurrencyLimits(1, 1)
                ),
                circuit_breaker=ProviderCircuitBreaker(),
                health_registry=_SummaryHealth(),  # type: ignore[arg-type]
                timeout_seconds=0.01,
            ),
            parent_request_id="provider-timeout-lifecycle",
        )
        self.assertTrue(outcome.attempted)
        self.assertEqual(provider.calls, 1)
        events = await self.repository.get_summary_events_for_day(DAY)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].outcome, "timeout")
        self.assertEqual(
            self._summary_reservation_state("provider-timeout-lifecycle"), "released"
        )

    async def test_failure_observability_errors_preserve_attempted_timeout_event(self) -> None:
        provider = _ImmediateTimeoutSummaryProvider()
        outcome = await self._run_summary_lifecycle(
            provider,
            SummaryProviderExecutor(
                provider,  # type: ignore[arg-type]
                concurrency_limiter=ProviderConcurrencyLimiter(
                    ProviderConcurrencyLimits(1, 1)
                ),
                circuit_breaker=_FailingCircuit("failure"),
                health_registry=_FailingSummaryHealth("provider_failure"),  # type: ignore[arg-type]
                timeout_seconds=1,
            ),
            parent_request_id="timeout-observability-failure",
        )
        self.assertTrue(outcome.attempted)
        self.assertEqual(provider.calls, 1)
        events = await self.repository.get_summary_events_for_day(DAY)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].outcome, "timeout")
        self.assertEqual(events[0].error_category, "timeout")
        self.assertEqual(
            self._summary_reservation_state("timeout-observability-failure"),
            "released",
        )

    async def test_coordinator_reserves_prepared_output_cap_not_final_chat_cap(self) -> None:
        manager = ContextManager(max_messages=20)
        key = ConversationKey(7, 8, 42)
        await manager.append_exchange(
            key, ConversationMessage("user", "old"), ConversationMessage("assistant", "old")
        )
        await manager.append_exchange(
            key, ConversationMessage("user", "latest"), ConversationMessage("assistant", "latest")
        )
        provider = _SummaryProvider(result(usage_available=False))
        # The coordinator config deliberately differs from the prepared
        # service cap; admission must follow the actual provider request.
        coordinator_settings = ContextSettings(20, 1000, 1200, 100, 1, 50, 4)
        coordinator = SummaryCoordinator(
            manager,
            SummaryService(
                provider,  # type: ignore[arg-type]
                ConservativeTokenEstimator(),
                1000,
                generate_request=provider.generate_request,
            ),
            ConservativeTokenEstimator(),
            coordinator_settings,
            summary_usage_accounting=self.accounting,
        )

        outcome = await coordinator.maybe_summarize(
            key, execution_context=context(parent="prepared-output-cap")
        )

        self.assertTrue(outcome.committed)
        events = await self.repository.get_summary_events_for_day(DAY)
        self.assertEqual(events[0].output_tokens, 1000)

    async def test_identity_rejection_does_not_commit_summary_context(self) -> None:
        malformed = result()
        object.__setattr__(malformed, "provider_name", "qwen_vision")
        object.__setattr__(malformed.usage, "provider_name", "qwen_vision")
        provider = _SummaryProvider(malformed)
        outcome = await self._run_summary_lifecycle(
            provider,
            SummaryProviderExecutor(
                provider,  # type: ignore[arg-type]
                concurrency_limiter=ProviderConcurrencyLimiter(
                    ProviderConcurrencyLimits(1, 1)
                ),
                circuit_breaker=ProviderCircuitBreaker(),
                health_registry=_SummaryHealth(),  # type: ignore[arg-type]
                timeout_seconds=1,
            ),
            parent_request_id="identity-no-context-commit",
        )
        self.assertTrue(outcome.attempted)
        self.assertFalse(outcome.committed)
        self.assertEqual(await self.repository.get_summary_events_for_day(DAY), ())
        self.assertEqual(
            self._summary_reservation_state("identity-no-context-commit"), "released"
        )

    async def test_committed_summary_operation_replay_does_not_call_provider_twice(self) -> None:
        manager = _CommitFailingContextManager(max_messages=20)
        key = ConversationKey(7, 8, 42)
        await manager.append_exchange(
            key,
            ConversationMessage("user", "old user"),
            ConversationMessage("assistant", "old answer"),
        )
        await manager.append_exchange(
            key,
            ConversationMessage("user", "latest user"),
            ConversationMessage("assistant", "latest answer"),
        )
        provider = _SummaryProvider()
        executor = SummaryProviderExecutor(
            provider,  # type: ignore[arg-type]
            concurrency_limiter=ProviderConcurrencyLimiter(
                ProviderConcurrencyLimits(1, 1)
            ),
            circuit_breaker=ProviderCircuitBreaker(),
            health_registry=_SummaryHealth(),  # type: ignore[arg-type]
            timeout_seconds=5,
        )
        summary_settings = ContextSettings(20, 1000, 100, 100, 1, 8, 4)
        coordinator = SummaryCoordinator(
            manager,
            SummaryService(
                provider,  # type: ignore[arg-type]
                ConservativeTokenEstimator(),
                summary_settings.summary_target_tokens,
                generate_request=executor.generate,
            ),
            ConservativeTokenEstimator(),
            summary_settings,
            summary_usage_accounting=self.accounting,
        )
        execution = context(parent="committed-replay")

        first = await coordinator.maybe_summarize(
            key, execution_context=execution
        )
        replay = await coordinator.maybe_summarize(
            key, execution_context=execution
        )

        self.assertTrue(first.attempted)
        self.assertFalse(first.committed)
        self.assertFalse(replay.attempted)
        self.assertEqual(provider.calls, 1)
        events = await self.repository.get_summary_events_for_day(DAY)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].outcome, "success")

    async def test_schema_v3_migrates_to_v4_without_losing_existing_usage_rows(self) -> None:
        legacy_path = Path(self._temporary_directory.name) / "legacy.sqlite3"
        # ``sqlite3.Connection`` commits on context-manager exit but does not
        # close the handle.  Close explicitly so Windows can remove this
        # fixture database during async teardown.
        with closing(sqlite3.connect(legacy_path)) as connection:
            connection.execute("CREATE TABLE schema_version (version INTEGER NOT NULL)")
            connection.execute("INSERT INTO schema_version VALUES (3)")
            connection.execute(
                """CREATE TABLE usage_events (
                request_id TEXT PRIMARY KEY, occurred_at_utc TEXT NOT NULL,
                local_usage_date TEXT NOT NULL, guild_id INTEGER, channel_id INTEGER,
                user_id INTEGER NOT NULL, provider_name TEXT NOT NULL, model_name TEXT NOT NULL,
                modality TEXT NOT NULL, image_count INTEGER NOT NULL, input_tokens INTEGER,
                output_tokens INTEGER, total_tokens INTEGER, cached_input_tokens INTEGER,
                estimated_cost TEXT, currency TEXT NOT NULL, outcome TEXT NOT NULL,
                error_category TEXT, duration_ms INTEGER, usage_is_estimated INTEGER NOT NULL DEFAULT 0,
                is_owner INTEGER NOT NULL DEFAULT 0, limit_bypassed INTEGER NOT NULL DEFAULT 0,
                bypass_reason TEXT
                )"""
            )
            connection.execute(
                "INSERT INTO usage_events VALUES "
                "('legacy', '2026-08-05T12:00:00+00:00', '2026-08-05', NULL, NULL, "
                "1, 'deepseek', 'model', 'text', 0, 1, 1, 2, 0, NULL, 'USD', "
                "'success', NULL, 1, 0, 0, 0, NULL)"
            )
            connection.commit()
        legacy = SQLiteUsageRepository(legacy_path)
        await legacy.initialize()
        _assert_usage_schema_matches_generation(await legacy.schema_version())
        if _detect_usage_generation() is _UsageGeneration.SAFETY_CLASSIFIER_V5:
            with closing(sqlite3.connect(legacy_path)) as connection:
                row = connection.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'table' AND name = 'safety_classifier_usage_events'"
                ).fetchone()
            self.assertIsNotNone(row)
        self.assertEqual(len(await legacy.get_events_for_day(DAY)), 1)
        self.assertEqual(await legacy.get_summary_events_for_day(DAY), ())
        await legacy.initialize()
        await legacy.aclose()
        # SQLite may retain a worker-thread file handle for one loop turn on
        # Windows.  Yield before TemporaryDirectory removes the legacy DB.
        await asyncio.sleep(0)

    async def _run_summary_lifecycle(
        self,
        provider: _SummaryProvider,
        executor: SummaryProviderExecutor,
        *,
        parent_request_id: str,
    ) -> object:
        manager = ContextManager(max_messages=20)
        key = ConversationKey(7, 8, 42)
        await manager.append_exchange(
            key, ConversationMessage("user", "old"), ConversationMessage("assistant", "old")
        )
        await manager.append_exchange(
            key, ConversationMessage("user", "latest"), ConversationMessage("assistant", "latest")
        )
        summary_settings = ContextSettings(20, 1000, 100, 100, 1, 10, 4)
        coordinator = SummaryCoordinator(
            manager,
            SummaryService(
                provider,  # type: ignore[arg-type]
                ConservativeTokenEstimator(),
                summary_settings.summary_target_tokens,
                generate_request=executor.generate,
            ),
            ConservativeTokenEstimator(),
            summary_settings,
            summary_usage_accounting=self.accounting,
        )
        return await coordinator.maybe_summarize(
            key, execution_context=context(parent=parent_request_id)
        )

    def _summary_reservation_state(self, parent_request_id: str) -> str:
        with closing(sqlite3.connect(self.path)) as connection:
            row = connection.execute(
                "SELECT state FROM summary_usage_reservations WHERE parent_request_id = ?",
                (parent_request_id,),
            ).fetchone()
        assert row is not None
        return str(row[0])


if __name__ == "__main__":
    unittest.main()
