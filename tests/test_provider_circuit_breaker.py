from datetime import datetime, timedelta, timezone
import unittest

from services.llm.provider_error_classification import ProviderFailureCode
from services.usage.provider_circuit_breaker import (
    ProviderCircuitBreaker,
    ProviderCircuitState,
)


class ProviderCircuitBreakerTests(unittest.IsolatedAsyncioTestCase):
    async def test_hard_quota_failure_opens_immediately_then_allows_one_probe(self) -> None:
        breaker = ProviderCircuitBreaker(hard_failure_open_seconds=10)
        now = datetime(2026, 8, 4, tzinfo=timezone.utc)

        opened = await breaker.record_failure(
            "deepseek", ProviderFailureCode.QUOTA_EXHAUSTED, now_utc=now
        )
        self.assertIs(opened.state, ProviderCircuitState.OPEN)
        denied = await breaker.allow_request("deepseek", now_utc=now + timedelta(seconds=9))
        self.assertIs(denied.state, ProviderCircuitState.OPEN)
        probe = await breaker.allow_request("deepseek", now_utc=now + timedelta(seconds=10))
        self.assertIs(probe.state, ProviderCircuitState.HALF_OPEN)
        second = await breaker.allow_request("deepseek", now_utc=now + timedelta(seconds=10))
        self.assertIs(second.state, ProviderCircuitState.HALF_OPEN)

    async def test_temporary_errors_open_only_after_threshold_and_success_resets(self) -> None:
        breaker = ProviderCircuitBreaker(temporary_failure_threshold=2)
        now = datetime(2026, 8, 4, tzinfo=timezone.utc)
        first = await breaker.record_failure(
            "qwen_vision", ProviderFailureCode.TIMEOUT, now_utc=now
        )
        self.assertIs(first.state, ProviderCircuitState.CLOSED)
        opened = await breaker.record_failure(
            "qwen_vision", ProviderFailureCode.NETWORK_ERROR, now_utc=now
        )
        self.assertIs(opened.state, ProviderCircuitState.OPEN)
        reset = await breaker.record_success("qwen_vision")
        self.assertIs(reset.state, ProviderCircuitState.CLOSED)
        self.assertEqual(reset.consecutive_failure_count, 0)

    async def test_invalid_request_never_opens_provider_circuit(self) -> None:
        breaker = ProviderCircuitBreaker()
        state = await breaker.record_failure(
            "deepseek", ProviderFailureCode.INVALID_REQUEST
        )
        self.assertIs(state.state, ProviderCircuitState.CLOSED)
