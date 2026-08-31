"""Run summary DeepSeek requests through the production provider safeguards."""

from __future__ import annotations

import logging
import time

from services.llm.base import LLMProvider, LLMRequest
from services.llm.provider_error_classification import (
    ProviderFailureCode,
    classify_provider_failure,
)
from services.llm.provider_errors import ProviderCallNotAttemptedError
from services.observability.error_classifier import ErrorClassifier
from services.observability.health_registry import HealthRegistry
from services.usage.models import LLMResult
from services.usage.provider_circuit_breaker import ProviderCircuitBreaker
from services.usage.provider_concurrency import (
    ProviderConcurrencyLimiter,
    ProviderQueueTimeoutError,
)


logger = logging.getLogger(__name__)


class SummaryProviderCallAttemptedError(RuntimeError):
    """A summary provider call was attempted but did not yield an ``LLMResult``.

    This carries only pre-classified, content-free ledger metadata.  The
    original provider exception remains the exception cause and is never
    copied into logs or usage events.
    """

    def __init__(
        self,
        message: str,
        *,
        outcome: str,
        error_category: str,
        duration_ms: int | None = None,
    ) -> None:
        super().__init__(message)
        if outcome not in {"timeout", "provider_error"}:
            raise ValueError("Summary attempted-call outcome is invalid.")
        if not isinstance(error_category, str) or not error_category.strip():
            raise ValueError("Summary attempted-call error_category is required.")
        if duration_ms is not None and (
            type(duration_ms) is not int or duration_ms < 0
        ):
            raise ValueError("Summary attempted-call duration_ms is invalid.")
        self.outcome = outcome
        self.error_category = error_category
        self.duration_ms = duration_ms


class SummaryProviderExecutor:
    """Apply the same circuit, queue, timeout, and health semantics as chat."""

    def __init__(
        self,
        provider: LLMProvider,
        *,
        concurrency_limiter: ProviderConcurrencyLimiter,
        circuit_breaker: ProviderCircuitBreaker,
        health_registry: HealthRegistry,
        timeout_seconds: float,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        self._provider = provider
        self._concurrency_limiter = concurrency_limiter
        self._circuit_breaker = circuit_breaker
        self._health_registry = health_registry
        self._timeout_seconds = timeout_seconds

    async def generate(self, request: LLMRequest) -> LLMResult:
        """Return one result or preserve the local-vs-attempted failure boundary."""
        try:
            circuit = await self._circuit_breaker.allow_request("deepseek")
        except Exception as error:
            self._log_observability_failure("circuit_allow", error)
            raise ProviderCallNotAttemptedError(
                "Summary provider local admission is unavailable."
            ) from error
        if not circuit.request_allowed:
            logger.warning(
                "Summary provider circuit is open provider=deepseek failure_code=%s "
                "retry_after_set=%s.",
                circuit.reason.value if circuit.reason is not None else "unknown",
                circuit.retry_after is not None,
            )
            raise ProviderCallNotAttemptedError(
                "Summary provider is locally unavailable."
            )
        # Health telemetry is best effort.  Its failure must never turn an
        # otherwise valid provider call into an unattempted local rejection.
        await self._safe_record_provider_request()
        started_at = time.monotonic()
        try:
            result = await self._concurrency_limiter.generate(
                "deepseek",
                self._provider,
                request,
                queue_timeout_seconds=self._timeout_seconds,
            )
        except ProviderQueueTimeoutError as error:
            # No outbound provider request was made, so the coordinator releases
            # its hold without adding an attempted-provider event.
            # Still resolve a possible half-open probe and retain the same finite
            # health/circuit state that a normal chat queue timeout receives.
            await self._safe_record_circuit_failure(ProviderFailureCode.TIMEOUT)
            await self._safe_record_provider_failure(error)
            raise ProviderCallNotAttemptedError(
                "Summary provider queue admission timed out."
            ) from error
        except Exception as error:
            code = (
                ProviderFailureCode.TIMEOUT
                if isinstance(error, TimeoutError)
                else classify_provider_failure(error)
            )
            await self._safe_record_circuit_failure(code)
            await self._safe_record_provider_failure(error)
            raise SummaryProviderCallAttemptedError(
                "Summary provider call failed.",
                outcome=(
                    "timeout"
                    if code is ProviderFailureCode.TIMEOUT
                    else "provider_error"
                ),
                error_category=code.value,
                duration_ms=round((time.monotonic() - started_at) * 1000),
            ) from error
        if not isinstance(result, LLMResult):
            invalid_result_error = TypeError("Summary provider result is invalid.")
            await self._safe_record_circuit_failure(
                ProviderFailureCode.UNKNOWN_PROVIDER_ERROR
            )
            await self._safe_record_provider_failure(invalid_result_error)
            raise SummaryProviderCallAttemptedError(
                "Summary provider returned an invalid result.",
                outcome="provider_error",
                error_category="invalid_provider_result",
                duration_ms=round((time.monotonic() - started_at) * 1000),
            ) from invalid_result_error
        await self._safe_record_circuit_success()
        await self._safe_record_provider_success()
        return result

    async def _safe_record_provider_request(self) -> None:
        """Record pre-call observation without affecting outbound call eligibility."""
        try:
            await self._health_registry.record_provider_request("deepseek")
        except Exception as error:
            self._log_observability_failure("provider_request", error)

    async def _safe_record_provider_success(self) -> None:
        try:
            await self._health_registry.record_provider_success("deepseek")
        except Exception as error:
            self._log_observability_failure("provider_success", error)

    async def _safe_record_provider_failure(self, error: BaseException) -> None:
        try:
            await self._health_registry.record_provider_failure(
                "deepseek", ErrorClassifier.classify(error)
            )
        except Exception as observability_error:
            self._log_observability_failure("provider_failure", observability_error)

    async def _safe_record_circuit_success(self) -> None:
        try:
            await self._circuit_breaker.record_success("deepseek")
        except Exception as error:
            self._log_observability_failure("circuit_success", error)

    async def _safe_record_circuit_failure(self, code: ProviderFailureCode) -> None:
        try:
            await self._circuit_breaker.record_failure("deepseek", code)
        except Exception as error:
            self._log_observability_failure("circuit_failure", error)

    @staticmethod
    def _log_observability_failure(component: str, error: BaseException) -> None:
        logger.critical(
            "Summary observability update failed provider=deepseek component=%s "
            "error_type=%s.",
            component,
            type(error).__name__,
        )
