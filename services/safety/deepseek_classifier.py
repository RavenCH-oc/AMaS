"""Isolated DeepSeek execution primitive for a future safety classifier."""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)

from services.config_loader import DEEPSEEK_FLASH_MODEL
from services.llm.deepseek import (
    DEEPSEEK_BASE_URL,
    AsyncOpenAIClient,
    create_deepseek_client,
)

from .classifier_contract import (
    SafetyClassifierOutputError,
    SafetyClassifierResult,
    parse_safety_classifier_output,
)
from .classifier_attempt import (
    SAFETY_CLASSIFIER_OPERATION,
    SafetyClassifierAccountingContext,
    SafetyClassifierAttempt,
    SafetyClassifierAttemptOutcome,
    SafetyClassifierExecutionErrorCode,
    attempt_outcome_for_error,
)
from .classifier_prompt import (
    SAFETY_CLASSIFIER_PROMPT_VERSION,
    SAFETY_CLASSIFIER_SYSTEM_INSTRUCTION,
)
from .decision import SafetyEvaluationInput

if TYPE_CHECKING:
    from .classifier_attempt import SafetyClassifierAttemptRecorder


DEEPSEEK_SAFETY_CLASSIFIER_PROVIDER = "deepseek"
DEEPSEEK_SAFETY_CLASSIFIER_TIMEOUT_SECONDS = 10.0
DEEPSEEK_SAFETY_CLASSIFIER_MAX_OUTPUT_TOKENS = 128
DEEPSEEK_SAFETY_CLASSIFIER_MAX_CONCURRENT_REQUESTS = 1
logger = logging.getLogger(__name__)


class SafetyClassifierExecutionError(RuntimeError):
    """Execution failure without provider bodies, prompts, or user text."""

    def __init__(self, code: SafetyClassifierExecutionErrorCode) -> None:
        if not isinstance(code, SafetyClassifierExecutionErrorCode):
            raise TypeError("code must be a SafetyClassifierExecutionErrorCode.")
        self.code = code
        super().__init__(f"Safety classifier execution failed ({code.value}).")


@dataclass(frozen=True, slots=True)
class SafetyClassifierExecution:
    """Content-free metadata from one successful classifier request."""

    result: SafetyClassifierResult
    provider_name: str
    model_name: str
    prompt_version: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cached_input_tokens: int
    duration_ms: int

    def __post_init__(self) -> None:
        if not isinstance(self.result, SafetyClassifierResult):
            raise TypeError("result must be a SafetyClassifierResult.")
        for name in ("provider_name", "model_name", "prompt_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-blank string.")
        for name in (
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "cached_input_tokens",
            "duration_ms",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if self.total_tokens != self.input_tokens + self.output_tokens:
            raise ValueError("total_tokens must equal input_tokens plus output_tokens.")
        if self.cached_input_tokens > self.input_tokens:
            raise ValueError("cached_input_tokens must not exceed input_tokens.")


class _ResponseShapeError(ValueError):
    """Internal content-free marker for unusable provider response structure."""


class _UsageMetadataError(ValueError):
    """Internal content-free marker for incomplete or inconsistent token metadata."""


class DeepSeekSafetyClassifier:
    """Execute one strict JSON-only classifier request through a reusable client."""

    def __init__(
        self,
        *,
        client: AsyncOpenAIClient | None = None,
        model: str = DEEPSEEK_FLASH_MODEL,
        base_url: str = DEEPSEEK_BASE_URL,
        timeout_seconds: float = DEEPSEEK_SAFETY_CLASSIFIER_TIMEOUT_SECONDS,
        max_output_tokens: int = DEEPSEEK_SAFETY_CLASSIFIER_MAX_OUTPUT_TOKENS,
        max_concurrent_requests: int = DEEPSEEK_SAFETY_CLASSIFIER_MAX_CONCURRENT_REQUESTS,
        semaphore: asyncio.Semaphore | None = None,
        attempt_recorder: SafetyClassifierAttemptRecorder | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-blank string.")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-blank string.")
        if type(timeout_seconds) not in (int, float) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if type(max_output_tokens) is not int or not 1 <= max_output_tokens <= 128:
            raise ValueError("max_output_tokens must be between 1 and 128.")
        if type(max_concurrent_requests) is not int or max_concurrent_requests <= 0:
            raise ValueError("max_concurrent_requests must be a positive integer.")
        if semaphore is not None and not isinstance(semaphore, asyncio.Semaphore):
            raise TypeError("semaphore must be an asyncio.Semaphore or None.")
        if not callable(clock):
            raise TypeError("clock must be callable.")

        if client is None:
            self._client = create_deepseek_client(base_url=base_url.strip())
            self._owns_client = True
        else:
            self._client = client
            self._owns_client = False
        self._model = model.strip()
        self._timeout_seconds = float(timeout_seconds)
        self._max_output_tokens = max_output_tokens
        self._semaphore = semaphore or asyncio.Semaphore(max_concurrent_requests)
        self._attempt_recorder = attempt_recorder
        self._clock = clock
        self._client_closed = False

    async def classify(
        self,
        evaluation: SafetyEvaluationInput,
        *,
        accounting_context: SafetyClassifierAccountingContext | None = None,
    ) -> SafetyClassifierExecution:
        """Send only the current user text and trusted image-presence metadata."""
        if not isinstance(evaluation, SafetyEvaluationInput):
            raise TypeError("evaluation must be a SafetyEvaluationInput.")
        if accounting_context is not None and not isinstance(
            accounting_context, SafetyClassifierAccountingContext
        ):
            raise TypeError(
                "accounting_context must be a SafetyClassifierAccountingContext or None."
            )
        if self._attempt_recorder is not None and accounting_context is None:
            raise ValueError("accounting_context is required when attempt_recorder is configured.")

        started_at = self._clock()
        try:
            async with self._semaphore:
                completion = await self._client.chat.completions.create(
                    model=self._model,
                    messages=self._request_messages(evaluation),
                    stream=False,
                    temperature=0,
                    max_tokens=self._max_output_tokens,
                    timeout=self._timeout_seconds,
                    extra_body={"thinking": {"type": "disabled"}},
                )
        except (APITimeoutError, asyncio.TimeoutError):
            await self._record_failure(
                accounting_context, started_at, SafetyClassifierExecutionErrorCode.TIMEOUT
            )
            self._raise_execution_error(SafetyClassifierExecutionErrorCode.TIMEOUT, started_at)
        except RateLimitError:
            await self._record_failure(
                accounting_context, started_at, SafetyClassifierExecutionErrorCode.RATE_LIMITED
            )
            self._raise_execution_error(SafetyClassifierExecutionErrorCode.RATE_LIMITED, started_at)
        except APIConnectionError:
            await self._record_failure(
                accounting_context,
                started_at,
                SafetyClassifierExecutionErrorCode.PROVIDER_UNAVAILABLE,
            )
            self._raise_execution_error(
                SafetyClassifierExecutionErrorCode.PROVIDER_UNAVAILABLE,
                started_at,
            )
        except APIStatusError as error:
            status_code = error.status_code
            if status_code == 429:
                await self._record_failure(
                    accounting_context,
                    started_at,
                    SafetyClassifierExecutionErrorCode.RATE_LIMITED,
                )
                self._raise_execution_error(SafetyClassifierExecutionErrorCode.RATE_LIMITED, started_at)
            if isinstance(status_code, int) and status_code >= 500:
                await self._record_failure(
                    accounting_context,
                    started_at,
                    SafetyClassifierExecutionErrorCode.PROVIDER_UNAVAILABLE,
                )
                self._raise_execution_error(
                    SafetyClassifierExecutionErrorCode.PROVIDER_UNAVAILABLE,
                    started_at,
                )
            await self._record_failure(
                accounting_context, started_at, SafetyClassifierExecutionErrorCode.PROVIDER_ERROR
            )
            self._raise_execution_error(SafetyClassifierExecutionErrorCode.PROVIDER_ERROR, started_at)
        except (AuthenticationError, APIError):
            await self._record_failure(
                accounting_context, started_at, SafetyClassifierExecutionErrorCode.PROVIDER_ERROR
            )
            self._raise_execution_error(SafetyClassifierExecutionErrorCode.PROVIDER_ERROR, started_at)
        except Exception:
            await self._record_failure(
                accounting_context, started_at, SafetyClassifierExecutionErrorCode.PROVIDER_ERROR
            )
            self._raise_execution_error(SafetyClassifierExecutionErrorCode.PROVIDER_ERROR, started_at)

        usage = self._try_extract_usage(completion)
        try:
            raw_output = self._extract_exactly_one_content(completion)
        except _ResponseShapeError:
            await self._record_failure(
                accounting_context,
                started_at,
                SafetyClassifierExecutionErrorCode.EMPTY_RESPONSE,
                usage=usage,
            )
            self._raise_execution_error(SafetyClassifierExecutionErrorCode.EMPTY_RESPONSE, started_at)

        try:
            result = parse_safety_classifier_output(raw_output)
        except SafetyClassifierOutputError:
            await self._record_failure(
                accounting_context,
                started_at,
                SafetyClassifierExecutionErrorCode.INVALID_OUTPUT,
                usage=usage,
            )
            self._raise_execution_error(SafetyClassifierExecutionErrorCode.INVALID_OUTPUT, started_at)

        if usage is None:
            await self._record_failure(
                accounting_context,
                started_at,
                SafetyClassifierExecutionErrorCode.INVALID_USAGE,
                result=result,
            )
            self._raise_execution_error(SafetyClassifierExecutionErrorCode.INVALID_USAGE, started_at)
        input_tokens, output_tokens, total_tokens, cached_input_tokens = usage

        execution = SafetyClassifierExecution(
            result=result,
            provider_name=DEEPSEEK_SAFETY_CLASSIFIER_PROVIDER,
            model_name=self._model,
            prompt_version=SAFETY_CLASSIFIER_PROMPT_VERSION,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cached_input_tokens=cached_input_tokens,
            duration_ms=self._duration_ms(started_at),
        )
        await self._record_attempt(
            accounting_context,
            SafetyClassifierAttempt(
                attempt_index=(accounting_context.operation_index if accounting_context else 1),
                provider_name=execution.provider_name,
                model_name=execution.model_name,
                prompt_version=execution.prompt_version,
                operation=SAFETY_CLASSIFIER_OPERATION,
                outcome=SafetyClassifierAttemptOutcome.SUCCESS,
                error_category=None,
                duration_ms=execution.duration_ms,
                action=execution.result.action,
                reason=execution.result.reason,
                input_tokens=execution.input_tokens,
                output_tokens=execution.output_tokens,
                total_tokens=execution.total_tokens,
                cached_input_tokens=execution.cached_input_tokens,
            ),
        )
        logger.info(
            "Safety classifier execution succeeded provider=%s model=%s prompt_version=%s "
            "outcome=success action=%s reason=%s duration_ms=%s input_tokens=%s "
            "output_tokens=%s total_tokens=%s cached_input_tokens=%s.",
            execution.provider_name,
            execution.model_name,
            execution.prompt_version,
            execution.result.action.value,
            execution.result.reason.value if execution.result.reason is not None else "none",
            execution.duration_ms,
            execution.input_tokens,
            execution.output_tokens,
            execution.total_tokens,
            execution.cached_input_tokens,
        )
        return execution

    def _try_extract_usage(self, completion: object) -> tuple[int, int, int, int] | None:
        """Keep only all-or-nothing valid usage metadata for a completed call."""
        try:
            return self._extract_usage(completion)
        except _UsageMetadataError:
            return None

    async def _record_failure(
        self,
        context: SafetyClassifierAccountingContext | None,
        started_at: float,
        code: SafetyClassifierExecutionErrorCode,
        *,
        usage: tuple[int, int, int, int] | None = None,
        result: SafetyClassifierResult | None = None,
    ) -> None:
        input_tokens, output_tokens, total_tokens, cached_input_tokens = (
            usage if usage is not None else (None, None, None, None)
        )
        await self._record_attempt(
            context,
            SafetyClassifierAttempt(
                attempt_index=context.operation_index if context else 1,
                provider_name=DEEPSEEK_SAFETY_CLASSIFIER_PROVIDER,
                model_name=self._model,
                prompt_version=SAFETY_CLASSIFIER_PROMPT_VERSION,
                operation=SAFETY_CLASSIFIER_OPERATION,
                outcome=attempt_outcome_for_error(code),
                error_category=code,
                duration_ms=self._duration_ms(started_at),
                action=result.action if result is not None else None,
                reason=result.reason if result is not None else None,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                cached_input_tokens=cached_input_tokens,
            ),
        )

    async def _record_attempt(
        self,
        context: SafetyClassifierAccountingContext | None,
        attempt: SafetyClassifierAttempt,
    ) -> None:
        """Best-effort observer write; never let accounting alter classification."""
        if self._attempt_recorder is None:
            return
        assert context is not None  # Enforced before the outbound provider call.
        try:
            await self._attempt_recorder.record(context, attempt)
        except Exception as error:
            logger.warning(
                "Safety classifier attempt accounting failed provider=%s model=%s "
                "outcome=%s error_type=%s.",
                attempt.provider_name,
                attempt.model_name,
                attempt.outcome.value,
                type(error).__name__,
            )

    async def aclose(self) -> None:
        """Close only the client created by this classifier, at most once."""
        if not self._owns_client or self._client_closed:
            return
        self._client_closed = True
        close = getattr(self._client, "close", None)
        if callable(close):
            result = close()
            if inspect.isawaitable(result):
                await result

    @staticmethod
    def _request_messages(evaluation: SafetyEvaluationInput) -> list[dict[str, str]]:
        has_images = "true" if evaluation.has_images else "false"
        return [
            {
                "role": "system",
                "content": (
                    f"{SAFETY_CLASSIFIER_SYSTEM_INSTRUCTION}\n\n"
                    "Current request metadata:\n"
                    f"has_images={has_images}"
                ),
            },
            {"role": "user", "content": evaluation.user_text},
        ]

    @staticmethod
    def _extract_exactly_one_content(completion: object) -> str:
        try:
            choices = getattr(completion, "choices")
            if isinstance(choices, (str, bytes)) or not isinstance(choices, Sequence):
                raise _ResponseShapeError
            if len(choices) != 1:
                raise _ResponseShapeError
            message = getattr(choices[0], "message")
            content = getattr(message, "content")
        except (AttributeError, IndexError, TypeError, _ResponseShapeError):
            raise _ResponseShapeError from None
        if not isinstance(content, str) or not content.strip():
            raise _ResponseShapeError
        return content

    @staticmethod
    def _extract_usage(completion: object) -> tuple[int, int, int, int]:
        try:
            usage = getattr(completion, "usage")
            if usage is None:
                raise _UsageMetadataError
            input_tokens = DeepSeekSafetyClassifier._usage_integer(
                getattr(usage, "prompt_tokens", None)
            )
            output_tokens = DeepSeekSafetyClassifier._usage_integer(
                getattr(usage, "completion_tokens", None)
            )
            total_tokens = DeepSeekSafetyClassifier._usage_integer(
                getattr(usage, "total_tokens", None)
            )
            details = getattr(usage, "prompt_tokens_details", None)
            cached_input_tokens = (
                0
                if details is None
                else DeepSeekSafetyClassifier._usage_integer(
                    getattr(details, "cached_tokens", 0)
                )
            )
            if total_tokens != input_tokens + output_tokens:
                raise _UsageMetadataError
            if cached_input_tokens > input_tokens:
                raise _UsageMetadataError
            return input_tokens, output_tokens, total_tokens, cached_input_tokens
        except (AttributeError, TypeError, _UsageMetadataError):
            raise _UsageMetadataError from None

    @staticmethod
    def _usage_integer(value: object) -> int:
        if type(value) is not int or value < 0:
            raise _UsageMetadataError
        return value

    def _duration_ms(self, started_at: float) -> int:
        return max(0, round((self._clock() - started_at) * 1000))

    def _raise_execution_error(
        self,
        code: SafetyClassifierExecutionErrorCode,
        started_at: float,
    ) -> None:
        logger.warning(
            "Safety classifier execution failed provider=%s model=%s prompt_version=%s "
            "outcome=failure error_category=%s duration_ms=%s.",
            DEEPSEEK_SAFETY_CLASSIFIER_PROVIDER,
            self._model,
            SAFETY_CLASSIFIER_PROMPT_VERSION,
            code.value,
            self._duration_ms(started_at),
        )
        raise SafetyClassifierExecutionError(code) from None
