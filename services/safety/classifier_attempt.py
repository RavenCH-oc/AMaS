"""Content-free attempt contracts for isolated safety classifier execution."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Protocol

from services.persona.safety_response import SafetyResponseReason

from .decision import SafetyDecisionAction


SAFETY_CLASSIFIER_OPERATION = "safety_classification"


class SafetyClassifierExecutionErrorCode(StrEnum):
    """Closed, content-free classifier execution failure categories."""

    TIMEOUT = "TIMEOUT"
    RATE_LIMITED = "RATE_LIMITED"
    PROVIDER_UNAVAILABLE = "PROVIDER_UNAVAILABLE"
    PROVIDER_ERROR = "PROVIDER_ERROR"
    EMPTY_RESPONSE = "EMPTY_RESPONSE"
    INVALID_OUTPUT = "INVALID_OUTPUT"
    INVALID_USAGE = "INVALID_USAGE"


class SafetyClassifierAttemptOutcome(StrEnum):
    """Every provider-attempt outcome retained by the safety ledger."""

    SUCCESS = "SUCCESS"
    TIMEOUT = "TIMEOUT"
    RATE_LIMITED = "RATE_LIMITED"
    PROVIDER_UNAVAILABLE = "PROVIDER_UNAVAILABLE"
    PROVIDER_ERROR = "PROVIDER_ERROR"
    EMPTY_RESPONSE = "EMPTY_RESPONSE"
    INVALID_OUTPUT = "INVALID_OUTPUT"
    INVALID_USAGE = "INVALID_USAGE"


_FAILURE_OUTCOME_CODES = {
    SafetyClassifierAttemptOutcome.TIMEOUT: SafetyClassifierExecutionErrorCode.TIMEOUT,
    SafetyClassifierAttemptOutcome.RATE_LIMITED: SafetyClassifierExecutionErrorCode.RATE_LIMITED,
    SafetyClassifierAttemptOutcome.PROVIDER_UNAVAILABLE: (
        SafetyClassifierExecutionErrorCode.PROVIDER_UNAVAILABLE
    ),
    SafetyClassifierAttemptOutcome.PROVIDER_ERROR: SafetyClassifierExecutionErrorCode.PROVIDER_ERROR,
    SafetyClassifierAttemptOutcome.EMPTY_RESPONSE: SafetyClassifierExecutionErrorCode.EMPTY_RESPONSE,
    SafetyClassifierAttemptOutcome.INVALID_OUTPUT: SafetyClassifierExecutionErrorCode.INVALID_OUTPUT,
    SafetyClassifierAttemptOutcome.INVALID_USAGE: SafetyClassifierExecutionErrorCode.INVALID_USAGE,
}


def attempt_outcome_for_error(
    code: SafetyClassifierExecutionErrorCode,
) -> SafetyClassifierAttemptOutcome:
    """Map one bounded execution failure to its corresponding attempt outcome."""
    if not isinstance(code, SafetyClassifierExecutionErrorCode):
        raise TypeError("code must be a SafetyClassifierExecutionErrorCode.")
    return SafetyClassifierAttemptOutcome(code.value)


@dataclass(frozen=True, slots=True)
class SafetyClassifierAccountingContext:
    """Trusted request attribution, deliberately separate from decision input."""

    request_id: str
    guild_id: int | None
    channel_id: int | None
    user_id: int
    occurred_at_utc: datetime
    operation_index: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must be a non-blank string.")
        for field_name in ("guild_id", "channel_id"):
            value = getattr(self, field_name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{field_name} must be a positive integer or None.")
        if type(self.user_id) is not int or self.user_id <= 0:
            raise ValueError("user_id must be a positive integer.")
        if (
            not isinstance(self.occurred_at_utc, datetime)
            or self.occurred_at_utc.tzinfo is None
            or self.occurred_at_utc.utcoffset() is None
        ):
            raise ValueError("occurred_at_utc must be a timezone-aware datetime.")
        if type(self.operation_index) is not int or self.operation_index < 1:
            raise ValueError("operation_index must be a positive integer.")


@dataclass(frozen=True, slots=True)
class SafetyClassifierAttempt:
    """One outbound classifier attempt, with no user or provider body retained."""

    attempt_index: int
    provider_name: str
    model_name: str
    prompt_version: str
    operation: str
    outcome: SafetyClassifierAttemptOutcome
    error_category: SafetyClassifierExecutionErrorCode | None
    duration_ms: int
    action: SafetyDecisionAction | None
    reason: SafetyResponseReason | None
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    cached_input_tokens: int | None
    provider_call_attempted: bool = True

    def __post_init__(self) -> None:
        if type(self.attempt_index) is not int or self.attempt_index < 1:
            raise ValueError("attempt_index must be a positive integer.")
        for field_name in ("provider_name", "model_name", "prompt_version"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-blank string.")
        if self.operation != SAFETY_CLASSIFIER_OPERATION:
            raise ValueError("operation must be safety_classification.")
        if not isinstance(self.outcome, SafetyClassifierAttemptOutcome):
            raise TypeError("outcome must be a SafetyClassifierAttemptOutcome.")
        if self.error_category is not None and not isinstance(
            self.error_category, SafetyClassifierExecutionErrorCode
        ):
            raise TypeError(
                "error_category must be a SafetyClassifierExecutionErrorCode or None."
            )
        if type(self.duration_ms) is not int or self.duration_ms < 0:
            raise ValueError("duration_ms must be a non-negative integer.")
        if type(self.provider_call_attempted) is not bool or not self.provider_call_attempted:
            raise ValueError("Safety classifier ledger rows require an outbound provider attempt.")
        if self.action is not None and not isinstance(self.action, SafetyDecisionAction):
            raise TypeError("action must be a SafetyDecisionAction or None.")
        if self.reason is not None and not isinstance(self.reason, SafetyResponseReason):
            raise TypeError("reason must be a SafetyResponseReason or None.")

        tokens = (
            self.input_tokens,
            self.output_tokens,
            self.total_tokens,
            self.cached_input_tokens,
        )
        if any(value is None for value in tokens):
            if any(value is not None for value in tokens):
                raise ValueError("Token metadata must be either complete or unavailable.")
        else:
            input_tokens, output_tokens, total_tokens, cached_input_tokens = tokens
            assert input_tokens is not None
            assert output_tokens is not None
            assert total_tokens is not None
            assert cached_input_tokens is not None
            if any(type(value) is not int or value < 0 for value in tokens):
                raise ValueError("Known token metadata must be non-negative integers.")
            if total_tokens != input_tokens + output_tokens:
                raise ValueError("total_tokens must equal input_tokens plus output_tokens.")
            if cached_input_tokens > input_tokens:
                raise ValueError("cached_input_tokens must not exceed input_tokens.")

        if self.outcome is SafetyClassifierAttemptOutcome.SUCCESS:
            if self.error_category is not None:
                raise ValueError("Successful attempts cannot have an error_category.")
            if self.action is None:
                raise ValueError("Successful attempts require an action.")
            if self.action is SafetyDecisionAction.ALLOW and self.reason is not None:
                raise ValueError("ALLOW attempts cannot have a reason.")
            if self.action is SafetyDecisionAction.REFUSE and self.reason is None:
                raise ValueError("REFUSE attempts require a reason.")
            if any(value is None for value in tokens):
                raise ValueError("Successful attempts require complete token metadata.")
            return

        expected_error = _FAILURE_OUTCOME_CODES[self.outcome]
        if self.error_category is not expected_error:
            raise ValueError("Failure outcome and error_category must agree.")
        if self.outcome is SafetyClassifierAttemptOutcome.INVALID_USAGE:
            if self.action is None:
                raise ValueError("INVALID_USAGE attempts require a parsed action.")
            if self.action is SafetyDecisionAction.ALLOW and self.reason is not None:
                raise ValueError("ALLOW attempts cannot have a reason.")
            if self.action is SafetyDecisionAction.REFUSE and self.reason is None:
                raise ValueError("REFUSE attempts require a reason.")
        elif self.action is not None or self.reason is not None:
            raise ValueError("Only INVALID_USAGE failures may retain parsed action metadata.")
        if self.outcome not in {
            SafetyClassifierAttemptOutcome.EMPTY_RESPONSE,
            SafetyClassifierAttemptOutcome.INVALID_OUTPUT,
        } and any(value is not None for value in tokens):
            raise ValueError("This classifier failure cannot retain token metadata.")


class SafetyClassifierAttemptRecorder(Protocol):
    """Persist only content-free attempt metadata; never receive decision input."""

    async def record(
        self,
        context: SafetyClassifierAccountingContext,
        attempt: SafetyClassifierAttempt,
    ) -> bool:
        """Persist one idempotent provider attempt."""
