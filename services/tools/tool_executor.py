"""Bounded, serialized executor for explicitly registered read-only tools."""

import asyncio
import logging
import time

from services.config_loader import ToolSettings

from .models import ToolCall, ToolExecutionContext, ToolResult
from .tool_argument_validator import ToolArgumentValidationError, ToolArgumentValidator
from .tool_authorizer import ToolAuthorizer
from .tool_registry import ToolRegistry


logger = logging.getLogger(__name__)
_TRUNCATION_SUFFIX = "\n[Tool result truncated]"


class ToolExecutor:
    def __init__(
        self, registry: ToolRegistry, validator: ToolArgumentValidator,
        authorizer: ToolAuthorizer, settings: ToolSettings,
    ) -> None:
        self._registry = registry
        self._validator = validator
        self._authorizer = authorizer
        self._settings = settings
        self._active_execution_count = 0
        self._active_lock = asyncio.Lock()

    @property
    def active_execution_count(self) -> int:
        return self._active_execution_count

    async def execute(self, call: ToolCall, context: ToolExecutionContext) -> ToolResult:
        started = time.monotonic()
        tool = self._registry.get(call.tool_name)
        if tool is None:
            return self._failure(call, "unknown_tool", started)
        definition = tool.definition
        if not definition.enabled:
            return self._failure(call, "tool_disabled", started)
        decision = self._authorizer.authorize(definition, context)
        if not decision.allowed:
            return self._failure(call, decision.reason_code or "permission_denied", started)
        try:
            validated = self._validator.validate(call, definition)
        except ToolArgumentValidationError:
            return self._failure(call, "invalid_arguments", started)
        timeout = definition.timeout_seconds or self._settings.tool_timeout_seconds
        try:
            async with self._active_scope():
                result = await asyncio.wait_for(
                    tool.execute(validated.arguments, context), timeout=timeout
                )
        except asyncio.TimeoutError:
            return self._failure(call, "tool_timeout", started)
        except Exception as error:
            logger.exception(
                "Tool execution failed tool_name=%s tool_call_id=%s error_type=%s.",
                call.tool_name, call.tool_call_id, type(error).__name__,
            )
            return self._failure(call, "tool_execution_failed", started)
        if not isinstance(result, ToolResult):
            return self._failure(call, "tool_execution_failed", started)
        content, truncated = self._truncate(result.content)
        return ToolResult(
            call.tool_call_id, call.tool_name, result.success, content,
            result.error_code, round((time.monotonic() - started) * 1000),
            result.truncated or truncated,
        )

    def _failure(self, call: ToolCall, code: str, started: float) -> ToolResult:
        return ToolResult(
            call.tool_call_id, call.tool_name, False,
            '{"success": false, "error": "' + code + '"}', code,
            round((time.monotonic() - started) * 1000), False,
        )

    def _truncate(self, content: str) -> tuple[str, bool]:
        maximum = self._settings.max_tool_result_characters
        if len(content) <= maximum:
            return content, False
        keep = max(0, maximum - len(_TRUNCATION_SUFFIX))
        return content[:keep] + _TRUNCATION_SUFFIX, True

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _active_scope(self):
        async with self._active_lock:
            self._active_execution_count += 1
        try:
            yield
        finally:
            async with self._active_lock:
                self._active_execution_count -= 1
