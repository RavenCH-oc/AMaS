"""Finite model → tool → model loop for the explicit GPT Premium path only."""

from collections.abc import Awaitable, Callable
from dataclasses import replace

from services.config_loader import ToolSettings
from services.llm.base import AssistantTurnResult, LLMProvider, LLMRequest
from services.usage.models import LLMResult

from .models import ToolExecutionContext, ToolResult
from .tool_executor import ToolExecutor


class ToolLoopError(RuntimeError):
    pass


class ToolLoopLimitError(ToolLoopError):
    pass


class ToolLoopProviderError(ToolLoopError):
    pass


class ToolLoopOrchestrator:
    """Run at most the configured number of calls, rounds, and tool executions."""

    def __init__(self, executor: ToolExecutor, settings: ToolSettings) -> None:
        self._executor = executor
        self._settings = settings

    async def run(
        self,
        provider: LLMProvider,
        request: LLMRequest,
        context: ToolExecutionContext,
    ) -> AssistantTurnResult:
        if not provider.capabilities.supports_tools:
            raise ToolLoopProviderError("Selected provider does not support tools.")
        if not request.tools:
            raise ToolLoopError("Tool-enabled request has no tool definitions.")
        current = request
        total_calls = 0
        seen_ids: set[str] = set()
        accumulated_results: tuple[ToolResult, ...] = ()
        for round_index in range(self._settings.max_tool_rounds):
            turn = await self._generate_turn(provider, current)
            if not turn.tool_calls:
                if turn.text is None or not turn.text.strip():
                    raise ToolLoopProviderError("Provider returned no final response.")
                return turn
            if len(turn.tool_calls) > self._settings.max_tool_calls_per_round:
                raise ToolLoopLimitError("Tool call round limit reached.")
            if total_calls + len(turn.tool_calls) > self._settings.max_total_tool_calls:
                raise ToolLoopLimitError("Total tool call limit reached.")
            identifiers = {call.tool_call_id for call in turn.tool_calls}
            if len(identifiers) != len(turn.tool_calls) or seen_ids.intersection(identifiers):
                raise ToolLoopError("Tool call IDs must be unique in one request.")
            seen_ids.update(identifiers)
            results: list[ToolResult] = []
            for call in turn.tool_calls:
                results.append(await self._executor.execute(call, context))
            total_calls += len(results)
            accumulated_results = (*accumulated_results, *results)
            current = replace(current, tool_results=accumulated_results)
        raise ToolLoopLimitError("Tool round limit reached.")

    @staticmethod
    async def _generate_turn(
        provider: LLMProvider, request: LLMRequest
    ) -> AssistantTurnResult:
        try:
            result = await provider.generate_request(request)
        except Exception as error:
            raise ToolLoopProviderError("Tool-enabled provider request failed.") from error
        if isinstance(result, AssistantTurnResult):
            return result
        if isinstance(result, LLMResult):
            return AssistantTurnResult(
                text=result.text,
                tool_calls=(),
                provider_name=result.provider_name,
                model_name=result.model_name,
                usage=result.usage,
                finish_reason=result.finish_reason,
                duration_ms=result.duration_ms,
            )
        raise ToolLoopProviderError("Provider returned an unsupported tool-turn result.")
