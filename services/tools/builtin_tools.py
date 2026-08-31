"""The only production tools registered in Phase 16: deterministic read-only values."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from .models import (
    ToolDefinition, ToolExecutionContext, ToolPermissionScope, ToolResult, ToolRiskLevel,
)


_OWNER_ADMIN = ToolPermissionScope.OWNER_AND_ADMIN_CHANNEL


@dataclass(frozen=True, slots=True)
class EchoTextTool:
    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            "echo_text", "Return a supplied test string exactly.",
            {"type": "object", "properties": {"text": {"type": "string", "minLength": 1, "maxLength": 500}}, "required": ["text"], "additionalProperties": False},
            ToolRiskLevel.READ_ONLY, _OWNER_ADMIN,
        )

    async def execute(self, arguments: Mapping[str, object], context: ToolExecutionContext) -> ToolResult:
        return ToolResult("pending", "echo_text", True, str(arguments["text"]), None, 0)


@dataclass(frozen=True, slots=True)
class AddNumbersTool:
    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            "add_numbers", "Add two supplied numbers.",
            {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"], "additionalProperties": False},
            ToolRiskLevel.READ_ONLY, _OWNER_ADMIN,
        )

    async def execute(self, arguments: Mapping[str, object], context: ToolExecutionContext) -> ToolResult:
        return ToolResult("pending", "add_numbers", True, str(arguments["a"] + arguments["b"]), None, 0)  # type: ignore[operator]


class RuntimeStatusTool:
    def __init__(self, status_supplier: Callable[[], Mapping[str, object]]) -> None:
        self._status_supplier = status_supplier

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            "get_runtime_status", "Return safe application runtime metadata.",
            {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            ToolRiskLevel.READ_ONLY, _OWNER_ADMIN,
        )

    async def execute(self, arguments: Mapping[str, object], context: ToolExecutionContext) -> ToolResult:
        return ToolResult("pending", "get_runtime_status", True, json.dumps(dict(self._status_supplier()), sort_keys=True), None, 0)
