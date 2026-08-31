"""The small, dependency-free protocol every explicitly registered tool follows."""

from collections.abc import Mapping
from typing import Protocol

from .models import ToolDefinition, ToolExecutionContext, ToolResult


class Tool(Protocol):
    @property
    def definition(self) -> ToolDefinition: ...

    async def execute(
        self, arguments: Mapping[str, object], context: ToolExecutionContext
    ) -> ToolResult: ...
