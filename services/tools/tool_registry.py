"""Explicit startup-only allowlist for tool instances."""

from .models import ToolDefinition
from .tool_protocol import Tool


class ToolRegistryError(RuntimeError):
    pass


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        definition = tool.definition
        if definition.name in self._tools:
            raise ToolRegistryError("Duplicate tool registration.")
        self._tools[definition.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def contains(self, name: str) -> bool:
        return name in self._tools

    def list_enabled_definitions(self) -> tuple[ToolDefinition, ...]:
        return tuple(
            self._tools[name].definition
            for name in sorted(self._tools)
            if self._tools[name].definition.enabled
        )

    def list_definitions(self) -> tuple[ToolDefinition, ...]:
        return tuple(self._tools[name].definition for name in sorted(self._tools))
