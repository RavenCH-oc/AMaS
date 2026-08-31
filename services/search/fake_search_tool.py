"""A disabled-by-default Tool Calling adapter around the fixture-only provider."""

import json

from services.tools.models import (
    ToolDefinition,
    ToolExecutionContext,
    ToolPermissionScope,
    ToolResult,
    ToolRiskLevel,
)

from .models import SearchExecutionContext, SearchQuery
from .search_provider import FakeSearchProvider


class FakeWebSearchTool:
    """Read-only test tool; normal production composition never registers it."""

    def __init__(self, provider: FakeSearchProvider, *, enabled: bool = False) -> None:
        self._provider = provider
        self._enabled = enabled

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="fake_web_search",
            description="Look up a local fixture for deterministic tests.",
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 240}},
                "required": ["query"],
                "additionalProperties": False,
            },
            risk_level=ToolRiskLevel.READ_ONLY,
            permission_scope=ToolPermissionScope.OWNER_AND_ADMIN_CHANNEL,
            enabled=self._enabled,
        )

    async def execute(self, arguments: dict[str, object], context: ToolExecutionContext) -> ToolResult:
        query = str(arguments["query"])
        response = await self._provider.search(
            SearchQuery("tool-query", query, "fake_test", 1),
            SearchExecutionContext(
                request_id=context.request_id,
                guild_id=context.guild_id,
                channel_id=context.channel_id,
                user_id=context.user_id,
                started_at_utc=context.started_at_utc,
            ),
        )
        content = json.dumps(
            {"results": [{"title": item.title, "url": item.url, "snippet": item.snippet} for item in response.items]},
            ensure_ascii=False,
        )
        return ToolResult("pending", "fake_web_search", True, content, None, response.request_duration_ms)
