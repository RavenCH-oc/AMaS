"""Immutable, provider-neutral values for restricted tool calling."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import re
from types import MappingProxyType


_TOOL_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


class ToolRiskLevel(str, Enum):
    READ_ONLY = "read_only"
    LOW_RISK_WRITE = "low_risk_write"
    HIGH_RISK_WRITE = "high_risk_write"


class ToolPermissionScope(str, Enum):
    PUBLIC = "public"
    OWNER_ONLY = "owner_only"
    ADMIN_CHANNEL_ONLY = "admin_channel_only"
    OWNER_AND_ADMIN_CHANNEL = "owner_and_admin_channel"


class ToolChoicePolicy(str, Enum):
    NONE = "none"
    AUTO = "auto"
    REQUIRED = "required"


def _immutable_mapping(value: Mapping[str, object], field_name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise TypeError(f"{field_name} must be a mapping with string keys.")
    return MappingProxyType(dict(value))


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: Mapping[str, object]
    risk_level: ToolRiskLevel
    permission_scope: ToolPermissionScope
    timeout_seconds: float | None = None
    supports_parallel: bool = False
    enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _TOOL_NAME.fullmatch(self.name):
            raise ValueError("Tool name is invalid.")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("Tool description must be non-blank.")
        schema = _immutable_mapping(self.input_schema, "input_schema")
        if schema.get("type") != "object":
            raise ValueError("Tool input_schema must describe a JSON object.")
        if not isinstance(self.risk_level, ToolRiskLevel):
            raise TypeError("risk_level must be a ToolRiskLevel.")
        if not isinstance(self.permission_scope, ToolPermissionScope):
            raise TypeError("permission_scope must be a ToolPermissionScope.")
        if self.timeout_seconds is not None and (
            type(self.timeout_seconds) not in (int, float) or self.timeout_seconds <= 0
        ):
            raise ValueError("Tool timeout_seconds must be positive or None.")
        if type(self.supports_parallel) is not bool or type(self.enabled) is not bool:
            raise TypeError("Tool boolean fields must be booleans.")
        object.__setattr__(self, "input_schema", schema)


@dataclass(frozen=True, slots=True)
class ToolCall:
    tool_call_id: str
    tool_name: str
    arguments_json: str
    provider_name: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.tool_call_id, str) or not self.tool_call_id.strip():
            raise ValueError("tool_call_id must be non-blank.")
        if not isinstance(self.tool_name, str) or not _TOOL_NAME.fullmatch(self.tool_name):
            raise ValueError("tool_name is invalid.")
        if not isinstance(self.arguments_json, str):
            raise TypeError("arguments_json must be a string.")
        if self.provider_name is not None and not isinstance(self.provider_name, str):
            raise TypeError("provider_name must be a string or None.")


@dataclass(frozen=True, slots=True)
class ValidatedToolCall:
    tool_call_id: str
    tool_name: str
    arguments: Mapping[str, object]

    def __post_init__(self) -> None:
        if not isinstance(self.tool_call_id, str) or not self.tool_call_id.strip():
            raise ValueError("tool_call_id must be non-blank.")
        if not isinstance(self.tool_name, str) or not _TOOL_NAME.fullmatch(self.tool_name):
            raise ValueError("tool_name is invalid.")
        object.__setattr__(self, "arguments", _immutable_mapping(self.arguments, "arguments"))


@dataclass(frozen=True, slots=True)
class ToolExecutionContext:
    request_id: str
    guild_id: int | None
    channel_id: int | None
    user_id: int
    is_owner: bool
    is_admin_channel: bool
    conversation_key: object
    provider_name: str
    started_at_utc: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must be non-blank.")
        for field_name in ("guild_id", "channel_id"):
            value = getattr(self, field_name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{field_name} must be positive or None.")
        if type(self.user_id) is not int or self.user_id <= 0:
            raise ValueError("user_id must be positive.")
        if type(self.is_owner) is not bool or type(self.is_admin_channel) is not bool:
            raise TypeError("authorization values must be booleans.")
        if not isinstance(self.provider_name, str) or not self.provider_name.strip():
            raise ValueError("provider_name must be non-blank.")
        if self.started_at_utc.tzinfo is None or self.started_at_utc.utcoffset() is None:
            raise ValueError("started_at_utc must be timezone-aware.")


@dataclass(frozen=True, slots=True)
class ToolResult:
    tool_call_id: str
    tool_name: str
    success: bool
    content: str
    error_code: str | None
    duration_ms: int
    truncated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.tool_call_id, str) or not self.tool_call_id.strip():
            raise ValueError("tool_call_id must be non-blank.")
        if not isinstance(self.tool_name, str) or not _TOOL_NAME.fullmatch(self.tool_name):
            raise ValueError("tool_name is invalid.")
        if type(self.success) is not bool or not isinstance(self.content, str):
            raise TypeError("ToolResult success and content are invalid.")
        if self.error_code is not None and not isinstance(self.error_code, str):
            raise TypeError("error_code must be a string or None.")
        if type(self.duration_ms) is not int or self.duration_ms < 0:
            raise ValueError("duration_ms must be non-negative.")
        if type(self.truncated) is not bool:
            raise TypeError("truncated must be a boolean.")
