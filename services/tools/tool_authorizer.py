"""Stable-ID authorization for tools, independent of Discord presentation values."""

from dataclasses import dataclass

from .models import ToolDefinition, ToolExecutionContext, ToolPermissionScope, ToolRiskLevel


@dataclass(frozen=True, slots=True)
class ToolAuthorizationDecision:
    allowed: bool
    reason_code: str | None


class ToolAuthorizer:
    def authorize(
        self, definition: ToolDefinition, context: ToolExecutionContext
    ) -> ToolAuthorizationDecision:
        # This phase registers only read-only tools. Future writes require a new,
        # explicit policy and must never become reachable through this allowlist.
        if definition.risk_level is not ToolRiskLevel.READ_ONLY:
            return ToolAuthorizationDecision(False, "risk_level_denied")
        scope = definition.permission_scope
        allowed = (
            scope is ToolPermissionScope.PUBLIC
            or (scope is ToolPermissionScope.OWNER_ONLY and context.is_owner)
            or (scope is ToolPermissionScope.ADMIN_CHANNEL_ONLY and context.is_admin_channel)
            or (
                scope is ToolPermissionScope.OWNER_AND_ADMIN_CHANNEL
                and context.is_owner and context.is_admin_channel
            )
        )
        return ToolAuthorizationDecision(allowed, None if allowed else "permission_denied")
