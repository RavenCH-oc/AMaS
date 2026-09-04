"""Deterministic Traditional-Chinese rendering for ``AdminStatusSnapshot``."""

from __future__ import annotations

from .models import (
    AdminAvailability,
    AdminLifecycle,
    AdminStatusSnapshot,
    MaintenanceState,
)


class AdminStatusRenderer:
    """Render only the narrow immutable snapshot, never runtime objects."""

    _LIFECYCLE_LABELS = {
        AdminLifecycle.READY: "就緒",
        AdminLifecycle.DEGRADED: "降級",
        AdminLifecycle.STARTING: "啟動中",
        AdminLifecycle.DRAINING: "排空中",
        AdminLifecycle.STOPPING: "停止中",
        AdminLifecycle.UNKNOWN: "未知",
    }
    _MAINTENANCE_LABELS = {
        MaintenanceState.ACTIVE: "啟用",
        MaintenanceState.INACTIVE: "未啟用",
        MaintenanceState.UNKNOWN: "未知",
    }
    _AVAILABILITY_LABELS = {
        AdminAvailability.HEALTHY: "正常",
        AdminAvailability.DEGRADED: "降級",
        AdminAvailability.DISABLED: "停用",
        AdminAvailability.UNAVAILABLE: "無法使用",
    }

    def render(self, snapshot: AdminStatusSnapshot) -> str:
        if not isinstance(snapshot, AdminStatusSnapshot):
            raise TypeError("AdminStatusRenderer requires an AdminStatusSnapshot.")
        lines = (
            "AMaS Admin Status",
            "",
            "整體",
            f"- 生命週期：{self._LIFECYCLE_LABELS[snapshot.lifecycle]}",
            f"- 維護模式：{self._MAINTENANCE_LABELS[snapshot.maintenance]}",
            "",
            "功能",
            f"- 對話：{self._availability(snapshot.conversation)}",
            f"- 角色體驗：{'可用' if snapshot.character_experience_available else '不可用'}",
            f"- 圖像理解：{self._availability(snapshot.image_understanding)}",
            f"- 網路搜尋：{self._availability(snapshot.web_search)}",
            f"- 附來源回答：{self._availability(snapshot.sourced_answers)}",
            f"- 記憶持久化：{'啟用' if snapshot.memory_persistence_enabled else '停用'}",
            f"- 配額介面：{self._availability(snapshot.quota_surface)}",
            "",
            "子系統",
            f"- 聊天執行階段：{self._availability(snapshot.chat_runtime)}",
            f"- 圖像執行階段：{self._availability(snapshot.image_runtime)}",
            f"- 搜尋執行階段：{self._availability(snapshot.search_runtime)}",
            f"- 頁面研究：{self._availability(snapshot.page_research)}",
            f"- 記憶儲存：{self._availability(snapshot.durable_memory)}",
            f"- 用量／配額：{self._availability(snapshot.usage_quota)}",
            f"- 公開狀態：{self._availability(snapshot.public_status)}",
            f"- 使用者說明：{self._availability(snapshot.user_help)}",
            "",
            "指令",
            f"- 公開：{snapshot.public_command_count}",
            f"- 管理：{snapshot.admin_command_count}",
            f"- 可執行：{snapshot.executable_command_count}",
            f"- 管理說明可見：{snapshot.admin_help_visible_count}",
            f"- 使用者說明可見：{snapshot.user_help_visible_count}",
            f"- 僅內部：{snapshot.internal_only_count}",
            f"- 已淘汰：{snapshot.legacy_retired_count}",
        )
        rendered = "\n".join(lines)
        if len(rendered) > 1_800:
            raise RuntimeError("Admin status rendering exceeded its Discord safety margin.")
        return rendered

    def _availability(self, value: AdminAvailability) -> str:
        return self._AVAILABILITY_LABELS[value]
