"""Thin Discord boundary adapter for safe administrative runtime status."""

from __future__ import annotations

from services.admin_status.projection import AdminStatusProjectionService
from services.admin_status.renderer import AdminStatusRenderer


class AdminStatusHandler:
    """Project and render status without announcement, trace, or target access."""

    def __init__(
        self,
        projection_service: AdminStatusProjectionService,
        renderer: AdminStatusRenderer,
    ) -> None:
        self._projection_service = projection_service
        self._renderer = renderer

    async def render(self) -> str:
        return self._renderer.render(await self._projection_service.project())
