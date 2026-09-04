import pytest

from services.maintenance.file_repository import FileMaintenanceStateRepository
from services.maintenance.service import MaintenanceModeService
from handlers.admin_maintenance import (
    AdminMaintenanceHandler,
    MaintenanceAdminAuthorizationError,
)


def test_only_configured_creator_is_authorized(tmp_path) -> None:
    handler = AdminMaintenanceHandler(
        MaintenanceModeService(FileMaintenanceStateRepository(tmp_path / "state.json")),
        creator_user_id=123456789,
    )
    assert handler.is_configured_creator("123456789")
    assert not handler.is_configured_creator("987654321")
    with pytest.raises(MaintenanceAdminAuthorizationError):
        handler.status("987654321")


def test_maintenance_handler_disables_normal_state_without_updater_interlock(tmp_path) -> None:
    service = MaintenanceModeService(FileMaintenanceStateRepository(tmp_path / "state.json"))
    handler = AdminMaintenanceHandler(service, creator_user_id=123456789)
    handler.enable("123456789")
    result = handler.disable("123456789")
    assert result.state.active is False
