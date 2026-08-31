import pytest

from services.maintenance.file_repository import FileMaintenanceStateRepository
from services.maintenance.service import MaintenanceModeService
from handlers.admin_maintenance import (
    AdminMaintenanceHandler,
    MaintenanceAdminAuthorizationError,
)
from services.updater.file_application_repository import FileUpdateApplicationRepository
from services.updater.maintenance_interlock import UpdateMaintenanceInterlock
from services.updater.operation_coordinator import UpdateOperationCoordinator


def test_only_configured_creator_is_authorized(tmp_path) -> None:
    handler = AdminMaintenanceHandler(
        MaintenanceModeService(FileMaintenanceStateRepository(tmp_path / "state.json")),
        creator_user_id=123456789,
        update_interlock=UpdateMaintenanceInterlock(
            UpdateOperationCoordinator(),
            FileUpdateApplicationRepository(tmp_path / "application"),
        ),
    )
    assert handler.is_configured_creator("123456789")
    assert not handler.is_configured_creator("987654321")
    with pytest.raises(MaintenanceAdminAuthorizationError):
        handler.status("987654321")


def test_maintenance_handler_requires_atomic_updater_interlock(tmp_path) -> None:
    service = MaintenanceModeService(FileMaintenanceStateRepository(tmp_path / "state.json"))
    with pytest.raises(TypeError):
        AdminMaintenanceHandler(service, creator_user_id=123456789, update_interlock=None)  # type: ignore[arg-type]
    interlock = UpdateMaintenanceInterlock(
        UpdateOperationCoordinator(), FileUpdateApplicationRepository(tmp_path / "application")
    )
    handler = AdminMaintenanceHandler(service, creator_user_id=123456789, update_interlock=interlock)
    with pytest.raises(RuntimeError, match="disable_maintenance"):
        handler.disable("123456789")
