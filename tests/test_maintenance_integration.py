from datetime import datetime, timezone
import asyncio
import json
from pathlib import Path

import pytest
from types import SimpleNamespace
from unittest.mock import patch

from services.maintenance.file_repository import FileMaintenanceStateRepository
from services.maintenance.guard import MaintenanceModeActiveError, MaintenanceRequestGuard
from services.maintenance.service import MaintenanceModeService
from services.startup.startup_validator import StartupValidationError, StartupValidator
from services.config_loader import (
    ConfigValidationError,
    MaintenanceSettings,
    load_bot_settings,
)
from handlers.admin_maintenance import AdminMaintenanceHandler
from services.updater.file_application_repository import FileUpdateApplicationRepository
from services.updater.maintenance_interlock import (
    UpdateMaintenanceInterlock,
    UpdateMaintenanceInterlockError,
)
from services.updater.operation_coordinator import UpdateOperationCoordinator


def test_active_guard_blocks_before_work_and_preserves_safe_message(tmp_path) -> None:
    service = MaintenanceModeService(FileMaintenanceStateRepository(tmp_path / "state.json"))
    service.enable(actor_user_id="123456789", changed_at_utc=datetime(2026, 8, 6, tzinfo=timezone.utc))
    guard = MaintenanceRequestGuard(service, "Temporarily unavailable for maintenance.")
    with pytest.raises(MaintenanceModeActiveError) as caught:
        guard.check_available()
    assert str(caught.value) == ""
    assert guard.public_message == "Temporarily unavailable for maintenance."


def test_production_maintenance_config_is_loaded(tmp_path) -> None:
    source = Path(__file__).parents[1] / "config" / "bot_config.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    target = tmp_path / "bot_config.json"
    target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    settings = load_bot_settings(target)
    assert settings.maintenance.state_path.name == "maintenance_state.json"
    assert settings.maintenance.public_message == "AMaS 正在進行系統維護，暫時無法回應。"


@pytest.mark.parametrize(
    "state_path",
    [
        Path("data"),
        Path("data") / ".." / "outside.json",
        Path("relative.json"),
        Path(__file__).resolve().parents[1] / "config" / "maintenance.json",
    ],
)
def test_maintenance_settings_direct_path_validation(state_path) -> None:
    with pytest.raises((TypeError, ValueError)):
        MaintenanceSettings(
            state_path=state_path,
            public_message="AMaS 正在進行系統維護，暫時無法回應。",
        )


@pytest.mark.parametrize("state_path", ["../maintenance.json", "prompts/state.json", ".env"])
def test_maintenance_path_must_stay_in_data(state_path, tmp_path) -> None:
    source = Path(__file__).parents[1] / "config" / "bot_config.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["maintenance"]["state_path"] = state_path
    target = tmp_path / "bot_config.json"
    target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ConfigValidationError):
        load_bot_settings(target)


def test_maintenance_public_message_rejects_mentions(tmp_path) -> None:
    source = Path(__file__).parents[1] / "config" / "bot_config.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["maintenance"]["public_message"] = "@everyone unavailable"
    target = tmp_path / "bot_config.json"
    target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ConfigValidationError):
        load_bot_settings(target)


@pytest.mark.asyncio
async def test_startup_fails_fast_on_corrupt_maintenance_state(tmp_path) -> None:
    state_path = tmp_path / "maintenance_state.json"
    state_path.write_text("not-json", encoding="utf-8")
    settings = SimpleNamespace(maintenance=SimpleNamespace(state_path=state_path))
    with patch(
        "services.startup.startup_validator.load_bot_settings",
        return_value=settings,
    ):
        with pytest.raises(StartupValidationError, match="Maintenance state validation failed"):
            await StartupValidator().validate()


@pytest.mark.asyncio
async def test_maintenance_off_interlock_allows_clean_workspace(tmp_path) -> None:
    maintenance = MaintenanceModeService(FileMaintenanceStateRepository(tmp_path / "maintenance.json"))
    maintenance.enable(actor_user_id="123", changed_at_utc=datetime(2026, 8, 6, tzinfo=timezone.utc))
    application_repository = FileUpdateApplicationRepository(tmp_path / "application")
    interlock = UpdateMaintenanceInterlock(UpdateOperationCoordinator(), application_repository)
    handler = AdminMaintenanceHandler(
        maintenance, creator_user_id=123, update_interlock=interlock,
    )
    result = await handler.disable_maintenance("123")
    assert result.state.active is False


@pytest.mark.asyncio
async def test_maintenance_off_interlock_blocks_pending_or_corrupt_application_workspace(tmp_path) -> None:
    maintenance = MaintenanceModeService(FileMaintenanceStateRepository(tmp_path / "maintenance.json"))
    maintenance.enable(actor_user_id="123", changed_at_utc=datetime(2026, 8, 6, tzinfo=timezone.utc))
    application_root = tmp_path / "application"
    application_repository = FileUpdateApplicationRepository(application_root)
    interlock = UpdateMaintenanceInterlock(UpdateOperationCoordinator(), application_repository)
    handler = AdminMaintenanceHandler(
        maintenance, creator_user_id=123, update_interlock=interlock,
    )
    (application_root / "previous-old").mkdir(parents=True)
    with pytest.raises(UpdateMaintenanceInterlockError):
        await handler.disable_maintenance("123")
    assert maintenance.is_active() is True
    (application_root / "previous-old").rmdir()
    (application_root / "previous").mkdir()
    with pytest.raises(UpdateMaintenanceInterlockError):
        await handler.disable_maintenance("123")
    assert maintenance.is_active() is True


@pytest.mark.asyncio
async def test_admin_handler_async_maintenance_off_uses_atomic_interlock(tmp_path) -> None:
    maintenance = MaintenanceModeService(FileMaintenanceStateRepository(tmp_path / "maintenance.json"))
    maintenance.enable(actor_user_id="123", changed_at_utc=datetime(2026, 8, 6, tzinfo=timezone.utc))
    interlock = UpdateMaintenanceInterlock(
        UpdateOperationCoordinator(),
        FileUpdateApplicationRepository(tmp_path / "application"),
    )
    handler = AdminMaintenanceHandler(
        maintenance,
        creator_user_id=123,
        update_interlock=interlock,
    )
    result = await handler.disable_maintenance("123")
    assert result.state.active is False


@pytest.mark.asyncio
async def test_maintenance_off_waits_for_shared_update_operation_lock(tmp_path) -> None:
    maintenance = MaintenanceModeService(FileMaintenanceStateRepository(tmp_path / "maintenance.json"))
    maintenance.enable(actor_user_id="123", changed_at_utc=datetime(2026, 8, 6, tzinfo=timezone.utc))
    coordinator = UpdateOperationCoordinator()
    interlock = UpdateMaintenanceInterlock(
        coordinator, FileUpdateApplicationRepository(tmp_path / "application"),
    )
    handler = AdminMaintenanceHandler(
        maintenance, creator_user_id=123, update_interlock=interlock,
    )
    async with coordinator.lock:
        pending = asyncio.create_task(handler.disable_maintenance("123"))
        await asyncio.sleep(0)
        assert not pending.done()
    result = await pending
    assert result.state.active is False


@pytest.mark.asyncio
async def test_async_maintenance_off_holds_shared_lock_across_check_and_disable(tmp_path) -> None:
    maintenance = MaintenanceModeService(FileMaintenanceStateRepository(tmp_path / "maintenance.json"))
    maintenance.enable(actor_user_id="123", changed_at_utc=datetime(2026, 8, 6, tzinfo=timezone.utc))
    coordinator = UpdateOperationCoordinator()
    application_root = tmp_path / "application"
    repository = FileUpdateApplicationRepository(application_root)
    interlock = UpdateMaintenanceInterlock(coordinator, repository)

    async with coordinator.lock:
        pending = asyncio.create_task(
            interlock.disable_maintenance(
                service=maintenance,
                actor_user_id="123",
                changed_at_utc=datetime(2026, 8, 6, 1, tzinfo=timezone.utc),
            )
        )
        await asyncio.sleep(0)
        assert not pending.done()
        (application_root / "previous-old").mkdir(parents=True)
    with pytest.raises(UpdateMaintenanceInterlockError):
        await pending
    assert maintenance.is_active() is True
