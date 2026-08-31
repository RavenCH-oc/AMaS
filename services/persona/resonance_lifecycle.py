"""Composition helpers for the optional, long-lived resonance repository."""

from __future__ import annotations

from services.config_loader import PersonaSettings
from services.persona.sqlite_resonance_repository import SQLiteResonanceRepository
from services.persona.resonance_warning_service import ResonanceWarningStateService


def create_resonance_repository(
    persona: PersonaSettings,
) -> SQLiteResonanceRepository | None:
    """Create and validate exactly one repository for an enabled persona.

    The composition root owns the returned instance and passes it to both the
    trusted-context resolver and its shutdown list.  Disabled persistence
    creates no connection and does not touch the configured path.
    """
    if not persona.enabled or not persona.resonance_persistence.enabled:
        return None
    database_path = persona.resonance_persistence.database_path
    if database_path is None:
        raise RuntimeError("Enabled resonance persistence has no database path.")
    repository = SQLiteResonanceRepository(database_path)
    repository.initialize()
    return repository


def create_resonance_warning_state_service(
    persona: PersonaSettings,
    repository: SQLiteResonanceRepository | None,
) -> ResonanceWarningStateService | None:
    """Compose the optional service over the already-open persona repository."""
    if not persona.enabled or not persona.resonance_warning_state.enabled:
        return None
    if repository is None or persona.creator_user_id is None:
        raise RuntimeError("Enabled resonance warning state requires persona persistence.")
    return ResonanceWarningStateService(
        creator_user_id=str(persona.creator_user_id),
        settings=persona.resonance_warning_state,
        repository=repository,
    )
