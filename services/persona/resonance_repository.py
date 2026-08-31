"""Narrow persistence boundary for guild-scoped trusted resonance."""

from __future__ import annotations

from typing import Protocol

from services.persona.resonance_models import (
    ResonanceEvent,
    ResonanceMutationResult,
    ResonanceProfile,
)
from services.persona.resonance_policy_application import ResonancePolicyApplicationResult
from services.persona.resonance_policy_engine import ResonancePolicyEngine
from services.persona.resonance_policy_models import ResonancePolicySignal
from services.persona.resonance_relationship_evaluator import RelationshipEvaluationState
from datetime import datetime


class ResonanceRepository(Protocol):
    """Narrow content-free persistence operations for trusted resonance."""

    def get_profile(self, guild_id: str, user_id: str) -> ResonanceProfile | None:
        """Return one existing profile without changing it."""

    def get_or_create_human_profile(
        self, guild_id: str, user_id: str, default_value: int
    ) -> ResonanceProfile:
        """Atomically return or initialize one HUMAN profile."""

    def get_relationship_evaluation_state(
        self, guild_id: str, user_id: str
    ) -> RelationshipEvaluationState | None:
        """Read one content-free relationship cadence watermark."""

    def claim_relationship_evaluation(
        self, *, guild_id: str, user_id: str, exchange_id: str, evaluated_at_utc: datetime
    ) -> bool:
        """Atomically advance one content-free evaluation watermark."""

    def set_human_resonance(
        self,
        *,
        guild_id: str,
        user_id: str,
        new_value: int,
        expected_revision: int,
        actor_user_id: str,
        reason_code: str,
    ) -> ResonanceMutationResult:
        """Atomically append one Creator-administered HUMAN resonance revision."""

    def list_events(
        self, *, guild_id: str, user_id: str, limit: int
    ) -> tuple[ResonanceEvent, ...]:
        """Return bounded immutable audit events in descending revision order."""

    def apply_policy_signal(
        self,
        *,
        signal: ResonancePolicySignal,
        evaluated_at_utc: datetime,
        default_human_resonance: int,
        policy_engine: ResonancePolicyEngine,
    ) -> ResonancePolicyApplicationResult:
        """Atomically replay-protect, evaluate, and optionally apply one trusted signal."""

    def close(self) -> None:
        """Close local persistence resources idempotently."""
