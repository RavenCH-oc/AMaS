"""Narrow, content-free service boundary for applying trusted policy signals."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING

from services.config_loader import ResonancePolicySettings
from services.persona.resonance_policy_engine import ResonancePolicyEngine
from services.persona.resonance_policy_models import (
    ResonancePolicyDecision,
    ResonancePolicyProposal,
    ResonancePolicySignal,
    validate_policy_utc_datetime,
)
from services.persona.resonance_models import (
    ResonanceEvent,
    ResonanceOperation,
    ResonanceProfile,
    validate_discord_decimal_id,
)
from services.persona.runtime_context import IdentityType

if TYPE_CHECKING:
    from services.persona.resonance_repository import ResonanceRepository


class ResonancePolicyApplicationStatus(StrEnum):
    """The only externally visible outcomes of one policy signal processing attempt."""

    APPLIED = "APPLIED"
    DRY_RUN = "DRY_RUN"
    NO_CHANGE = "NO_CHANGE"
    REJECTED = "REJECTED"
    ALREADY_APPLIED = "ALREADY_APPLIED"
    FROZEN = "FROZEN"


@dataclass(frozen=True, slots=True)
class ResonancePolicyApplicationResult:
    """Immutable result that cannot disguise a dry run or replay as an application."""

    status: ResonancePolicyApplicationStatus
    proposal: ResonancePolicyProposal
    profile: ResonanceProfile | None
    event: ResonanceEvent | None

    def __post_init__(self) -> None:
        if not isinstance(self.status, ResonancePolicyApplicationStatus):
            raise TypeError("status must be a ResonancePolicyApplicationStatus.")
        if not isinstance(self.proposal, ResonancePolicyProposal):
            raise TypeError("proposal must be a ResonancePolicyProposal.")
        if self.profile is not None and not isinstance(self.profile, ResonanceProfile):
            raise TypeError("profile must be a ResonanceProfile or None.")
        if self.event is not None and not isinstance(self.event, ResonanceEvent):
            raise TypeError("event must be a ResonanceEvent or None.")

        if self.status is ResonancePolicyApplicationStatus.APPLIED:
            if self.proposal.decision is not ResonancePolicyDecision.PROPOSE:
                raise ValueError("APPLIED results require a PROPOSE proposal.")
            if self.profile is None or self.event is None:
                raise ValueError("APPLIED results require a profile and policy event.")
            if (
                self.event.operation is not ResonanceOperation.POLICY_ADJUSTMENT
                or self.profile.identity_type is not IdentityType.HUMAN
                or self.event.identity_type is not IdentityType.HUMAN
                or self.proposal.guild_id is None
                or self.profile.guild_id != self.proposal.guild_id
                or self.profile.user_id != self.proposal.user_id
                or self.event.guild_id != self.proposal.guild_id
                or self.event.user_id != self.proposal.user_id
                or self.event.previous_value != self.proposal.current_value
                or self.event.new_value != self.proposal.proposed_value
                or self.event.revision != self.proposal.current_revision + 1
                or self.profile.revision != self.proposal.current_revision + 1
                or self.event.new_value != self.profile.resonance_value
                or self.event.event_id != self.proposal.signal_id
                or self.event.created_at_utc != self.proposal.evaluated_at_utc
                or self.profile.updated_at_utc != self.proposal.evaluated_at_utc
            ):
                raise ValueError("APPLIED profile and event must match the proposed policy revision.")
        elif self.status is ResonancePolicyApplicationStatus.DRY_RUN:
            if self.proposal.decision is not ResonancePolicyDecision.PROPOSE or self.event is not None:
                raise ValueError("DRY_RUN results require a proposal and no policy event.")
        elif self.status is ResonancePolicyApplicationStatus.NO_CHANGE:
            if self.proposal.decision is not ResonancePolicyDecision.NO_CHANGE or self.event is not None:
                raise ValueError("NO_CHANGE results require a NO_CHANGE proposal and no event.")
        elif self.status is ResonancePolicyApplicationStatus.REJECTED:
            if self.proposal.decision is not ResonancePolicyDecision.REJECT or self.event is not None:
                raise ValueError("REJECTED results require a REJECT proposal and no event.")
        elif self.status is ResonancePolicyApplicationStatus.ALREADY_APPLIED:
            if self.proposal.decision is not ResonancePolicyDecision.PROPOSE:
                raise ValueError("ALREADY_APPLIED results require the original PROPOSE proposal.")
            if (
                self.profile is None
                or self.event is None
                or self.event.operation is not ResonanceOperation.POLICY_ADJUSTMENT
                or self.profile.identity_type is not IdentityType.HUMAN
                or self.event.identity_type is not IdentityType.HUMAN
                or self.proposal.guild_id is None
                or self.event.event_id != self.proposal.signal_id
                or self.profile.guild_id != self.proposal.guild_id
                or self.profile.user_id != self.proposal.user_id
                or self.event.guild_id != self.proposal.guild_id
                or self.event.user_id != self.proposal.user_id
                or self.event.previous_value != self.proposal.current_value
                or self.event.new_value != self.proposal.proposed_value
                or self.event.revision != self.proposal.current_revision + 1
                or self.event.created_at_utc != self.proposal.evaluated_at_utc
                or self.profile.revision < self.event.revision
                or self.profile.updated_at_utc < self.event.created_at_utc
                or (
                    self.profile.revision == self.event.revision
                    and self.profile.resonance_value != self.event.new_value
                )
            ):
                raise ValueError("ALREADY_APPLIED results require the existing profile and policy event.")
        elif self.status is ResonancePolicyApplicationStatus.FROZEN:
            if self.proposal.decision is not ResonancePolicyDecision.PROPOSE or self.event is not None:
                raise ValueError("FROZEN results require a proposal and no policy event.")
        if (
            self.status
            in {
                ResonancePolicyApplicationStatus.DRY_RUN,
                ResonancePolicyApplicationStatus.NO_CHANGE,
                ResonancePolicyApplicationStatus.REJECTED,
                ResonancePolicyApplicationStatus.FROZEN,
            }
            and self.profile is not None
            and (
                self.profile.guild_id != self.proposal.guild_id
                or self.profile.user_id != self.proposal.user_id
                or self.profile.resonance_value != self.proposal.current_value
                or self.profile.revision != self.proposal.current_revision
            )
        ):
            raise ValueError("Unapplied policy results must return the evaluated profile snapshot.")


class ResonancePolicyApplicationError(RuntimeError):
    """Safe, fail-closed application service error."""


class ResonancePolicyCreatorTargetError(ResonancePolicyApplicationError):
    """Raised before persistence when a signal targets the configured Creator."""


class ResonancePolicySignalCollisionError(ResonancePolicyApplicationError):
    """Raised when a signal UUID has already been bound to other immutable audit identity."""


class ResonancePolicyTemporalConflictError(ResonancePolicyApplicationError):
    """Raised when an historical evaluation would read trusted state from its future."""


class ResonancePolicyApplicationService:
    """Apply only trusted signals through the repository's atomic policy API."""

    def __init__(
        self,
        *,
        creator_user_id: str,
        default_human_resonance: int,
        settings: ResonancePolicySettings,
        policy_engine: ResonancePolicyEngine,
        repository: ResonanceRepository,
    ) -> None:
        self._creator_user_id = validate_discord_decimal_id(
            str(creator_user_id), field_name="creator_user_id"
        )
        if type(default_human_resonance) is not int or not 15 <= default_human_resonance <= 80:
            raise ValueError("default_human_resonance must be an integer from 15 through 80.")
        if not isinstance(settings, ResonancePolicySettings):
            raise TypeError("settings must be a ResonancePolicySettings instance.")
        if not isinstance(policy_engine, ResonancePolicyEngine):
            raise TypeError("policy_engine must be a ResonancePolicyEngine instance.")
        if policy_engine.settings != settings:
            raise ValueError("settings must match the immutable policy engine settings.")
        self._default_human_resonance = default_human_resonance
        self._policy_engine = policy_engine
        self._repository = repository

    @property
    def settings(self) -> ResonancePolicySettings:
        """Expose immutable policy mode for safe composition-only gating."""
        return self._policy_engine.settings

    def process_signal(
        self,
        *,
        signal: ResonancePolicySignal,
        evaluated_at_utc: datetime,
    ) -> ResonancePolicyApplicationResult:
        if not isinstance(signal, ResonancePolicySignal):
            raise TypeError("signal must be a ResonancePolicySignal.")
        validate_policy_utc_datetime(evaluated_at_utc, field_name="evaluated_at_utc")
        if signal.guild_id is None:
            raise ResonancePolicyApplicationError("Policy signal application requires a guild.")
        if signal.occurred_at_utc > evaluated_at_utc:
            raise ResonancePolicyApplicationError("Policy signals cannot occur after evaluation.")
        if signal.user_id == self._creator_user_id:
            raise ResonancePolicyCreatorTargetError("Creator resonance cannot be policy adjusted.")
        return self._repository.apply_policy_signal(
            signal=signal,
            evaluated_at_utc=evaluated_at_utc,
            default_human_resonance=self._default_human_resonance,
            policy_engine=self._policy_engine,
        )
