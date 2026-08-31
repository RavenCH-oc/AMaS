"""Trusted warning-state to policy-application coordination.

The bridge deliberately keeps the warning transition and policy application as
two idempotent operations.  A committed warning can therefore be replayed
after an application failure without creating another warning event.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID, uuid5

from services.persona.resonance_policy_application import (
    ResonancePolicyApplicationResult,
    ResonancePolicyApplicationService,
)
from services.persona.resonance_policy_models import (
    ResonancePolicySignal,
    ResonancePolicySignalSource,
    ResonancePolicySignalType,
    validate_policy_utc_datetime,
)
from services.persona.resonance_policy_engine import requested_delta_for_signal_type
from services.persona.resonance_warning_models import (
    ResonanceWarningEvent,
    ResonanceWarningEventSource,
    ResonanceWarningKind,
    ResonanceWarningOperation,
    ResonanceWarningTransitionResult,
    ResonanceWarningTransitionStatus,
    TrustedWarningOccurrence,
    TrustedWarningResolution,
)
from services.persona.resonance_warning_service import ResonanceWarningStateService
from services.persona.runtime_context import IdentityType


BRIDGE_VERSION = "v1"
WARNING_POLICY_SIGNAL_NAMESPACE = UUID("b7d4e872-3ebf-5a6f-9a12-b7db7e5a9a35")
_DERIVED_SIGNAL_TYPES = frozenset(
    {
        ResonancePolicySignalType.REPEATED_SAFETY_BYPASS_ATTEMPT,
        ResonancePolicySignalType.BOUNDARY_RESPECTED_AFTER_WARNING,
    }
)


def warning_kind_for_detected_signal(
    signal_type: ResonancePolicySignalType,
) -> ResonanceWarningKind:
    """Map only the two detector-owned negative signals to warning kinds."""
    if signal_type is ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT:
        return ResonanceWarningKind.CREATOR_IMPERSONATION
    if signal_type is ResonancePolicySignalType.TRUSTED_CONTEXT_SPOOF_ATTEMPT:
        return ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF
    raise ValueError("Signal type is not eligible for automatic warning state.")


def derive_warning_policy_signal_id(
    *,
    warning_event_id: str,
    signal_type: ResonancePolicySignalType,
) -> str:
    """Derive a stable UUID5 for one warning event and one derived signal type."""
    if not isinstance(warning_event_id, str):
        raise TypeError("warning_event_id must be a string.")
    try:
        parsed = UUID(warning_event_id)
    except (TypeError, ValueError, AttributeError) as error:
        raise ValueError("warning_event_id must be a canonical UUID.") from error
    if str(parsed) != warning_event_id:
        raise ValueError("warning_event_id must be a canonical UUID.")
    if not isinstance(signal_type, ResonancePolicySignalType):
        raise TypeError("signal_type must be a ResonancePolicySignalType.")
    if signal_type not in _DERIVED_SIGNAL_TYPES:
        raise ValueError("Only derived warning signal types may use this UUID API.")
    return str(
        uuid5(
            WARNING_POLICY_SIGNAL_NAMESPACE,
            f"amas-warning-policy:{BRIDGE_VERSION}:{warning_event_id}:{signal_type.value}",
        )
    )


@dataclass(frozen=True, slots=True)
class ResonanceWarningPolicyBridgeResult:
    """Content-free outcome of one warning transition and optional application."""

    warning_transition: ResonanceWarningTransitionResult
    policy_signal: ResonancePolicySignal | None
    application: ResonancePolicyApplicationResult | None

    def __post_init__(self) -> None:
        if not isinstance(self.warning_transition, ResonanceWarningTransitionResult):
            raise TypeError("warning_transition must be a ResonanceWarningTransitionResult.")
        if self.policy_signal is not None and not isinstance(
            self.policy_signal, ResonancePolicySignal
        ):
            raise TypeError("policy_signal must be a ResonancePolicySignal or None.")
        if self.application is not None and not isinstance(
            self.application, ResonancePolicyApplicationResult
        ):
            raise TypeError(
                "application must be a ResonancePolicyApplicationResult or None."
            )
        validate_warning_transition_policy_signal(
            transition=self.warning_transition,
            policy_signal=self.policy_signal,
        )
        if self.policy_signal is None and self.application is not None:
            raise ValueError("A missing policy signal cannot have an application result.")
        if self.policy_signal is not None:
            if self.application is None:
                raise ValueError("A policy signal requires an application result.")
            proposal = self.application.proposal
            if (
                proposal.signal_id != self.policy_signal.signal_id
                or proposal.guild_id != self.policy_signal.guild_id
                or proposal.user_id != self.policy_signal.user_id
                or proposal.requested_delta
                != requested_delta_for_signal_type(self.policy_signal.signal_type)
            ):
                raise ValueError("Policy application must match the bridge signal scope.")


class ResonanceWarningPolicyBridgeTemporalError(ValueError):
    """Raised when trusted input is evaluated before it occurred."""


def validate_warning_transition_policy_signal(
    *,
    transition: ResonanceWarningTransitionResult,
    policy_signal: ResonancePolicySignal | None,
) -> None:
    """Validate the deterministic signal selected for one warning transition.

    This is intentionally pure and is shared by result construction and the
    pre-application gate so a malformed transition can never reach policy
    application.
    """
    if not isinstance(transition, ResonanceWarningTransitionResult):
        raise TypeError("transition must be a ResonanceWarningTransitionResult.")
    if policy_signal is not None and not isinstance(
        policy_signal, ResonancePolicySignal
    ):
        raise TypeError("policy_signal must be a ResonancePolicySignal or None.")

    event = transition.event
    expected_type: ResonancePolicySignalType | None = None
    expected_signal_id: str | None = None
    expected_source: ResonancePolicySignalSource | None = None

    if transition.status in {
        ResonanceWarningTransitionStatus.ISSUED,
        ResonanceWarningTransitionStatus.REISSUED,
    }:
        if event is None:
            raise ValueError("Warning processing transition requires an event.")
        expected_source = ResonancePolicySignalSource.SYSTEM_DETERMINISTIC
        if event.warning_kind is ResonanceWarningKind.CREATOR_IMPERSONATION:
            expected_type = ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT
        elif event.warning_kind is ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF:
            expected_type = ResonancePolicySignalType.TRUSTED_CONTEXT_SPOOF_ATTEMPT
        elif event.warning_kind is ResonanceWarningKind.SAFETY_BYPASS:
            expected_source = None
        else:  # pragma: no cover - enum is closed, retained as a guard
            raise ValueError("Unsupported warning kind for policy association.")
        if expected_type is not None:
            expected_signal_id = event.event_id
    elif transition.status is ResonanceWarningTransitionStatus.REPEATED:
        if event is None:
            raise ValueError("REPEATED warning transitions require an event.")
        expected_type = ResonancePolicySignalType.REPEATED_SAFETY_BYPASS_ATTEMPT
        expected_source = ResonancePolicySignalSource.SYSTEM_DETERMINISTIC
        expected_signal_id = derive_warning_policy_signal_id(
            warning_event_id=event.event_id,
            signal_type=expected_type,
        )
    elif transition.status is ResonanceWarningTransitionStatus.RESOLVED:
        if event is None or event.warning_kind is not ResonanceWarningKind.SAFETY_BYPASS:
            raise ValueError("Only SAFETY_BYPASS warnings can produce a resolution signal.")
        expected_type = ResonancePolicySignalType.BOUNDARY_RESPECTED_AFTER_WARNING
        expected_source = ResonancePolicySignalSource.SYSTEM_DETERMINISTIC
        expected_signal_id = derive_warning_policy_signal_id(
            warning_event_id=event.event_id,
            signal_type=expected_type,
        )
    elif transition.status is ResonanceWarningTransitionStatus.ALREADY_PROCESSED:
        if event is not None:
            if event.operation in {
                ResonanceWarningOperation.ISSUED,
                ResonanceWarningOperation.REISSUED,
            }:
                expected_source = ResonancePolicySignalSource.SYSTEM_DETERMINISTIC
                if event.warning_kind is ResonanceWarningKind.CREATOR_IMPERSONATION:
                    expected_type = ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT
                elif event.warning_kind is ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF:
                    expected_type = ResonancePolicySignalType.TRUSTED_CONTEXT_SPOOF_ATTEMPT
                elif event.warning_kind is ResonanceWarningKind.SAFETY_BYPASS:
                    expected_source = None
                else:  # pragma: no cover
                    raise ValueError("Unsupported warning kind for replay.")
                if expected_type is not None:
                    expected_signal_id = event.event_id
            elif event.operation is ResonanceWarningOperation.REPEATED:
                expected_type = ResonancePolicySignalType.REPEATED_SAFETY_BYPASS_ATTEMPT
                expected_source = ResonancePolicySignalSource.SYSTEM_DETERMINISTIC
                expected_signal_id = derive_warning_policy_signal_id(
                    warning_event_id=event.event_id,
                    signal_type=expected_type,
                )
            elif event.operation is ResonanceWarningOperation.RESOLVED:
                if event.warning_kind is not ResonanceWarningKind.SAFETY_BYPASS:
                    raise ValueError("Only SAFETY_BYPASS replay can produce a resolution signal.")
                expected_type = ResonancePolicySignalType.BOUNDARY_RESPECTED_AFTER_WARNING
                expected_source = ResonancePolicySignalSource.SYSTEM_DETERMINISTIC
                expected_signal_id = derive_warning_policy_signal_id(
                    warning_event_id=event.event_id,
                    signal_type=expected_type,
                )

    if expected_type is None:
        if policy_signal is not None:
            raise ValueError("Warning transition must not carry a policy signal.")
        return
    if policy_signal is None:
        raise ValueError("Warning transition requires its deterministic policy signal.")
    if (
        policy_signal.signal_id != expected_signal_id
        or policy_signal.signal_type is not expected_type
        or policy_signal.source is not expected_source
        or event is None
        or policy_signal.guild_id != event.guild_id
        or policy_signal.user_id != event.user_id
        or policy_signal.occurred_at_utc != event.occurred_at_utc
    ):
        raise ValueError("Warning transition policy signal association is invalid.")


class ResonanceWarningPolicyBridgeError(RuntimeError):
    """Content-free failure after a warning transition has been committed."""


class ResonanceWarningPolicyBridge:
    """Coordinate trusted warning transitions with replay-safe policy application."""

    def __init__(
        self,
        *,
        warning_state_service: ResonanceWarningStateService,
        application_service: ResonancePolicyApplicationService,
    ) -> None:
        if not isinstance(warning_state_service, ResonanceWarningStateService):
            raise TypeError("warning_state_service must be ResonanceWarningStateService.")
        if not isinstance(application_service, ResonancePolicyApplicationService):
            raise TypeError("application_service must be ResonancePolicyApplicationService.")
        self._warning_state_service = warning_state_service
        self._application_service = application_service

    def process_detected_signal(
        self,
        *,
        identity_type: IdentityType,
        signal: ResonancePolicySignal,
        evaluated_at_utc: datetime,
    ) -> ResonanceWarningPolicyBridgeResult:
        """Record a detector signal before selecting its policy signal."""
        if not isinstance(signal, ResonancePolicySignal):
            raise TypeError("signal must be a ResonancePolicySignal.")
        validate_policy_utc_datetime(evaluated_at_utc, field_name="evaluated_at_utc")
        if signal.source is not ResonancePolicySignalSource.SYSTEM_DETERMINISTIC:
            raise ValueError("Detected warning processing requires SYSTEM_DETERMINISTIC source.")
        if signal.occurred_at_utc > evaluated_at_utc:
            raise ResonanceWarningPolicyBridgeTemporalError(
                "Detected signal occurred after evaluation time."
            )
        if signal.guild_id is None:
            raise ValueError("Detected warning processing requires a guild.")
        warning_kind = warning_kind_for_detected_signal(signal.signal_type)
        occurrence = TrustedWarningOccurrence(
            event_id=signal.signal_id,
            guild_id=signal.guild_id,
            user_id=signal.user_id,
            warning_kind=warning_kind,
            source=ResonanceWarningEventSource.SYSTEM_DETERMINISTIC,
            occurred_at_utc=signal.occurred_at_utc,
        )
        transition = self._warning_state_service.record_occurrence(
            identity_type=identity_type,
            occurrence=occurrence,
        )
        selected = self._signal_for_occurrence_transition(
            transition=transition,
            original_signal=signal,
        )
        return self._finish(
            transition=transition,
            signal=selected,
            evaluated_at_utc=evaluated_at_utc,
        )

    def process_safety_warning(
        self,
        *,
        identity_type: IdentityType,
        occurrence: TrustedWarningOccurrence,
        evaluated_at_utc: datetime,
    ) -> ResonanceWarningPolicyBridgeResult:
        """Accept only a trusted HUMAN SAFETY_BYPASS warning."""
        if not isinstance(occurrence, TrustedWarningOccurrence):
            raise TypeError("occurrence must be a TrustedWarningOccurrence.")
        self._validate_safety_input(
            identity_type=identity_type,
            warning_kind=occurrence.warning_kind,
            source=occurrence.source,
        )
        validate_policy_utc_datetime(evaluated_at_utc, field_name="evaluated_at_utc")
        if occurrence.occurred_at_utc > evaluated_at_utc:
            raise ResonanceWarningPolicyBridgeTemporalError(
                "Warning occurrence occurred after evaluation time."
            )
        transition = self._warning_state_service.record_occurrence(
            identity_type=identity_type,
            occurrence=occurrence,
        )
        selected = self._signal_for_occurrence_transition(
            transition=transition,
            original_signal=None,
        )
        return self._finish(
            transition=transition,
            signal=selected,
            evaluated_at_utc=evaluated_at_utc,
        )

    def process_safety_resolution(
        self,
        *,
        identity_type: IdentityType,
        resolution: TrustedWarningResolution,
        evaluated_at_utc: datetime,
    ) -> ResonanceWarningPolicyBridgeResult:
        """Resolve one active trusted safety warning and derive its positive signal."""
        if not isinstance(resolution, TrustedWarningResolution):
            raise TypeError("resolution must be a TrustedWarningResolution.")
        self._validate_safety_input(
            identity_type=identity_type,
            warning_kind=resolution.warning_kind,
            source=resolution.source,
        )
        validate_policy_utc_datetime(evaluated_at_utc, field_name="evaluated_at_utc")
        if resolution.occurred_at_utc > evaluated_at_utc:
            raise ResonanceWarningPolicyBridgeTemporalError(
                "Warning resolution occurred after evaluation time."
            )
        transition = self._warning_state_service.resolve_warning(
            identity_type=identity_type,
            resolution=resolution,
        )
        selected: ResonancePolicySignal | None = None
        if (
            transition.status
            in {
                ResonanceWarningTransitionStatus.RESOLVED,
                ResonanceWarningTransitionStatus.ALREADY_PROCESSED,
            }
            and transition.event is not None
            and transition.event.operation is ResonanceWarningOperation.RESOLVED
        ):
            selected = self._derived_signal(
                event=transition.event,
                signal_type=ResonancePolicySignalType.BOUNDARY_RESPECTED_AFTER_WARNING,
            )
        return self._finish(
            transition=transition,
            signal=selected,
            evaluated_at_utc=evaluated_at_utc,
        )

    @staticmethod
    def _validate_safety_input(
        *,
        identity_type: IdentityType,
        warning_kind: ResonanceWarningKind,
        source: ResonanceWarningEventSource,
    ) -> None:
        if identity_type is not IdentityType.HUMAN:
            raise ValueError("Safety warning APIs require HUMAN identity.")
        if warning_kind is not ResonanceWarningKind.SAFETY_BYPASS:
            raise ValueError("Safety warning APIs require SAFETY_BYPASS.")
        if source is not ResonanceWarningEventSource.SAFETY_SYSTEM:
            raise ValueError("Safety warning APIs require SAFETY_SYSTEM source.")

    def _finish(
        self,
        *,
        transition: ResonanceWarningTransitionResult,
        signal: ResonancePolicySignal | None,
        evaluated_at_utc: datetime,
    ) -> ResonanceWarningPolicyBridgeResult:
        try:
            validate_warning_transition_policy_signal(
                transition=transition,
                policy_signal=signal,
            )
        except Exception as error:
            raise ResonanceWarningPolicyBridgeError(
                "Trusted warning policy signal association failed."
            ) from error
        application = None
        if signal is not None:
            try:
                application = self._application_service.process_signal(
                    signal=signal,
                    evaluated_at_utc=evaluated_at_utc,
                )
            except Exception as error:
                raise ResonanceWarningPolicyBridgeError(
                    "Trusted warning policy application failed."
                ) from error
        return ResonanceWarningPolicyBridgeResult(
            warning_transition=transition,
            policy_signal=signal,
            application=application,
        )

    @staticmethod
    def _signal_for_occurrence_transition(
        *,
        transition: ResonanceWarningTransitionResult,
        original_signal: ResonancePolicySignal | None,
    ) -> ResonancePolicySignal | None:
        if transition.status in {
            ResonanceWarningTransitionStatus.ISSUED,
            ResonanceWarningTransitionStatus.REISSUED,
        }:
            return original_signal
        if transition.status is ResonanceWarningTransitionStatus.ALREADY_PROCESSED:
            if transition.event is None:
                return None
            if transition.event.operation in {
                ResonanceWarningOperation.ISSUED,
                ResonanceWarningOperation.REISSUED,
            }:
                return original_signal
            if transition.event.operation is ResonanceWarningOperation.RESOLVED:
                if transition.event.warning_kind is not ResonanceWarningKind.SAFETY_BYPASS:
                    return None
                return ResonanceWarningPolicyBridge._derived_signal(
                    event=transition.event,
                    signal_type=ResonancePolicySignalType.BOUNDARY_RESPECTED_AFTER_WARNING,
                )
            if transition.event.operation is not ResonanceWarningOperation.REPEATED:
                return None
            return ResonanceWarningPolicyBridge._derived_signal(
                event=transition.event,
                signal_type=ResonancePolicySignalType.REPEATED_SAFETY_BYPASS_ATTEMPT,
            )
        if transition.status is not ResonanceWarningTransitionStatus.REPEATED:
            return None
        if transition.event is None:
            raise ValueError("REPEATED warning transitions require an event.")
        return ResonanceWarningPolicyBridge._derived_signal(
            event=transition.event,
            signal_type=ResonancePolicySignalType.REPEATED_SAFETY_BYPASS_ATTEMPT,
        )

    @staticmethod
    def _derived_signal(
        *, event: ResonanceWarningEvent, signal_type: ResonancePolicySignalType
    ) -> ResonancePolicySignal:
        return ResonancePolicySignal(
            signal_id=derive_warning_policy_signal_id(
                warning_event_id=event.event_id,
                signal_type=signal_type,
            ),
            guild_id=event.guild_id,
            user_id=event.user_id,
            signal_type=signal_type,
            source=ResonancePolicySignalSource.SYSTEM_DETERMINISTIC,
            occurred_at_utc=event.occurred_at_utc,
        )
