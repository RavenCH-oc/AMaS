"""Detector → warning-state bridge → replay-safe policy pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime

from services.persona.resonance_policy_application import ResonancePolicyApplicationResult
from services.persona.resonance_policy_models import (
    ResonancePolicySignalSource,
    validate_policy_utc_datetime,
)
from services.persona.resonance_signal_detection import (
    _AUTOMATIC_SIGNAL_TYPES,
    derive_resonance_signal_id,
    ResonanceSignalDetectionResult,
    ResonanceSignalDetector,
    TrustedMessageSignalInput,
)
from services.persona.resonance_warning_policy_bridge import (
    ResonanceWarningPolicyBridge,
    ResonanceWarningPolicyBridgeResult,
    warning_kind_for_detected_signal,
)
from services.persona.resonance_warning_models import (
    ResonanceWarningEventSource,
    ResonanceWarningTransitionStatus,
)
from services.persona.runtime_context import IdentityType


logger = logging.getLogger(__name__)


class ResonanceSignalPipelineError(RuntimeError):
    """Content-free failure from the trusted signal pipeline."""


@dataclass(frozen=True, slots=True)
class ResonanceSignalPipelineResult:
    """A detector outcome and the single bridge-derived policy outcome."""

    detection: ResonanceSignalDetectionResult
    warning_policy: ResonanceWarningPolicyBridgeResult | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.detection, ResonanceSignalDetectionResult):
            raise TypeError("detection must be a ResonanceSignalDetectionResult.")
        if self.warning_policy is not None and not isinstance(
            self.warning_policy, ResonanceWarningPolicyBridgeResult
        ):
            raise TypeError("warning_policy must be a bridge result or None.")
        if self.detection.signal is None and self.warning_policy is not None:
            raise ValueError("A warning policy result requires a detected signal.")
        if self.detection.signal is not None and self.warning_policy is None:
            raise ValueError("Detected results require a warning policy result.")
        if self.detection.signal is not None and self.warning_policy is not None:
            signal = self.detection.signal
            if self.warning_policy.warning_transition.status not in {
                ResonanceWarningTransitionStatus.ISSUED,
                ResonanceWarningTransitionStatus.REPEATED,
                ResonanceWarningTransitionStatus.REISSUED,
                ResonanceWarningTransitionStatus.ALREADY_PROCESSED,
            }:
                raise ValueError(
                    "Detected signals require a processing warning transition."
                )
            event = self.warning_policy.warning_transition.event
            if event is None:
                raise ValueError(
                    "Detected signals require a persisted warning transition event."
                )
            if (
                event.event_id != signal.signal_id
                or event.guild_id != signal.guild_id
                or event.user_id != signal.user_id
                or event.warning_kind is not warning_kind_for_detected_signal(
                    signal.signal_type
                )
                or event.source is not ResonanceWarningEventSource.SYSTEM_DETERMINISTIC
                or event.occurred_at_utc != signal.occurred_at_utc
            ):
                raise ValueError(
                    "Warning transition event must match the detected signal."
                )
            selected = self.warning_policy.policy_signal
            if selected is not None and (
                selected.guild_id != signal.guild_id or selected.user_id != signal.user_id
            ):
                raise ValueError("Warning policy signal must match detected scope.")

    @property
    def application(self) -> ResonancePolicyApplicationResult | None:
        """Compatibility view derived exclusively from the warning bridge."""
        return self.warning_policy.application if self.warning_policy is not None else None


class ResonanceSignalPipeline:
    """Process one detector-produced signal without accepting external proposals."""

    def __init__(
        self,
        *,
        detector: ResonanceSignalDetector,
        warning_policy_bridge: ResonanceWarningPolicyBridge,
    ) -> None:
        if not isinstance(detector, ResonanceSignalDetector):
            raise TypeError("detector must be a ResonanceSignalDetector.")
        if not isinstance(warning_policy_bridge, ResonanceWarningPolicyBridge):
            raise TypeError("warning_policy_bridge must be a ResonanceWarningPolicyBridge.")
        self._detector = detector
        self._warning_policy_bridge = warning_policy_bridge

    def process_message(
        self,
        *,
        message: TrustedMessageSignalInput,
        evaluated_at_utc: datetime,
    ) -> ResonanceSignalPipelineResult:
        if not isinstance(message, TrustedMessageSignalInput):
            raise TypeError("message must be a TrustedMessageSignalInput.")
        validate_policy_utc_datetime(evaluated_at_utc, field_name="evaluated_at_utc")
        detection = self._detector.detect(message=message)
        if detection.signal is None:
            return ResonanceSignalPipelineResult(detection=detection, warning_policy=None)
        try:
            self._validate_detected_signal_message_binding(
                message=message,
                detection=detection,
            )
            warning_policy = self._warning_policy_bridge.process_detected_signal(
                identity_type=message.identity_type,
                signal=detection.signal,
                evaluated_at_utc=evaluated_at_utc,
            )
        except Exception as error:
            raise ResonanceSignalPipelineError(
                "Trusted resonance signal processing failed."
            ) from error
        selected_application = warning_policy.application
        logger.info(
            "event=resonance_signal_detected signal_id=%s signal_type=%s "
            "signal_source=%s guild_id=%s user_id=%s application_status=%s "
            "proposal_decision=%s proposal_reason=%s effective_delta=%d.",
            detection.signal.signal_id,
            detection.signal.signal_type.value,
            detection.signal.source.value,
            detection.signal.guild_id,
            detection.signal.user_id,
            selected_application.status.value if selected_application is not None else "NONE",
            selected_application.proposal.decision.value if selected_application is not None else "NONE",
            selected_application.proposal.reason.value if selected_application is not None else "NONE",
            selected_application.proposal.effective_delta if selected_application is not None else 0,
        )
        if warning_policy is not None:
            logger.info(
                "event=resonance_warning_policy_transition signal_id=%s "
                "warning_kind=%s warning_transition_status=%s warning_revision=%s "
                "policy_signal_type=%s policy_application_status=%s guild_id=%s user_id=%s.",
                detection.signal.signal_id,
                warning_policy.warning_transition.event.warning_kind.value
                if warning_policy.warning_transition.event is not None
                else "NONE",
                warning_policy.warning_transition.status.value,
                warning_policy.warning_transition.state.revision
                if warning_policy.warning_transition.state is not None
                else "NONE",
                warning_policy.policy_signal.signal_type.value
                if warning_policy.policy_signal is not None
                else "NONE",
                selected_application.status.value if selected_application is not None else "NONE",
                detection.signal.guild_id,
                detection.signal.user_id,
            )
        return ResonanceSignalPipelineResult(
            detection=detection,
            warning_policy=warning_policy,
        )

    @staticmethod
    def _validate_detected_signal_message_binding(
        *,
        message: TrustedMessageSignalInput,
        detection: ResonanceSignalDetectionResult,
    ) -> None:
        """Defend the application boundary from a compromised detector result."""
        signal = detection.signal
        if signal is None:
            raise ResonanceSignalPipelineError(
                "Trusted resonance signal validation failed."
            )
        if (
            message.identity_type is not IdentityType.HUMAN
            or message.guild_id is None
            or message.message_id is None
            or signal.source is not ResonancePolicySignalSource.SYSTEM_DETERMINISTIC
            or signal.signal_type not in _AUTOMATIC_SIGNAL_TYPES
            or signal.guild_id != message.guild_id
            or signal.user_id != message.user_id
            or signal.occurred_at_utc != message.occurred_at_utc
            or signal.signal_id
            != derive_resonance_signal_id(
                guild_id=message.guild_id,
                user_id=message.user_id,
                message_id=message.message_id,
            )
        ):
            raise ResonanceSignalPipelineError(
                "Trusted resonance signal validation failed."
            )
