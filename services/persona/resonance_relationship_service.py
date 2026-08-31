"""Gated, restart-safe policy-mode coordination for positive relationship signals."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
import logging
from typing import TYPE_CHECKING, Sequence
from uuid import UUID, uuid5

from services.config_loader import ResonanceRelationshipEvaluationSettings
from services.llm.base import ConversationMessage
from services.llm.provider_errors import ProviderCallNotAttemptedError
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
from services.persona.resonance_models import validate_discord_decimal_id
from services.persona.resonance_relationship_evaluator import (
    RELATIONSHIP_EVALUATOR_VERSION,
    RelationshipEvaluationDecision,
    RelationshipEvaluationResult,
    RelationshipEvidenceExchange,
    RelationshipEvidenceWindow,
    ResonanceRelationshipEvaluator,
)
from services.persona.runtime_context import IdentityType
from services.summary_provider_executor import SummaryProviderCallAttemptedError
from services.token_estimator import TokenEstimator
from services.usage.models import SummaryExecutionContext
from services.usage.summary_usage import SummaryUsageAccountingService

if TYPE_CHECKING:
    from services.persona.resonance_repository import ResonanceRepository
    from services.usage.owner_bypass import UsageAdmissionContext


logger = logging.getLogger(__name__)
_RELATIONSHIP_SIGNAL_NAMESPACE = UUID("bf333e66-8a8a-59c4-952f-8eeb7a3e6ed2")
_OPERATION_TYPE = "resonance_relationship_evaluation"


class RelationshipEvaluationStatus(StrEnum):
    """Content-free outcomes of the optional post-exchange observer."""

    SKIPPED = "SKIPPED"
    NORMAL = "NORMAL"
    PROPOSED = "PROPOSED"
    ACCOUNTING_UNAVAILABLE = "ACCOUNTING_UNAVAILABLE"
    PROVIDER_UNAVAILABLE = "PROVIDER_UNAVAILABLE"


@dataclass(frozen=True, slots=True)
class RelationshipEvaluationObservation:
    """Safe observer output; no message content, prompt, or reasoning survives."""

    status: RelationshipEvaluationStatus
    reason: str
    evaluation: RelationshipEvaluationResult | None = None
    application: ResonancePolicyApplicationResult | None = None


def derive_relationship_signal_id(
    *,
    guild_id: str,
    user_id: str,
    evidence_window_start_message_id: str,
    evidence_window_end_message_id: str,
    signal_type: ResonancePolicySignalType,
) -> str:
    """Derive a UUID5 from contract, scope, boundary IDs, and signal type only."""
    guild_id = validate_discord_decimal_id(guild_id, field_name="guild_id")
    user_id = validate_discord_decimal_id(user_id, field_name="user_id")
    evidence_window_start_message_id = validate_discord_decimal_id(
        evidence_window_start_message_id,
        field_name="evidence_window_start_message_id",
    )
    evidence_window_end_message_id = validate_discord_decimal_id(
        evidence_window_end_message_id,
        field_name="evidence_window_end_message_id",
    )
    if signal_type not in {
        ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED,
        ResonancePolicySignalType.SUSTAINED_COOPERATIVE_INTERACTION,
    }:
        raise ValueError("Relationship evaluation signal type is invalid.")
    return str(
        uuid5(
            _RELATIONSHIP_SIGNAL_NAMESPACE,
            "|".join(
                (
                    RELATIONSHIP_EVALUATOR_VERSION,
                    guild_id,
                    user_id,
                    evidence_window_start_message_id,
                    evidence_window_end_message_id,
                    signal_type.value,
                )
            ),
        )
    )


class ResonanceRelationshipEvaluationService:
    """Own evaluator gating and policy conversion; evaluator itself never sees storage."""

    def __init__(
        self,
        *,
        settings: ResonanceRelationshipEvaluationSettings,
        evaluator: ResonanceRelationshipEvaluator,
        repository: ResonanceRepository,
        application_service: ResonancePolicyApplicationService,
        usage_accounting: SummaryUsageAccountingService,
        token_estimator: TokenEstimator,
        reservation_ttl_seconds: float = 120.0,
    ) -> None:
        if not isinstance(settings, ResonanceRelationshipEvaluationSettings):
            raise TypeError("settings must be ResonanceRelationshipEvaluationSettings.")
        if reservation_ttl_seconds <= 0:
            raise ValueError("reservation_ttl_seconds must be positive.")
        self._settings = settings
        self._evaluator = evaluator
        self._repository = repository
        self._application_service = application_service
        self._usage_accounting = usage_accounting
        self._token_estimator = token_estimator
        self._reservation_ttl_seconds = reservation_ttl_seconds

    async def observe_completed_exchange(
        self,
        *,
        identity_type: IdentityType,
        guild_id: int | None,
        channel_id: int | None,
        user_id: int,
        parent_request_id: str,
        admission: UsageAdmissionContext | None,
        messages: Sequence[ConversationMessage],
        evaluated_at_utc: datetime,
    ) -> RelationshipEvaluationObservation:
        """Evaluate only a successfully appended HUMAN guild exchange, best effort."""
        policy_mode = self._application_service.settings.mode
        observation = await self._observe_completed_exchange(
            identity_type=identity_type,
            guild_id=guild_id,
            channel_id=channel_id,
            user_id=user_id,
            parent_request_id=parent_request_id,
            admission=admission,
            messages=messages,
            evaluated_at_utc=evaluated_at_utc,
        )
        self._log_observation(
            parent_request_id=parent_request_id,
            identity_type=identity_type,
            policy_mode=policy_mode,
            observation=observation,
        )
        return observation

    async def _observe_completed_exchange(
        self,
        *,
        identity_type: IdentityType,
        guild_id: int | None,
        channel_id: int | None,
        user_id: int,
        parent_request_id: str,
        admission: UsageAdmissionContext | None,
        messages: Sequence[ConversationMessage],
        evaluated_at_utc: datetime,
    ) -> RelationshipEvaluationObservation:
        """Execute the bounded observer after the caller records its safe context."""
        validate_policy_utc_datetime(evaluated_at_utc, field_name="evaluated_at_utc")
        if not self._settings.enabled:
            return self._skipped("disabled")
        policy_settings = self._application_service.settings
        if not policy_settings.enabled:
            return self._skipped("policy_disabled")
        if policy_settings.mode not in {"dry_run", "apply"}:
            return self._skipped("observer_requires_dry_run_or_apply")
        if identity_type is not IdentityType.HUMAN:
            return self._skipped("unsupported_identity")
        if guild_id is None or channel_id is None:
            return self._skipped("guild_required")
        exchanges = self._exchanges_for_user(messages, user_id)
        if not exchanges:
            return self._skipped("formal_exchange_required")
        state = self._repository.get_relationship_evaluation_state(
            str(guild_id), str(user_id)
        )
        if state is not None:
            elapsed = (evaluated_at_utc - state.last_evaluated_at_utc).total_seconds()
            if elapsed < self._settings.minimum_interval_seconds:
                return self._skipped("minimum_interval")
            new_exchanges = self._new_exchanges(exchanges, state.last_evaluated_exchange_id)
        else:
            new_exchanges = exchanges
        if len(new_exchanges) < self._settings.minimum_new_exchanges:
            return self._skipped("minimum_new_exchanges")
        window = tuple(exchanges[-self._settings.window_max_exchanges :])
        evidence = RelationshipEvidenceWindow(
            guild_id=str(guild_id),
            user_id=str(user_id),
            exchanges=window,
            evaluated_at_utc=evaluated_at_utc,
        )
        request = self._evaluator.build_request(evidence)
        execution_context = SummaryExecutionContext(
            parent_request_id=parent_request_id,
            operation_index=int(evidence.end_message_id),
            guild_id=guild_id,
            channel_id=channel_id,
            user_id=user_id,
            started_at_utc=evaluated_at_utc,
            admission=admission,
            operation_type=_OPERATION_TYPE,
        )
        reservation = await self._usage_accounting.reserve(
            context=execution_context,
            estimated_input_tokens=(
                self._token_estimator.estimate_text(request.system_prompt or "")
                + self._token_estimator.estimate_text(request.user_text)
            ),
            reserved_output_tokens=96,
            reservation_ttl_seconds=self._reservation_ttl_seconds,
            reservation_now_utc=evaluated_at_utc,
        )
        if not reservation.allowed or reservation.reservation is None:
            return RelationshipEvaluationObservation(
                RelationshipEvaluationStatus.ACCOUNTING_UNAVAILABLE,
                reservation.reason or "usage_admission_denied",
            )
        try:
            claimed = self._repository.claim_relationship_evaluation(
                guild_id=evidence.guild_id,
                user_id=evidence.user_id,
                exchange_id=evidence.end_message_id,
                evaluated_at_utc=evaluated_at_utc,
            )
        except Exception:
            await self._usage_accounting.release(reservation.reservation)
            raise
        if not claimed:
            await self._usage_accounting.release(reservation.reservation)
            return self._skipped("replay_or_concurrent_claim")
        logger.info(
            "event=relationship_evaluation_attempted parent_request_id=%s guild_id=%s "
            "user_id=%s evidence_window_start_message_id=%s "
            "evidence_window_end_message_id=%s exchange_count=%d provider=deepseek.",
            parent_request_id,
            guild_id,
            user_id,
            evidence.start_message_id,
            evidence.end_message_id,
            len(window),
        )
        try:
            run = await self._evaluator.evaluate(evidence=evidence)
        except ProviderCallNotAttemptedError:
            await self._usage_accounting.release(reservation.reservation)
            return RelationshipEvaluationObservation(
                RelationshipEvaluationStatus.PROVIDER_UNAVAILABLE,
                "provider_not_attempted",
            )
        except SummaryProviderCallAttemptedError as error:
            await self._usage_accounting.record_failure_and_release(
                context=execution_context,
                reservation=reservation.reservation,
                model_name="deepseek",
                summarized_message_count=len(window),
                outcome=error.outcome,
                error_category=error.error_category,
                duration_ms=error.duration_ms,
            )
            return RelationshipEvaluationObservation(
                RelationshipEvaluationStatus.PROVIDER_UNAVAILABLE,
                "provider_attempt_failed",
            )
        except Exception as error:
            await self._usage_accounting.release(reservation.reservation)
            logger.error(
                "Relationship evaluator failed error_type=%s guild_id=%s user_id=%s.",
                type(error).__name__, guild_id, user_id,
            )
            return RelationshipEvaluationObservation(
                RelationshipEvaluationStatus.PROVIDER_UNAVAILABLE,
                "provider_or_parse_failure",
            )
        settlement = await self._usage_accounting.commit_success(
            context=execution_context,
            reservation=reservation.reservation,
            result=run.provider_result,
            summarized_message_count=len(window),
        )
        if not settlement.committed:
            return RelationshipEvaluationObservation(
                RelationshipEvaluationStatus.ACCOUNTING_UNAVAILABLE,
                settlement.reason or "usage_settlement_rejected",
                evaluation=run.result,
            )
        logger.info(
            "event=relationship_evaluation_result parent_request_id=%s guild_id=%s "
            "user_id=%s evidence_window_start_message_id=%s "
            "evidence_window_end_message_id=%s decision=%s confidence=%.2f "
            "duration_ms=%s provider=deepseek model=%s.",
            parent_request_id,
            guild_id,
            user_id,
            evidence.start_message_id,
            evidence.end_message_id,
            run.result.decision.value,
            run.result.confidence,
            run.provider_result.duration_ms,
            run.provider_result.model_name,
        )
        if (
            run.result.decision is RelationshipEvaluationDecision.NORMAL_INTERACTION
            or run.result.confidence < self._settings.confidence_threshold
        ):
            return RelationshipEvaluationObservation(
                RelationshipEvaluationStatus.NORMAL,
                "normal_or_below_threshold",
                evaluation=run.result,
            )
        signal_type = {
            RelationshipEvaluationDecision.CONSTRUCTIVE_CORRECTION_ACCEPTED:
                ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED,
            RelationshipEvaluationDecision.SUSTAINED_COOPERATIVE_INTERACTION:
                ResonancePolicySignalType.SUSTAINED_COOPERATIVE_INTERACTION,
        }[run.result.decision]
        signal = ResonancePolicySignal(
            signal_id=derive_relationship_signal_id(
                guild_id=evidence.guild_id,
                user_id=evidence.user_id,
                evidence_window_start_message_id=evidence.start_message_id,
                evidence_window_end_message_id=evidence.end_message_id,
                signal_type=signal_type,
            ),
            guild_id=evidence.guild_id,
            user_id=evidence.user_id,
            signal_type=signal_type,
            source=ResonancePolicySignalSource.SYSTEM_DETERMINISTIC,
            occurred_at_utc=evaluated_at_utc,
        )
        application = self._application_service.process_signal(
            signal=signal, evaluated_at_utc=evaluated_at_utc
        )
        logger.info(
            "event=relationship_evaluation_complete parent_request_id=%s guild_id=%s "
            "user_id=%s evidence_window_start_message_id=%s "
            "evidence_window_end_message_id=%s decision=%s confidence=%.2f "
            "policy_status=%s policy_decision=%s policy_reason=%s effective_delta=%d "
            "provider=deepseek model=%s.",
            parent_request_id,
            guild_id,
            user_id,
            evidence.start_message_id,
            evidence.end_message_id,
            run.result.decision.value,
            run.result.confidence,
            application.status.value, application.proposal.decision.value,
            application.proposal.reason.value, application.proposal.effective_delta,
            run.provider_result.model_name,
        )
        return RelationshipEvaluationObservation(
            RelationshipEvaluationStatus.PROPOSED,
            "policy_processed",
            evaluation=run.result,
            application=application,
        )

    def _log_observation(
        self,
        *,
        parent_request_id: str,
        identity_type: IdentityType,
        policy_mode: str,
        observation: RelationshipEvaluationObservation,
    ) -> None:
        """Emit a bounded outcome record without conversation or evaluator content."""
        evaluation = observation.evaluation
        application = observation.application
        if evaluation is None:
            evaluation_decision = "NONE"
            confidence = "NONE"
            candidate_delta: int | str = "NONE"
        else:
            evaluation_decision = evaluation.decision.value
            confidence = f"{evaluation.confidence:.2f}"
            candidate_delta = (
                0
                if (
                    evaluation.decision is RelationshipEvaluationDecision.NORMAL_INTERACTION
                    or evaluation.confidence < self._settings.confidence_threshold
                )
                else 1
            )
        if application is None:
            policy_status = "NONE"
            policy_decision = "NONE"
            policy_reason = "NONE"
            applied_delta = 0
            profile_revision_after: int | str = "NONE"
        else:
            policy_status = application.status.value
            policy_decision = application.proposal.decision.value
            policy_reason = application.proposal.reason.value
            applied_delta = (
                application.proposal.effective_delta
                if application.status.value == "APPLIED"
                else 0
            )
            profile_revision_after = (
                application.profile.revision
                if application.status.value == "APPLIED" and application.profile is not None
                else "NONE"
            )
        logger.info(
            "event=relationship_evaluation_observed request_id=%s subject_identity=%s "
            "policy_mode=%s observer_status=%s observer_reason=%s "
            "evaluation_decision=%s confidence=%s candidate_delta=%s "
            "policy_status=%s policy_decision=%s policy_reason=%s "
            "applied_delta=%s profile_revision_after=%s.",
            parent_request_id,
            identity_type.value,
            policy_mode,
            observation.status.value,
            observation.reason,
            evaluation_decision,
            confidence,
            candidate_delta,
            policy_status,
            policy_decision,
            policy_reason,
            applied_delta,
            profile_revision_after,
        )

    @staticmethod
    def _exchanges_for_user(
        messages: Sequence[ConversationMessage], user_id: int
    ) -> tuple[RelationshipEvidenceExchange, ...]:
        exchanges: list[RelationshipEvidenceExchange] = []
        for index, message in enumerate(messages[:-1]):
            assistant = messages[index + 1]
            if (
                message.role == "user"
                and message.author_id == user_id
                and message.source_message_id is not None
                and assistant.role == "assistant"
            ):
                exchanges.append(
                    RelationshipEvidenceExchange(
                        message_id=str(message.source_message_id),
                        user_text=message.content,
                        assistant_text=assistant.content,
                    )
                )
        return tuple(exchanges)

    @staticmethod
    def _new_exchanges(
        exchanges: tuple[RelationshipEvidenceExchange, ...], last_id: str
    ) -> tuple[RelationshipEvidenceExchange, ...]:
        """Return exchanges numerically newer than the persisted snowflake.

        Context trimming may remove the watermark exchange itself, so the
        watermark remains a numeric boundary rather than a retained marker.
        """
        watermark = int(validate_discord_decimal_id(last_id, field_name="last_id"))
        return tuple(
            exchange for exchange in exchanges if int(exchange.message_id) > watermark
        )

    @staticmethod
    def _skipped(reason: str) -> RelationshipEvaluationObservation:
        return RelationshipEvaluationObservation(RelationshipEvaluationStatus.SKIPPED, reason)
