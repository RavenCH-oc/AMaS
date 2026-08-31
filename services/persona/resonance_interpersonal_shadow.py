"""Shadow-only runtime orchestration for interpersonal event classification."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from services.addressing import AddressingContext, TriggerSource
from services.llm.base import ConversationMessage
from services.persona.resonance_interpersonal_candidate import (
    InterpersonalCandidateDetector,
    InterpersonalCandidateInput,
    InterpersonalCandidateResult,
)
from services.persona.resonance_interpersonal_evaluator import (
    ResonanceInterpersonalEventEvaluator,
)
from services.persona.resonance_interpersonal_models import (
    INTERPERSONAL_EXCHANGE_TEXT_MAX_CHARS,
    InterpersonalEvaluationInput,
    InterpersonalEventDecision,
    InterpersonalEventEvaluationResult,
    InterpersonalEvidenceExchange,
)
from services.persona.resonance_models import validate_discord_decimal_id


class InterpersonalTargetSource(StrEnum):
    """Trusted Discord/application target source retained for shadow telemetry."""

    NONE = "none"
    DIRECT_NAME = "direct_name"
    MENTION = "mention"
    REPLY = "reply"


@dataclass(frozen=True, slots=True)
class InterpersonalShadowObservation:
    """Content-free output from one non-authoritative classifier observation."""

    candidate: InterpersonalCandidateResult
    target_source: InterpersonalTargetSource
    evaluator_invoked: bool
    evaluation: InterpersonalEventEvaluationResult

    def __post_init__(self) -> None:
        if not isinstance(self.candidate, InterpersonalCandidateResult):
            raise TypeError("candidate must be an InterpersonalCandidateResult.")
        if not isinstance(self.target_source, InterpersonalTargetSource):
            raise TypeError("target_source must be an InterpersonalTargetSource.")
        if type(self.evaluator_invoked) is not bool:
            raise TypeError("evaluator_invoked must be a boolean.")
        if not isinstance(self.evaluation, InterpersonalEventEvaluationResult):
            raise TypeError("evaluation must be an InterpersonalEventEvaluationResult.")
        if self.evaluation.source_message_id != self.candidate.source_message_id:
            raise ValueError("Shadow evaluation source ID must match the candidate source ID.")
        if self.candidate.candidate != self.evaluator_invoked:
            raise ValueError("Only candidates may invoke the interpersonal evaluator.")
        if not self.evaluator_invoked and (
            self.evaluation.decision is not InterpersonalEventDecision.NONE
            or self.evaluation.confidence != 0.0
        ):
            raise ValueError("Skipped shadow evaluations must fail closed to NONE/0.0.")


class ResonanceInterpersonalShadowService:
    """Run the B2 classifier after a successful text exchange without mutation."""

    def __init__(
        self,
        *,
        candidate_detector: InterpersonalCandidateDetector,
        evaluator: ResonanceInterpersonalEventEvaluator,
    ) -> None:
        if not isinstance(candidate_detector, InterpersonalCandidateDetector):
            raise TypeError("candidate_detector must be an InterpersonalCandidateDetector.")
        if not isinstance(evaluator, ResonanceInterpersonalEventEvaluator):
            raise TypeError("evaluator must be a ResonanceInterpersonalEventEvaluator.")
        self._candidate_detector = candidate_detector
        self._evaluator = evaluator

    async def observe_completed_exchange(
        self,
        *,
        user_id: int,
        current_user_message: str,
        current_source_message_id: int,
        addressing_context: AddressingContext,
        messages: Sequence[ConversationMessage],
    ) -> InterpersonalShadowObservation:
        """Classify one current message with at most four preceding user/AMaS pairs.

        This method deliberately has no persistence, policy, freeze, or manual-set
        dependency.  The caller invokes it only after the normal text exchange has
        already completed successfully.
        """
        if type(user_id) is not int or user_id <= 0:
            raise ValueError("user_id must be a positive integer.")
        if type(current_source_message_id) is not int or current_source_message_id <= 0:
            raise ValueError("current_source_message_id must be a positive integer.")
        if not isinstance(current_user_message, str) or not current_user_message.strip():
            raise ValueError("current_user_message must be a non-blank string.")
        if not isinstance(addressing_context, AddressingContext):
            raise TypeError("addressing_context must be an AddressingContext.")
        if addressing_context.requester.user_id != user_id:
            raise ValueError("Addressing requester must match the current user.")
        if not isinstance(messages, Sequence) or not all(
            isinstance(message, ConversationMessage) for message in messages
        ):
            raise TypeError("messages must be ConversationMessage values.")

        target_source, direct_reference, reply_to_amas = self._target_hints(
            addressing_context
        )
        source_message_id = str(current_source_message_id)
        candidate = self._candidate_detector.detect(
            InterpersonalCandidateInput(
                current_user_message=current_user_message,
                current_source_message_id=source_message_id,
                direct_amas_reference=direct_reference,
                reply_to_amas=reply_to_amas,
            )
        )
        if target_source is InterpersonalTargetSource.NONE and candidate.direct_amas_reference:
            # The detector's name matcher was initialized from the exact existing
            # runtime trigger tuple; retain that authority as a direct-name source.
            target_source = InterpersonalTargetSource.DIRECT_NAME
        if not candidate.candidate:
            return InterpersonalShadowObservation(
                candidate=candidate,
                target_source=target_source,
                evaluator_invoked=False,
                evaluation=self._fallback(source_message_id),
            )

        evaluation_input = InterpersonalEvaluationInput.from_recent_exchanges(
            user_id=str(user_id),
            current_user_message=current_user_message,
            current_source_message_id=source_message_id,
            direct_amas_reference=candidate.direct_amas_reference,
            reply_to_amas=candidate.reply_to_amas,
            recent_exchanges=self._preceding_exchanges(
                messages=messages,
                user_id=user_id,
                current_source_message_id=current_source_message_id,
            ),
        )
        run = await self._evaluator.evaluate(evaluation_input=evaluation_input)
        return InterpersonalShadowObservation(
            candidate=candidate,
            target_source=target_source,
            evaluator_invoked=True,
            evaluation=run.result,
        )

    @staticmethod
    def _target_hints(
        addressing_context: AddressingContext,
    ) -> tuple[InterpersonalTargetSource, bool, bool]:
        """Map existing Discord-backed addressing facts without display-name trust."""
        sources = frozenset(addressing_context.trigger_sources)
        mentioned = (
            TriggerSource.DIRECT_SELF_MENTION in sources
            or addressing_context.explicit_self_mentioned
        )
        replied = TriggerSource.REPLY_TO_SELF in sources
        named = bool(
            {
                TriggerSource.DIRECT_SELF_TEXT_ALIAS,
                TriggerSource.LEGACY_CONTAINS_SELF_ALIAS,
            }.intersection(sources)
        )
        if mentioned:
            return InterpersonalTargetSource.MENTION, True, replied
        if replied:
            return InterpersonalTargetSource.REPLY, named, True
        if named:
            return InterpersonalTargetSource.DIRECT_NAME, True, False
        return InterpersonalTargetSource.NONE, False, False

    @staticmethod
    def _preceding_exchanges(
        *,
        messages: Sequence[ConversationMessage],
        user_id: int,
        current_source_message_id: int,
    ) -> tuple[InterpersonalEvidenceExchange, ...]:
        """Extract only prior same-user/assistant pairs, excluding the current pair."""
        exchanges: list[InterpersonalEvidenceExchange] = []
        text_limit = INTERPERSONAL_EXCHANGE_TEXT_MAX_CHARS // 2
        for index, user_message in enumerate(messages[:-1]):
            amas_message = messages[index + 1]
            source_message_id = user_message.source_message_id
            if (
                user_message.role != "user"
                or user_message.author_id != user_id
                or type(source_message_id) is not int
                or source_message_id <= 0
                or source_message_id >= current_source_message_id
                or amas_message.role != "assistant"
                or not user_message.content.strip()
                or not amas_message.content.strip()
            ):
                continue
            exchanges.append(
                InterpersonalEvidenceExchange(
                    user_id=str(user_id),
                    user_message_id=str(source_message_id),
                    user_text=user_message.content[:text_limit],
                    amas_text=amas_message.content[:text_limit],
                )
            )
        return tuple(exchanges[-4:])

    @staticmethod
    def _fallback(source_message_id: str) -> InterpersonalEventEvaluationResult:
        return InterpersonalEventEvaluationResult(
            decision=InterpersonalEventDecision.NONE,
            confidence=0.0,
            source_message_id=validate_discord_decimal_id(
                source_message_id, field_name="source_message_id"
            ),
        )
