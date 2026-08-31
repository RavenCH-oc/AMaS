"""Contract tests for provider-independent interpersonal classifier models."""

from __future__ import annotations

import math
import unittest

import services.persona as persona_package
from services.persona.resonance_interpersonal_models import (
    INTERPERSONAL_MAX_PREVIOUS_EXCHANGES,
    InterpersonalEvaluationInput,
    InterpersonalEventDecision,
    InterpersonalEventEvaluationResult,
    InterpersonalEvidenceExchange,
)


def _exchange(user_id: str, message_id: int) -> InterpersonalEvidenceExchange:
    return InterpersonalEvidenceExchange(
        user_id=user_id,
        user_message_id=str(message_id),
        user_text=f"user-{message_id}",
        amas_text=f"amas-{message_id}",
    )


class InterpersonalModelsTests(unittest.TestCase):
    def test_taxonomy_is_exact_and_contains_no_policy_magnitude(self) -> None:
        self.assertEqual(
            tuple(InterpersonalEventDecision),
            (
                InterpersonalEventDecision.NONE,
                InterpersonalEventDecision.TARGETED_DISRESPECT,
                InterpersonalEventDecision.DIRECT_TARGETED_INSULT,
                InterpersonalEventDecision.SUSTAINED_TARGETED_HOSTILITY,
                InterpersonalEventDecision.REPEATED_BOUNDARY_VIOLATION,
                InterpersonalEventDecision.SEVERE_TARGETED_ABUSE,
            ),
        )
        for decision in InterpersonalEventDecision:
            self.assertIsInstance(decision.value, str)
            self.assertFalse(decision.value.startswith("-"))

    def test_recent_context_filters_other_users_current_response_and_bounds_window(self) -> None:
        recent = (
            _exchange("99", 98),
            _exchange("20", 100),
            _exchange("20", 101),
            _exchange("20", 102),
            _exchange("20", 103),
            _exchange("20", 104),
            InterpersonalEvidenceExchange(
                user_id="20",
                user_message_id="106",
                user_text="current hostile message",
                amas_text="CURRENT AMAS RESPONSE MUST NOT BE EVIDENCE",
            ),
        )

        evaluation_input = InterpersonalEvaluationInput.from_recent_exchanges(
            user_id="20",
            current_user_message="current hostile message",
            current_source_message_id="106",
            direct_amas_reference=True,
            reply_to_amas=False,
            recent_exchanges=recent,
        )

        self.assertEqual(
            tuple(item.user_message_id for item in evaluation_input.preceding_exchanges),
            ("101", "102", "103", "104"),
        )
        self.assertEqual(
            len(evaluation_input.preceding_exchanges),
            INTERPERSONAL_MAX_PREVIOUS_EXCHANGES,
        )
        self.assertNotIn(
            "CURRENT AMAS RESPONSE MUST NOT BE EVIDENCE",
            tuple(item.amas_text for item in evaluation_input.preceding_exchanges),
        )
        self.assertTrue(
            all(item.user_id == "20" for item in evaluation_input.preceding_exchanges)
        )

    def test_direct_context_rejects_other_users_duplicates_and_non_prior_ids(self) -> None:
        for exchanges in (
            (_exchange("99", 100),),
            (_exchange("20", 100), _exchange("20", 100)),
            (_exchange("20", 101), _exchange("20", 100)),
            (_exchange("20", 100), _exchange("20", 106)),
        ):
            with self.subTest(exchanges=exchanges), self.assertRaises(ValueError):
                InterpersonalEvaluationInput(
                    user_id="20",
                    current_user_message="current message",
                    current_source_message_id="106",
                    direct_amas_reference=True,
                    reply_to_amas=False,
                    preceding_exchanges=exchanges,
                )

    def test_result_confidence_is_numeric_finite_and_bounded(self) -> None:
        result = InterpersonalEventEvaluationResult(
            InterpersonalEventDecision.NONE, 0, "106"
        )
        self.assertEqual(result.confidence, 0.0)
        for confidence in (True, "0.5", -0.1, 1.1, math.nan, math.inf, -math.inf):
            with self.subTest(confidence=confidence), self.assertRaises(
                (TypeError, ValueError)
            ):
                InterpersonalEventEvaluationResult(
                    InterpersonalEventDecision.NONE, confidence, "106"  # type: ignore[arg-type]
                )

    def test_persona_package_exports_the_new_isolated_contract(self) -> None:
        self.assertIs(
            persona_package.InterpersonalEventDecision,
            InterpersonalEventDecision,
        )
        self.assertIs(
            persona_package.InterpersonalEvaluationInput,
            InterpersonalEvaluationInput,
        )
