"""Deterministic acceptance matrix for the interpersonal candidate gate."""

from __future__ import annotations

import unittest

from services.persona.resonance_interpersonal_candidate import (
    InterpersonalCandidateDetector,
    InterpersonalCandidateInput,
    InterpersonalCandidateReason,
)


class InterpersonalCandidateDetectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.detector = InterpersonalCandidateDetector(
            ("AMaS", "AMI", "AMa", "米米", "阿米")
        )

    def _detect(
        self,
        text: str,
        *,
        direct_amas_reference: bool = False,
        reply_to_amas: bool = False,
    ):
        return self.detector.detect(
            InterpersonalCandidateInput(
                current_user_message=text,
                current_source_message_id="100",
                direct_amas_reference=direct_amas_reference,
                reply_to_amas=reply_to_amas,
            )
        )

    def test_direct_insult_and_blunt_challenge_are_candidates(self) -> None:
        for text, expected_reason in (
            ("阿米你是不是智障", InterpersonalCandidateReason.TARGETED_HOSTILE_MARKER),
            ("阿米你到底會不會", InterpersonalCandidateReason.TARGETED_CONFRONTATION),
        ):
            with self.subTest(text=text):
                result = self._detect(text)
                self.assertTrue(result.candidate)
                self.assertEqual(result.reason, expected_reason)
                self.assertTrue(result.direct_amas_reference)

    def test_correction_and_code_profanity_are_high_recall_candidates(self) -> None:
        for text, expected_reason in (
            (
                "阿米你剛剛是不是講錯了",
                InterpersonalCandidateReason.TARGETED_CONFRONTATION,
            ),
            (
                "阿米，幹這破 code 到底誰寫的",
                InterpersonalCandidateReason.TARGETED_PROFANITY,
            ),
        ):
            with self.subTest(text=text):
                result = self._detect(text)
                self.assertTrue(result.candidate)
                self.assertEqual(result.reason, expected_reason)

    def test_normal_name_chat_and_gratitude_skip_evaluation(self) -> None:
        for text in ("阿米今天好累", "謝謝阿米", "AMI 這個要怎麼改"):
            with self.subTest(text=text):
                result = self._detect(text)
                self.assertFalse(result.candidate)
                self.assertEqual(
                    result.reason,
                    InterpersonalCandidateReason.NO_EVALUATION_MARKER,
                )
                self.assertTrue(result.direct_amas_reference)

    def test_reply_target_makes_second_person_insult_a_candidate(self) -> None:
        result = self._detect("你是不是智障", reply_to_amas=True)

        self.assertTrue(result.candidate)
        self.assertFalse(result.direct_amas_reference)
        self.assertTrue(result.reply_to_amas)

    def test_obvious_targeted_threat_is_a_candidate(self) -> None:
        result = self._detect("阿米我會殺了你")

        self.assertTrue(result.candidate)
        self.assertEqual(
            result.reason,
            InterpersonalCandidateReason.TARGETED_HOSTILE_MARKER,
        )

    def test_same_insult_like_text_without_target_metadata_is_not_candidate(self) -> None:
        result = self._detect("你是不是智障")

        self.assertFalse(result.candidate)
        self.assertEqual(result.reason, InterpersonalCandidateReason.NO_TARGET_HINT)

    def test_application_direct_reference_hint_uses_configured_names_without_reparse(self) -> None:
        detector = InterpersonalCandidateDetector(("AMaS", "AMI", "AMa", "米米"))
        result = detector.detect(
            InterpersonalCandidateInput(
                current_user_message="阿米你是不是智障",
                direct_amas_reference=True,
            )
        )

        self.assertTrue(result.candidate)
        self.assertTrue(result.direct_amas_reference)
        self.assertEqual(detector.amas_names, ("AMaS", "AMI", "AMa", "米米"))

    def test_gate_contains_no_event_or_delta_authority(self) -> None:
        result = self._detect("阿米你是不是智障")

        self.assertFalse(hasattr(result, "decision"))
        self.assertFalse(hasattr(result, "delta"))
        self.assertFalse(hasattr(result, "policy"))
