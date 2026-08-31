"""Offline tests for program-owned external research source finalization."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from services.external_research import (
    ExternalResearchAnswerFinalizationError,
    ExternalResearchAnswerFinalizer,
    ExternalResearchEvidence,
    ExternalResearchSource,
)


def evidence(*source_ids: str) -> ExternalResearchEvidence:
    return ExternalResearchEvidence(
        grounded_text="Synthetic grounded evidence.",
        sources=tuple(
            ExternalResearchSource(
                presentation_id=source_id,
                uri=f"https://example.test/{source_id.lower()}",
            )
            for source_id in source_ids
        ),
        citations=(),
        research_provider="fake",
        research_model="fake-model",
        research_queries=("synthetic query",),
        searched_at=datetime(2026, 8, 27, tzinfo=timezone.utc),
        search_used=True,
        grounded=True,
    )


class ExternalResearchAnswerFinalizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.finalizer = ExternalResearchAnswerFinalizer()

    def test_valid_model_label_is_preserved_and_resolved_in_cited_only_footer(self) -> None:
        result = self.finalizer.finalize(
            "已確認。[R2]",
            evidence("R1", "R2", "R4"),
            explicit_verification=True,
        )

        self.assertTrue(result.text.startswith("已確認。[R2]"))
        self.assertIn("查證來源：\n[R2] https://example.test/r2", result.text)
        self.assertNotIn("[R1] https://example.test/r1", result.text)
        self.assertEqual(result.valid_model_source_ids, ("R2",))
        self.assertEqual(result.program_footer_source_ids, ("R2",))

    def test_zero_model_labels_get_deterministic_final_source_order_footer(self) -> None:
        result = self.finalizer.finalize(
            "已確認 Python 版本。",
            evidence("R1", "R4", "R5"),
            explicit_verification=True,
        )

        self.assertTrue(result.text.startswith("已確認 Python 版本。"))
        self.assertIn("[R1] https://example.test/r1", result.text)
        self.assertIn("[R4] https://example.test/r4", result.text)
        self.assertIn("[R5] https://example.test/r5", result.text)
        self.assertEqual(result.valid_model_source_ids, ())
        self.assertEqual(result.program_footer_source_ids, ("R1", "R4", "R5"))

    def test_invalid_reserved_label_is_not_resolved_or_left_in_output(self) -> None:
        result = self.finalizer.finalize(
            "已確認。[R99]",
            evidence("R1", "R2"),
            explicit_verification=True,
        )

        self.assertNotIn("[R99]", result.text)
        self.assertNotIn("https://example.test/r99", result.text)
        self.assertEqual(result.invalid_model_source_ids, ("R99",))
        self.assertEqual(result.program_footer_source_ids, ("R1", "R2"))

    def test_bare_r_text_is_not_a_source_marker(self) -> None:
        result = self.finalizer.finalize(
            "R1 performance is not a citation.",
            evidence("R1"),
            explicit_verification=True,
        )

        self.assertEqual(result.valid_model_source_ids, ())
        self.assertIn("[R1] https://example.test/r1", result.text)

    def test_explicit_verification_without_final_sources_fails_closed(self) -> None:
        with self.assertRaises(ExternalResearchAnswerFinalizationError):
            self.finalizer.finalize(
                "已確認。",
                evidence(),
                explicit_verification=True,
            )

    def test_non_explicit_research_does_not_add_a_footer(self) -> None:
        result = self.finalizer.finalize(
            "今天晴朗。",
            evidence("R1"),
            explicit_verification=False,
        )

        self.assertEqual(result.text, "今天晴朗。")
        self.assertFalse(result.footer_added)


if __name__ == "__main__":
    unittest.main()
