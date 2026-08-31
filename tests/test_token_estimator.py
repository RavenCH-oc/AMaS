"""Tests for deterministic conservative token estimation."""

import unittest

from services.llm.base import ConversationMessage
from services.token_estimator import ConservativeTokenEstimator


class ConservativeTokenEstimatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.estimator = ConservativeTokenEstimator()

    def test_empty_text_is_zero(self) -> None:
        self.assertEqual(self.estimator.estimate_text(""), 0)

    def test_traditional_chinese_is_estimated_conservatively(self) -> None:
        self.assertEqual(self.estimator.estimate_text("繁體中文"), 4)

    def test_english_is_estimated_by_ascii_runs(self) -> None:
        self.assertEqual(self.estimator.estimate_text("abcdef"), 2)

    def test_mixed_text_symbols_and_newlines_are_supported(self) -> None:
        text = "Hello，世界!\nvalue=42"

        self.assertGreater(self.estimator.estimate_text(text), 0)

    def test_code_content_is_supported(self) -> None:
        code = "def add(a, b):\n    return a + b\n"

        self.assertGreater(self.estimator.estimate_text(code), 0)

    def test_messages_include_fixed_overhead_without_reordering(self) -> None:
        messages = (
            ConversationMessage(role="user", content="one"),
            ConversationMessage(role="assistant", content="two"),
        )
        expected = sum(
            self.estimator.message_overhead_tokens
            + self.estimator.estimate_text(message.role)
            + self.estimator.estimate_text(message.content)
            for message in messages
        )

        self.assertEqual(self.estimator.estimate_messages(messages), expected)
        self.assertEqual(messages[0].content, "one")
        self.assertEqual(messages[1].content, "two")

    def test_same_input_has_deterministic_result(self) -> None:
        text = "測試 test 123!"

        self.assertEqual(self.estimator.estimate_text(text), self.estimator.estimate_text(text))


if __name__ == "__main__":
    unittest.main()
