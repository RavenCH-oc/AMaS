"""Tests for immutable provider usage and result data without SDK payload storage."""

from types import SimpleNamespace
import unittest

from services.llm.deepseek import DEEPSEEK_MODEL, DeepSeekLLMProvider
from services.llm.qwen_vision_provider import QwenVisionProvider
from services.usage.models import LLMResult, ProviderUsage


class ProviderUsageAndResultTests(unittest.TestCase):
    def test_deepseek_and_qwen_usage_parse_expected_optional_sdk_shapes(self) -> None:
        deepseek_completion = SimpleNamespace(
            usage=SimpleNamespace(
                prompt_tokens=12,
                completion_tokens=3,
                total_tokens=15,
                prompt_tokens_details=SimpleNamespace(cached_tokens=2),
            )
        )
        deepseek = DeepSeekLLMProvider._extract_usage(deepseek_completion, image_count=0)
        self.assertTrue(deepseek.usage_available)
        self.assertEqual(deepseek.input_tokens, 12)
        self.assertEqual(deepseek.cached_input_tokens, 2)

        qwen = object.__new__(QwenVisionProvider)
        qwen._model = "qwen3.7-plus"
        qwen_completion = SimpleNamespace(
            usage=SimpleNamespace(
                prompt_tokens=8,
                completion_tokens=2,
                total_tokens=10,
                input_tokens_details=SimpleNamespace(cached_tokens=1),
            )
        )
        qwen_usage = qwen._extract_usage(qwen_completion, image_count=2)
        self.assertTrue(qwen_usage.usage_available)
        self.assertEqual(qwen_usage.image_count, 2)
        self.assertEqual(qwen_usage.cached_input_tokens, 1)

    def test_missing_or_malformed_usage_is_unavailable_without_losing_result_text(self) -> None:
        usage = DeepSeekLLMProvider._extract_usage(SimpleNamespace(), image_count=0)
        self.assertFalse(usage.usage_available)
        self.assertIsNone(usage.input_tokens)
        result = LLMResult(
            text="normal final text",
            provider_name="deepseek",
            model_name=DEEPSEEK_MODEL,
            usage=usage,
            finish_reason=None,
            duration_ms=1,
        )
        self.assertEqual(result.text, "normal final text")

    def test_values_are_immutable_and_reject_negative_tokens(self) -> None:
        with self.assertRaises(ValueError):
            ProviderUsage("deepseek", "model", -1, 1, 0, None, 0, True)
        usage = ProviderUsage("deepseek", "model", 1, 1, 2, None, 0, True)
        result = LLMResult("text", "deepseek", "model", usage, "stop", 1)
        with self.assertRaises(AttributeError):
            result.text = "changed"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
