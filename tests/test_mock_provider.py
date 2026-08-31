"""Tests for the local mock LLM provider."""

import unittest

from services.llm import ConversationMessage, MockLLMProvider


class MockLLMProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_generate_returns_fixed_response(self) -> None:
        provider = MockLLMProvider()

        response = await provider.generate(
            system_prompt="You are a helpful assistant.",
            conversation_messages=(
                ConversationMessage(role="assistant", content="Previous response."),
            ),
            user_message="Hello",
            model_config={"model": "mock", "temperature": 0.0},
        )

        self.assertEqual(response.text, "這是一個 Mock LLM 回應。")
        self.assertTrue(response.usage.usage_available)


if __name__ == "__main__":
    unittest.main()
