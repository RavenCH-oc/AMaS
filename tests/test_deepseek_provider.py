"""Tests for the DeepSeek LLM provider without making API requests."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)

from services.image_input import ImageInput
from services.llm.base import ConversationMessage, LLMRequest, UnsupportedModalityError
from services.llm.content import ImageContent, MultimodalMessage, TextContent
from services.llm.deepseek import (
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    DeepSeekAPIError,
    DeepSeekAuthenticationError,
    DeepSeekConnectionError,
    DeepSeekInsufficientBalanceError,
    DeepSeekLLMProvider,
    DeepSeekRateLimitError,
    DeepSeekTimeoutError,
)
from services.config_loader import DeepSeekSettings


class FakeChatCompletions:
    def __init__(self, response: object | None = None, error: Exception | None = None) -> None:
        self.requests: list[dict[str, object]] = []
        self._response = response
        self._error = error

    async def create(self, **kwargs: object) -> object:
        self.requests.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._response


class FakeClient:
    def __init__(self, completions: FakeChatCompletions) -> None:
        self.chat = SimpleNamespace(completions=completions)


class DeepSeekLLMProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_generate_builds_non_thinking_request_and_returns_content(self) -> None:
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="DeepSeek response"))]
        )
        completions = FakeChatCompletions(response=completion)
        provider = DeepSeekLLMProvider(client=FakeClient(completions))

        response = await provider.generate(
            system_prompt="You are helpful.",
            conversation_messages=(
                ConversationMessage(role="user", content="Earlier question"),
                ConversationMessage(role="assistant", content="Earlier answer"),
            ),
            user_message="Current question",
            model_config={"temperature": 0.2},
        )

        self.assertEqual(response.text, "DeepSeek response")
        self.assertEqual(response.provider_name, "deepseek")
        self.assertFalse(response.usage.usage_available)
        self.assertEqual(
            completions.requests,
            [
                {
                    "model": DEEPSEEK_MODEL,
                    "messages": [
                        {"role": "system", "content": "You are helpful."},
                        {"role": "user", "content": "Earlier question"},
                        {"role": "assistant", "content": "Earlier answer"},
                        {"role": "user", "content": "Current question"},
                    ],
                    "stream": False,
                    "extra_body": {"thinking": {"type": "disabled"}},
                    "temperature": 0.2,
                }
            ],
        )

    async def test_sdk_errors_are_mapped_with_the_original_cause(self) -> None:
        request = httpx.Request("POST", f"{DEEPSEEK_BASE_URL}/chat/completions")
        cases: tuple[tuple[Exception, type[Exception]], ...] = (
            (
                AuthenticationError(
                    "Invalid credentials",
                    response=httpx.Response(401, request=request),
                    body=None,
                ),
                DeepSeekAuthenticationError,
            ),
            (
                APIStatusError(
                    "Insufficient balance",
                    response=httpx.Response(402, request=request),
                    body=None,
                ),
                DeepSeekInsufficientBalanceError,
            ),
            (APITimeoutError(request), DeepSeekTimeoutError),
            (
                RateLimitError(
                    "Rate limited",
                    response=httpx.Response(429, request=request),
                    body=None,
                ),
                DeepSeekRateLimitError,
            ),
            (APIConnectionError(request=request), DeepSeekConnectionError),
            (APIError("API failed", request, body=None), DeepSeekAPIError),
        )

        for original_error, expected_error in cases:
            with self.subTest(error=type(original_error).__name__):
                completions = FakeChatCompletions(error=original_error)
                provider = DeepSeekLLMProvider(client=FakeClient(completions))

                with self.assertRaises(expected_error) as context:
                    await provider.generate(user_message="Hello")

                self.assertIs(context.exception.__cause__, original_error)

    def test_reads_api_key_without_logging_it(self) -> None:
        test_api_key = "test-deepseek-api-key"

        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": test_api_key}, clear=False):
            with patch("services.llm.deepseek.AsyncOpenAI") as async_openai:
                with self.assertNoLogs():
                    DeepSeekLLMProvider()

        async_openai.assert_called_once_with(
            api_key=test_api_key,
            base_url=DEEPSEEK_BASE_URL,
            max_retries=0,
        )

    async def test_capabilities_explicitly_remain_text_only(self) -> None:
        provider = DeepSeekLLMProvider(client=FakeClient(FakeChatCompletions()))

        self.assertTrue(provider.capabilities.supports_text)
        self.assertFalse(provider.capabilities.supports_images)
        self.assertEqual(provider.capabilities.supported_image_media_types, frozenset())

    async def test_flash_configuration_is_used_without_any_pro_fallback(self) -> None:
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
        )
        completions = FakeChatCompletions(response=completion)
        provider = DeepSeekLLMProvider.from_environment(
            DeepSeekSettings(
                model="deepseek-v4-flash",
                base_url=DEEPSEEK_BASE_URL,
                timeout_seconds=12.0,
            ),
            client=FakeClient(completions),
        )
        result = await provider.generate(user_message="hello")

        self.assertEqual(provider.model_name, "deepseek-v4-flash")
        self.assertEqual(result.model_name, "deepseek-v4-flash")
        self.assertEqual(len(completions.requests), 1)
        self.assertEqual(completions.requests[0]["model"], "deepseek-v4-flash")
        self.assertEqual(
            completions.requests[0]["extra_body"], {"thinking": {"type": "disabled"}}
        )

    async def test_image_request_is_rejected_before_the_sdk_is_called(self) -> None:
        completions = FakeChatCompletions()
        provider = DeepSeekLLMProvider(client=FakeClient(completions))
        image = ImageInput(
            filename="photo.jpg",
            media_type="image/jpeg",
            data=b"image-data",
            source_message_id=1,
            source_author_id=2,
            source_attachment_id=3,
        )
        request = LLMRequest(
            system_prompt="system",
            conversation_messages=(),
            user_message=MultimodalMessage(
                role="user",
                parts=(TextContent("current"), ImageContent(image)),
            ),
        )

        with self.assertRaises(UnsupportedModalityError):
            await provider.generate_request(request)

        self.assertEqual(completions.requests, [])


if __name__ == "__main__":
    unittest.main()
