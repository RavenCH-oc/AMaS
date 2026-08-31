"""Unit tests for LLM-backed, provider-injected conversation summaries."""

import asyncio
import unittest
from unittest.mock import patch

from services.conversation_summary import ConversationSummary
from services.llm.base import ConversationMessage, LLMRequest
from services.summary_service import (
    EmptySummaryError,
    SummaryPostResultError,
    SummaryService,
)
from services.token_estimator import ConservativeTokenEstimator
from services.usage.models import LLMResult, ProviderUsage


class RecordingProvider:
    def __init__(self, response: str = "整合後摘要") -> None:
        self.response = response
        self.calls: list[dict[str, object]] = []

    async def generate(self, **kwargs: object) -> str:
        self.calls.append(kwargs)
        return self.response


class ErrorProvider:
    async def generate(self, **kwargs: object) -> str:
        raise RuntimeError("provider unavailable")


class SlowProvider:
    async def generate(self, **kwargs: object) -> str:
        await asyncio.sleep(1)
        return "too late"


class SummaryServiceTests(unittest.IsolatedAsyncioTestCase):

    async def test_prepared_generation_preserves_the_provider_result_for_settlement(self) -> None:
        provider_result = LLMResult(
            text="summary text",
            provider_name="deepseek",
            model_name="deepseek-test",
            usage=ProviderUsage(
                "deepseek", "deepseek-test", 7, 3, 10, 1, 0, True
            ),
            finish_reason="stop",
            duration_ms=9,
        )
        captured: list[LLMRequest] = []

        async def generate(request: LLMRequest) -> LLMResult:
            captured.append(request)
            return provider_result

        service = SummaryService(
            RecordingProvider(),
            ConservativeTokenEstimator(),
            100,
            generate_request=generate,
        )
        prepared = service.prepare(
            previous_summary=None,
            messages=(ConversationMessage(role="user", content="source"),),
        )

        generation = await service.summarize_prepared(prepared)

        self.assertEqual(generation.summary.text, "summary text")
        self.assertIs(generation.provider_result, provider_result)
        self.assertEqual(len(captured), 1)
        self.assertEqual(prepared.max_output_tokens, 100)
        self.assertEqual(
            captured[0].model_config,
            {"max_tokens": 100, "temperature": 0},
        )

    async def test_blank_prepared_generation_retains_the_provider_result(self) -> None:
        provider_result = LLMResult(
            text=" \n\t",
            provider_name="deepseek",
            model_name="deepseek-test",
            usage=ProviderUsage(
                "deepseek", "deepseek-test", 7, 3, 10, 1, 0, True
            ),
            finish_reason="stop",
            duration_ms=9,
        )

        async def generate(_request: LLMRequest) -> LLMResult:
            return provider_result

        service = SummaryService(
            RecordingProvider(),
            ConservativeTokenEstimator(),
            100,
            generate_request=generate,
        )
        prepared = service.prepare(
            previous_summary=None,
            messages=(ConversationMessage(role="user", content="source"),),
        )

        with self.assertRaises(EmptySummaryError) as raised:
            await service.summarize_prepared(prepared)

        self.assertIs(raised.exception.provider_result, provider_result)

    async def test_post_result_conversion_error_retains_provider_result(self) -> None:
        provider_result = LLMResult(
            text="summary text",
            provider_name="deepseek",
            model_name="deepseek-test",
            usage=ProviderUsage(
                "deepseek", "deepseek-test", 7, 3, 10, 1, 0, True
            ),
            finish_reason="stop",
            duration_ms=9,
        )

        async def generate(_request: LLMRequest) -> LLMResult:
            return provider_result

        service = SummaryService(
            RecordingProvider(),
            ConservativeTokenEstimator(),
            100,
            generate_request=generate,
        )
        prepared = service.prepare(
            previous_summary=None,
            messages=(ConversationMessage(role="user", content="source"),),
        )

        with patch(
            "services.summary_service.ConversationSummary",
            side_effect=ValueError("invalid summary fixture"),
        ):
            with self.assertRaises(SummaryPostResultError) as raised:
                await service.summarize_prepared(prepared)

        self.assertIs(raised.exception.provider_result, provider_result)

    async def test_passes_previous_summary_and_messages_as_delimited_source_data(self) -> None:
        provider = RecordingProvider()
        service = SummaryService(provider, ConservativeTokenEstimator(), 100)
        previous_summary = ConversationSummary("舊摘要", 2, 1)
        messages = (
            ConversationMessage(role="user", content="使用者問題"),
            ConversationMessage(role="assistant", content="助理回答"),
        )

        summary = await service.summarize(
            previous_summary=previous_summary,
            messages=messages,
        )

        self.assertEqual(summary.text, "整合後摘要")
        self.assertEqual(summary.source_message_count, 2)
        self.assertEqual(summary.revision, 2)
        request = provider.calls[0]
        self.assertIn("繁體中文", request["system_prompt"])
        self.assertEqual(request["conversation_messages"], ())
        source = request["user_message"]
        assert isinstance(source, str)
        self.assertIn("<previous_summary>\n舊摘要\n</previous_summary>", source)
        self.assertIn("[message 1 role=user]", source)
        self.assertIn("使用者問題", source)
        self.assertIn("[message 2 role=assistant]", source)
        self.assertEqual(
            request["model_config"],
            {"max_tokens": 100, "temperature": 0},
        )

    async def test_blank_provider_response_raises_identifiable_error(self) -> None:
        service = SummaryService(RecordingProvider(" \n\t"), ConservativeTokenEstimator(), 100)

        with self.assertRaises(EmptySummaryError):
            await service.summarize(
                previous_summary=None,
                messages=(ConversationMessage(role="user", content="問題"),),
            )

    async def test_summary_prompt_and_source_keep_distinct_user_ids(self) -> None:
        provider = RecordingProvider()
        service = SummaryService(provider, ConservativeTokenEstimator(), 100)
        messages = (
            ConversationMessage(
                role="user",
                content="我偏好藍色",
                author_id=100,
                author_display_name="ExampleUser",
            ),
            ConversationMessage(
                role="user",
                content="我偏好紅色",
                author_id=200,
                author_display_name="ExampleUser",
            ),
        )

        await service.summarize(previous_summary=None, messages=messages)

        request = provider.calls[0]
        self.assertIn("Discord User ID", request["system_prompt"])
        source = request["user_message"]
        assert isinstance(source, str)
        self.assertIn("ID: 100\nDisplay Name: ExampleUser", source)
        self.assertIn("ID: 200\nDisplay Name: ExampleUser", source)

    async def test_provider_error_propagates_without_storage_changes(self) -> None:
        service = SummaryService(ErrorProvider(), ConservativeTokenEstimator(), 100)

        with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
            await service.summarize(
                previous_summary=None,
                messages=(ConversationMessage(role="user", content="問題"),),
            )

    async def test_timeout_propagates(self) -> None:
        service = SummaryService(
            SlowProvider(), ConservativeTokenEstimator(), 100, timeout_seconds=0.01
        )

        with self.assertRaises(asyncio.TimeoutError):
            await service.summarize(
                previous_summary=None,
                messages=(ConversationMessage(role="user", content="問題"),),
            )

    async def test_source_content_is_not_logged(self) -> None:
        provider = RecordingProvider()
        service = SummaryService(provider, ConservativeTokenEstimator(), 100)

        with self.assertNoLogs():
            await service.summarize(
                previous_summary=None,
                messages=(
                    ConversationMessage(role="user", content="PRIVATE_SOURCE_CONTENT"),
                ),
            )


if __name__ == "__main__":
    unittest.main()
