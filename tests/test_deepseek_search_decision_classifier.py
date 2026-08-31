"""Strict DeepSeek search-decision adapter tests with no live provider calls."""

from __future__ import annotations

import asyncio
import json
import logging
import unittest
from datetime import date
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

from services.llm.deepseek import DeepSeekConfigurationError
from services.search_decision.classifier import (
    SearchDecisionClassifierOutputError,
    parse_search_decision_classifier_output,
)
from services.search_decision.deepseek_classifier import (
    DEEPSEEK_SEARCH_DECISION_MAX_OUTPUT_TOKENS,
    DEEPSEEK_SEARCH_DECISION_PROMPT_VERSION,
    DEEPSEEK_SEARCH_DECISION_SYSTEM_INSTRUCTION,
    DeepSeekSearchDecisionClassifier,
)
from services.search_decision.errors import (
    SearchDecisionClassifierError,
    SearchDecisionClassifierFailure,
)
from services.search_decision.models import (
    SearchDecisionAuthorKind,
    SearchDecisionClassifierInput,
    SearchDecisionContextRole,
    SearchDecisionContextTurn,
    SearchDecisionMode,
    SearchDecisionReplyContext,
    SourcePreference,
)


def valid_json(
    *,
    mode: str = "NO_SEARCH",
    query: str | None = None,
    freshness: str = "NONE",
    source_preference: str = "GENERAL",
    reasons: list[str] | None = None,
    confidence: object = 0.8,
) -> str:
    return json.dumps(
        {
            "mode": mode,
            "standalone_query": query,
            "freshness": freshness,
            "source_preference": source_preference,
            "reason_codes": reasons or ["CLASSIFIER_STABLE_OR_NONFACTUAL"],
            "confidence": confidence,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def classifier_input(text: str = "需要外部資料嗎") -> SearchDecisionClassifierInput:
    return SearchDecisionClassifierInput(
        current_text=text,
        trusted_date=date(2026, 8, 26),
        timezone_name="Asia/Taipei",
        locale="zh-TW",
        has_images=False,
        image_count=0,
    )


def completion(content: str, *, with_usage: bool = True):
    usage = None
    if with_usage:
        usage = SimpleNamespace(
            prompt_tokens=20,
            completion_tokens=10,
            total_tokens=30,
            prompt_tokens_details=SimpleNamespace(cached_tokens=5),
        )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=usage,
    )


class FakeCompletions:
    def __init__(self, outcome: object) -> None:
        self.outcome = outcome
        self.requests: list[dict[str, object]] = []

    async def create(self, **kwargs: object) -> object:
        self.requests.append(kwargs)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


class FakeClient:
    def __init__(self, outcome: object) -> None:
        self.completions = FakeCompletions(outcome)
        self.chat = SimpleNamespace(completions=self.completions)
        self.close_calls = 0

    async def close(self) -> None:
        self.close_calls += 1


class SearchDecisionParserTests(unittest.TestCase):
    def test_valid_closed_results_parse(self) -> None:
        no_search = parse_search_decision_classifier_output(valid_json())
        preferred = parse_search_decision_classifier_output(
            valid_json(
                mode="SEARCH_PREFERRED",
                query="AMaS 架構背景",
                freshness="RECENT",
                reasons=["CLASSIFIER_RESEARCH_OPTIONAL"],
                confidence=0,
            )
        )
        required = parse_search_decision_classifier_output(
            valid_json(
                mode="SEARCH_REQUIRED",
                query="台北目前天氣",
                freshness="CURRENT",
                source_preference="OFFICIAL_PREFERRED",
                reasons=["CLASSIFIER_EXTERNAL_RESEARCH_NEEDED"],
                confidence=1,
            )
        )
        self.assertEqual(no_search.mode, SearchDecisionMode.NO_SEARCH)
        self.assertEqual(preferred.mode, SearchDecisionMode.SEARCH_PREFERRED)
        self.assertEqual(required.source_preference, SourcePreference.OFFICIAL_PREFERRED)

    def test_invalid_outputs_are_rejected_without_repair(self) -> None:
        base = json.loads(valid_json())
        cases: dict[str, str] = {
            "prose": "result: " + valid_json(),
            "fence": "```json\n" + valid_json() + "\n```",
            "duplicate_key": valid_json()[:-1] + ',"mode":"NO_SEARCH"}',
            "array": "[]",
            "unknown_field": json.dumps({**base, "extra": True}),
            "missing_field": json.dumps({key: value for key, value in base.items() if key != "confidence"}),
            "unknown_mode": valid_json(mode="MAYBE"),
            "nan": valid_json()[:-4] + "NaN}",
            "infinity": valid_json()[:-4] + "Infinity}",
            "negative_confidence": valid_json(confidence=-0.01),
            "high_confidence": valid_json(confidence=1.01),
            "bool_confidence": valid_json(confidence=True),
            "duplicate_reason": valid_json(reasons=["CLASSIFIER_STABLE_OR_NONFACTUAL"] * 2),
            "unknown_reason": valid_json(reasons=["UNKNOWN"]),
            "no_search_query": valid_json(query="unexpected"),
            "search_null_query": valid_json(mode="SEARCH_REQUIRED", freshness="CURRENT"),
            "search_blank_query": valid_json(mode="SEARCH_REQUIRED", query="   ", freshness="CURRENT"),
            "search_long_query": valid_json(mode="SEARCH_REQUIRED", query="x" * 501, freshness="CURRENT"),
        }
        for name, raw in cases.items():
            with self.subTest(name=name), self.assertRaises(
                SearchDecisionClassifierOutputError
            ):
                parse_search_decision_classifier_output(raw)


class DeepSeekSearchDecisionClassifierTests(unittest.IsolatedAsyncioTestCase):
    def test_v2_static_prompt_encodes_search_mode_and_antecedent_boundaries(self) -> None:
        self.assertEqual(
            DEEPSEEK_SEARCH_DECISION_PROMPT_VERSION,
            "amas-search-decision-v2",
        )
        required_fragments = (
            "NO_SEARCH: stable or general knowledge",
            "A product, model, technology,\n  brand, or hardware name alone does not justify research.",
            "SEARCH_PREFERRED: recent external information would materially improve the answer",
            "SEARCH_REQUIRED: the answer materially depends on current, recent, live, or externally verified",
            "Do not choose this mode\n  merely because relevant information exists on the web.",
            "NO_SEARCH requires NONE",
            "CURRENT means the answer depends on current, live, or latest state",
            "neither selected_reply nor\nrecent_context identifies its subject, return NO_SEARCH with null standalone_query and NONE",
            "Never repeat it, this, that, 它, 這個, or 那個 as a standalone search subject.",
        )
        for fragment in required_fragments:
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, DEEPSEEK_SEARCH_DECISION_SYSTEM_INSTRUCTION)

    async def test_request_is_one_non_thinking_bounded_v4_flash_call(self) -> None:
        fake = FakeClient(completion(valid_json(), with_usage=True))
        classifier = DeepSeekSearchDecisionClassifier(client=fake)
        result = await classifier.classify(classifier_input())

        self.assertEqual(result.mode, SearchDecisionMode.NO_SEARCH)
        self.assertEqual(len(fake.completions.requests), 1)
        request = fake.completions.requests[0]
        self.assertEqual(request["model"], "deepseek-v4-flash")
        self.assertEqual(request["stream"], False)
        self.assertEqual(request["temperature"], 0)
        self.assertEqual(request["max_tokens"], DEEPSEEK_SEARCH_DECISION_MAX_OUTPUT_TOKENS)
        self.assertEqual(request["timeout"], 10.0)
        self.assertEqual(request["extra_body"], {"thinking": {"type": "disabled"}})
        self.assertEqual(request["messages"][0]["content"], DEEPSEEK_SEARCH_DECISION_SYSTEM_INSTRUCTION)
        self.assertEqual(classifier.last_observation.prompt_version, DEEPSEEK_SEARCH_DECISION_PROMPT_VERSION)
        self.assertEqual(classifier.last_observation.cached_input_tokens, 5)

    async def test_dynamic_input_is_only_in_user_message_and_prompt_is_stable(self) -> None:
        fake = FakeClient(completion(valid_json()))
        classifier = DeepSeekSearchDecisionClassifier(client=fake)
        await classifier.classify(classifier_input("first synthetic prompt"))
        await classifier.classify(classifier_input("second synthetic prompt"))
        first, second = fake.completions.requests
        self.assertEqual(first["messages"][0], second["messages"][0])
        self.assertNotEqual(first["messages"][1], second["messages"][1])
        payload = json.loads(first["messages"][1]["content"])
        self.assertEqual(
            set(payload),
            {
                "current_text",
                "forced_mode",
                "has_images",
                "image_count",
                "locale",
                "recent_context",
                "selected_reply",
                "timezone",
                "trusted_date",
            },
        )
        self.assertNotIn("user_id", first["messages"][1]["content"])
        self.assertNotIn("persona", first["messages"][1]["content"])

    async def test_selected_reply_uses_only_author_kind_and_text(self) -> None:
        fake = FakeClient(completion(valid_json()))
        classifier = DeepSeekSearchDecisionClassifier(client=fake)
        value = classifier_input("它需要查嗎")
        value = SearchDecisionClassifierInput(
            current_text=value.current_text,
            trusted_date=value.trusted_date,
            timezone_name=value.timezone_name,
            locale=value.locale,
            has_images=False,
            image_count=0,
            selected_reply=SearchDecisionReplyContext(
                author_kind=SearchDecisionAuthorKind.BOT_OTHER,
                text="Example product",
            ),
            forced_mode=SearchDecisionMode.SEARCH_REQUIRED,
        )
        await classifier.classify(value)
        payload = json.loads(fake.completions.requests[0]["messages"][1]["content"])
        self.assertEqual(
            payload["selected_reply"],
            {"author_kind": "BOT_OTHER", "text": "Example product"},
        )
        self.assertEqual(payload["forced_mode"], "SEARCH_REQUIRED")

    async def test_missing_or_malformed_usage_does_not_invalidate_valid_result(self) -> None:
        fake = FakeClient(completion(valid_json(), with_usage=False))
        classifier = DeepSeekSearchDecisionClassifier(client=fake)
        result = await classifier.classify(classifier_input())
        self.assertEqual(result.mode, SearchDecisionMode.NO_SEARCH)
        self.assertIsNone(classifier.last_observation.input_tokens)

    async def test_empty_and_invalid_response_map_to_closed_failures(self) -> None:
        cases = (
            (SimpleNamespace(choices=[], usage=None), SearchDecisionClassifierFailure.EMPTY_RESPONSE),
            (completion("not json"), SearchDecisionClassifierFailure.INVALID_OUTPUT),
        )
        for response, expected in cases:
            with self.subTest(expected=expected):
                classifier = DeepSeekSearchDecisionClassifier(client=FakeClient(response))
                with self.assertRaises(SearchDecisionClassifierError) as context:
                    await classifier.classify(classifier_input())
                self.assertEqual(context.exception.failure, expected)

    async def test_sdk_errors_map_to_closed_content_free_failures(self) -> None:
        request = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
        cases = (
            (
                AuthenticationError(
                    "secret body",
                    response=httpx.Response(401, request=request),
                    body=None,
                ),
                SearchDecisionClassifierFailure.AUTHENTICATION,
            ),
            (
                RateLimitError(
                    "secret body",
                    response=httpx.Response(429, request=request),
                    body=None,
                ),
                SearchDecisionClassifierFailure.RATE_LIMIT,
            ),
            (APITimeoutError(request), SearchDecisionClassifierFailure.TIMEOUT),
            (APIConnectionError(request=request), SearchDecisionClassifierFailure.PROVIDER_UNAVAILABLE),
            (
                APIStatusError(
                    "secret body",
                    response=httpx.Response(503, request=request),
                    body=None,
                ),
                SearchDecisionClassifierFailure.PROVIDER_UNAVAILABLE,
            ),
            (APIError("secret body", request, body=None), SearchDecisionClassifierFailure.PROVIDER_ERROR),
        )
        for error, expected in cases:
            with self.subTest(expected=expected):
                fake = FakeClient(error)
                classifier = DeepSeekSearchDecisionClassifier(client=fake)
                with self.assertRaises(SearchDecisionClassifierError) as context:
                    await classifier.classify(classifier_input("PRIVATE-SENTINEL"))
                self.assertEqual(context.exception.failure, expected)
                self.assertNotIn("secret", str(context.exception))
                self.assertNotIn("PRIVATE-SENTINEL", str(context.exception))
                self.assertEqual(len(fake.completions.requests), 1)

    async def test_cancelled_error_propagates(self) -> None:
        classifier = DeepSeekSearchDecisionClassifier(client=FakeClient(asyncio.CancelledError()))
        with self.assertRaises(asyncio.CancelledError):
            await classifier.classify(classifier_input())

    async def test_content_free_logs_exclude_input_query_and_raw_output(self) -> None:
        private_input = "PRIVATE-INPUT-SENTINEL"
        private_query = "PRIVATE-QUERY-SENTINEL"
        fake = FakeClient(
            completion(
                valid_json(
                    mode="SEARCH_REQUIRED",
                    query=private_query,
                    freshness="CURRENT",
                    reasons=["CLASSIFIER_EXTERNAL_RESEARCH_NEEDED"],
                )
            )
        )
        classifier = DeepSeekSearchDecisionClassifier(client=fake)
        with self.assertLogs(
            "services.search_decision.deepseek_classifier", level=logging.INFO
        ) as captured:
            await classifier.classify(classifier_input(private_input))
        output = "\n".join(captured.output)
        self.assertNotIn(private_input, output)
        self.assertNotIn(private_query, output)

    async def test_failure_logs_exclude_reply_context_api_key_and_raw_provider_text(self) -> None:
        sentinels = {
            "reply": "PRIVATE-REPLY-SENTINEL",
            "context": "PRIVATE-CONTEXT-SENTINEL",
            "api": "PRIVATE-API-KEY-SENTINEL",
            "raw": "PRIVATE-RAW-OUTPUT-SENTINEL",
        }
        value = classifier_input("ordinary input")
        value = SearchDecisionClassifierInput(
            current_text=value.current_text,
            trusted_date=value.trusted_date,
            timezone_name=value.timezone_name,
            locale=value.locale,
            has_images=False,
            image_count=0,
            selected_reply=SearchDecisionReplyContext(
                author_kind=SearchDecisionAuthorKind.HUMAN,
                text=sentinels["reply"],
            ),
            recent_context=(
                SearchDecisionContextTurn(
                    role=SearchDecisionContextRole.ASSISTANT,
                    author_kind=SearchDecisionAuthorKind.BOT_SELF,
                    text=sentinels["context"],
                ),
            ),
        )
        classifier = DeepSeekSearchDecisionClassifier(
            client=FakeClient(completion(sentinels["raw"]))
        )
        with (
            patch.dict("os.environ", {"DEEPSEEK_API_KEY": sentinels["api"]}),
            self.assertLogs(
                "services.search_decision.deepseek_classifier", level=logging.INFO
            ) as captured,
            self.assertRaises(SearchDecisionClassifierError),
        ):
            await classifier.classify(value)
        output = "\n".join(captured.output)
        for sentinel in sentinels.values():
            self.assertNotIn(sentinel, output)

    async def test_semaphore_serializes_concurrent_calls(self) -> None:
        class SerializedCompletions:
            def __init__(self) -> None:
                self.active = 0
                self.max_active = 0
                self.requests = []

            async def create(self, **kwargs):
                self.requests.append(kwargs)
                self.active += 1
                self.max_active = max(self.max_active, self.active)
                await asyncio.sleep(0)
                self.active -= 1
                return completion(valid_json())

        completions = SerializedCompletions()
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        classifier = DeepSeekSearchDecisionClassifier(client=client)
        await asyncio.gather(
            classifier.classify(classifier_input("one")),
            classifier.classify(classifier_input("two")),
        )
        self.assertEqual(completions.max_active, 1)

    async def test_injected_client_is_not_closed(self) -> None:
        fake = FakeClient(completion(valid_json()))
        classifier = DeepSeekSearchDecisionClassifier(client=fake)
        await classifier.aclose()
        await classifier.aclose()
        self.assertEqual(fake.close_calls, 0)

    async def test_owned_client_is_closed_once(self) -> None:
        fake = FakeClient(completion(valid_json()))
        with patch(
            "services.search_decision.deepseek_classifier.create_deepseek_client",
            return_value=fake,
        ):
            classifier = DeepSeekSearchDecisionClassifier()
        await classifier.aclose()
        await classifier.aclose()
        self.assertEqual(fake.close_calls, 1)

    async def test_missing_configuration_maps_to_closed_failure(self) -> None:
        with patch(
            "services.search_decision.deepseek_classifier.create_deepseek_client",
            side_effect=DeepSeekConfigurationError("secret configuration detail"),
        ), self.assertRaises(SearchDecisionClassifierError) as context:
            DeepSeekSearchDecisionClassifier()
        self.assertEqual(context.exception.failure, SearchDecisionClassifierFailure.CONFIGURATION)
        self.assertNotIn("secret", str(context.exception))


if __name__ == "__main__":
    unittest.main()
