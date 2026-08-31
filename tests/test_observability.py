"""Tests for redaction, structured logs, error categories and safe health reads."""

import asyncio
import io
import logging
import sqlite3
import unittest

from services.application.lifecycle import ApplicationLifecycle
from services.llm.deepseek import DeepSeekAuthenticationError, DeepSeekTimeoutError
from services.observability.error_classifier import ErrorCategory, ErrorClassifier
from services.observability.health_registry import HealthRegistry
from services.observability.logging_config import SafeStructuredFormatter, configure_logging
from services.observability.secret_redactor import SecretRedactor
from services.usage.sqlite_usage_repository import UsageRepositoryError


class SecretRedactorTests(unittest.TestCase):
    def test_masks_known_fake_keys_bearer_headers_data_uris_and_query_values(self) -> None:
        redactor = SecretRedactor([
            "fake-discord-token", "fake-deepseek-key", "fake-qwen-key",
            "fake-brave-key", "fake-google-key", "fake-serpapi-key", "fake-openai-key",
        ])
        source = (
            "token=fake-discord-token Bearer fake-deepseek-key "
            "Authorization: fake-qwen-key brave=fake-brave-key "
            "google=fake-google-key openai=fake-openai-key "
            "serpapi=fake-serpapi-key "
            "data:image/png;base64,ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/ "
            "https://example.invalid/?api_key=fake-qwen-key"
        )
        rendered = redactor.redact(source)
        for secret in (
            "fake-discord-token", "fake-deepseek-key", "fake-qwen-key",
            "fake-brave-key", "fake-google-key", "fake-serpapi-key", "fake-openai-key",
        ):
            self.assertNotIn(secret, rendered)
        self.assertNotIn("data:image", rendered)
        self.assertIn("[REDACTED]", rendered)

    def test_structured_formatter_keeps_request_id_and_utc_timestamp_but_redacts(self) -> None:
        formatter = SafeStructuredFormatter(SecretRedactor(["fake-key"]))
        record = logging.LogRecord(
            "ami.test", logging.INFO, __file__, 1, "event=request request_id=%s key=%s", ("req-123", "fake-key"), None
        )
        rendered = formatter.format(record)
        self.assertIn("timestamp=", rendered)
        self.assertIn("Z", rendered)
        self.assertIn("request_id=req-123", rendered)
        self.assertNotIn("fake-key", rendered)

    def test_configure_logging_never_adds_a_second_owned_handler(self) -> None:
        root = logging.getLogger()
        original_handlers = list(root.handlers)
        try:
            root.handlers.clear()
            configure_logging(level="WARNING", redactor=SecretRedactor())
            configure_logging(level="INFO", redactor=SecretRedactor())
            owned = [
                handler
                for handler in root.handlers
                if getattr(handler, "_ami_structured_handler", False)
            ]
            self.assertEqual(len(owned), 1)
        finally:
            root.handlers.clear()
            root.handlers.extend(original_handlers)


class ErrorClassifierTests(unittest.TestCase):
    def test_uses_trusted_types_and_status_metadata_without_parsing_message_text(self) -> None:
        transient = type("DiscordFailure", (Exception,), {"status": 503})("ignored")
        self.assertEqual(ErrorClassifier.classify(transient), ErrorCategory.DISCORD_TRANSIENT)
        self.assertEqual(
            ErrorClassifier.classify(DeepSeekAuthenticationError("ignored")),
            ErrorCategory.PROVIDER_AUTH,
        )
        self.assertEqual(
            ErrorClassifier.classify(DeepSeekTimeoutError("ignored")),
            ErrorCategory.PROVIDER_TIMEOUT,
        )
        self.assertEqual(
            ErrorClassifier.classify(UsageRepositoryError("ignored")),
            ErrorCategory.DATABASE,
        )
        self.assertEqual(
            ErrorClassifier.classify(sqlite3.OperationalError("user message text")),
            ErrorCategory.DATABASE,
        )
        self.assertEqual(ErrorClassifier.classify(RuntimeError("anything")), ErrorCategory.INTERNAL)


class HealthRegistryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.lifecycle = ApplicationLifecycle()
        await self.lifecycle.mark_ready()
        self.registry = HealthRegistry(
            self.lifecycle, recent_error_capacity=2, rate_limits_enabled=True
        )

    async def test_ready_snapshot_is_content_free_and_does_not_call_provider_or_database(self) -> None:
        await self.registry.mark_database_initialized()
        await self.registry.mark_provider_initialized("deepseek", "deepseek-v4-flash")
        await self.registry.mark_provider_initialized("qwen_vision", "qwen3.7-plus")
        await self.registry.mark_discord_ready(latency_ms=42)

        snapshot = await self.registry.snapshot()
        self.assertTrue(snapshot.live)
        self.assertTrue(snapshot.ready)
        self.assertFalse(snapshot.degraded)
        self.assertEqual(snapshot.active_requests, 0)
        self.assertEqual(snapshot.deepseek_status.model_name, "deepseek-v4-flash")
        self.assertNotIn("message", repr(snapshot).casefold())

    async def test_discord_or_database_not_ready_makes_readiness_false(self) -> None:
        await self.registry.mark_provider_initialized("deepseek", "deepseek-v4-flash")
        await self.registry.mark_provider_initialized("qwen_vision", "qwen3.7-plus")
        snapshot = await self.registry.snapshot()
        self.assertFalse(snapshot.ready)
        self.assertIn("discord_not_ready", snapshot.reasons)
        self.assertIn("usage_database_not_initialized", snapshot.reasons)

    async def test_provider_failure_marks_degraded_but_not_not_ready(self) -> None:
        await self.registry.mark_database_initialized()
        await self.registry.mark_provider_initialized("deepseek", "deepseek-v4-flash")
        await self.registry.mark_provider_initialized("qwen_vision", "qwen3.7-plus")
        await self.registry.mark_discord_ready()
        await self.registry.record_provider_failure("deepseek", ErrorCategory.PROVIDER_TIMEOUT)

        snapshot = await self.registry.snapshot()
        self.assertTrue(snapshot.ready)
        self.assertTrue(snapshot.degraded)
        self.assertEqual(snapshot.deepseek_status.last_error_category, ErrorCategory.PROVIDER_TIMEOUT)

    async def test_enabled_memory_affects_readiness_until_initialized_and_errors_degrade(self) -> None:
        registry = HealthRegistry(
            self.lifecycle,
            recent_error_capacity=2,
            rate_limits_enabled=True,
            memory_enabled=True,
        )
        await registry.mark_database_initialized()
        await registry.mark_provider_initialized("deepseek", "deepseek-v4-flash")
        await registry.mark_provider_initialized("qwen_vision", "qwen3.7-plus")
        await registry.mark_discord_ready()
        before = await registry.snapshot()
        self.assertFalse(before.ready)
        self.assertIn("memory_database_not_initialized", before.reasons)

        await registry.mark_memory_initialized(1)
        await registry.record_memory_load(loaded_context_count=2)
        await registry.record_memory_write(loaded_context_count=2)
        ready = await registry.snapshot()
        self.assertTrue(ready.ready)
        self.assertEqual(ready.memory_status.loaded_context_count, 2)
        self.assertIsNotNone(ready.memory_status.last_successful_write_at_utc)

        await registry.record_memory_error(ErrorCategory.DATABASE)
        degraded = await registry.snapshot()
        self.assertTrue(degraded.degraded)
        self.assertEqual(degraded.memory_status.last_error_category, ErrorCategory.DATABASE)

    async def test_recent_error_ring_is_bounded_and_aggregated(self) -> None:
        await self.registry.record_error(ErrorCategory.RATE_LIMITED)
        await self.registry.record_error(ErrorCategory.QUOTA_DENIED)
        await self.registry.record_error(ErrorCategory.RATE_LIMITED)
        summaries = await self.registry.recent_errors(hours=1)
        self.assertEqual(len(summaries), 2)
        counts = {item.category: item.count for item in summaries}
        self.assertEqual(counts[ErrorCategory.RATE_LIMITED], 1)
        self.assertEqual(counts[ErrorCategory.QUOTA_DENIED], 1)
