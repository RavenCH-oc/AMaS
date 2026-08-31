"""Tests for the last-resort Discord message dispatch boundary."""

import unittest

from handlers.safe_message_dispatch import dispatch_natural_message_safely


class _Message:
    id = 42
    content = "must not appear in logs"


class _FailingHandler:
    async def handle_message(self, message: object) -> None:
        raise RuntimeError("must not appear in logs")


class SafeMessageDispatchTests(unittest.IsolatedAsyncioTestCase):
    async def test_unexpected_message_failure_is_contained_without_content_logging(self) -> None:
        with self.assertLogs("handlers.safe_message_dispatch", level="ERROR") as logs:
            await dispatch_natural_message_safely(_FailingHandler(), _Message())

        rendered = "\n".join(logs.output)
        self.assertIn("message_id=42", rendered)
        self.assertIn("error_type=RuntimeError", rendered)
        self.assertNotIn("must not appear in logs", rendered)
