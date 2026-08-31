"""Tests for expiring, source-safe image research diagnostic traces."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from handlers.admin_image_trace import AdminImageTraceHandler, format_trace_detail
from handlers.discord_response_sender import DiscordResponseSender
from handlers.message_chat import MessageChatHandler
from services.chat_service import ChatResult
from services.context_key_factory import ContextKeyFactory
from services.context_scope import ContextScope
from services.image_research_debug_trace import (
    ImageResearchDebugTraceRepository,
    ImageResearchDiagnosticTraceSettings,
)
from services.message_trigger import ContextTriggerMode, MessageTrigger
from services.search.image_research_backend import (
    ImageResearchEvidence,
    ImageResearchResult,
)
from services.search.serpapi_lens_models import (
    NormalizedLensVisualMatch,
    SerpApiLensResult,
)


def _result(*, match_count: int = 4) -> ImageResearchResult:
    matches = tuple(
        NormalizedLensVisualMatch(
            position=index,
            title=f"Result {index}",
            source=f"Source {index}",
            source_domain=f"source-{index}.example",
            target_url=(
                "https://cdn.discordapp.com/attachments/private-input"
                if index == match_count
                else f"https://source-{index}.example/article"
            ),
            exact_match=index == 1,
            result_type="visual_match",
        )
        for index in range(1, match_count + 1)
    )
    return ImageResearchResult(
        status="probable",
        entity_name="Fixture Entity",
        entity_type="character",
        aliases=("Fixture Alias",),
        confidence=0.85,
        evidence=ImageResearchEvidence(
            None,
            None,
            SerpApiLensResult(
                search_status="success",
                search_id="fixture",
                duration_ms=1,
                visual_matches=matches,
                raw_visual_match_count=match_count,
                search_invoked=True,
            ),
        ),
        citations=(),
        answer_basis="serpapi_lens_consensus",
        provider_name="serpapi_lens",
        preparation=None,
        work_name="Fixture Work",
        supporting_result_positions=tuple(range(1, match_count + 1)),
        supporting_domains=tuple(f"source-{index}.example" for index in range(1, match_count + 1)),
    )


class _FakeChannel:
    id = 10

    def typing(self) -> "_FakeTyping":
        return _FakeTyping()


class _FakeTyping:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(
        self, exc_type: object, exc: object, traceback: object
    ) -> None:
        return None


class _TraceChatService:
    def __init__(self, result: ImageResearchResult) -> None:
        self.context_key_factory = ContextKeyFactory(ContextScope.CHANNEL)
        self._result = result
        self.call_count = 0

    async def chat(self, request: object) -> ChatResult:
        self.call_count += 1
        return ChatResult(
            "這應該是《Fixture Work》的角色「Fixture Entity」。",
            request_id=getattr(request, "request_id"),
            image_research_result=self._result,
        )


class _FakeMessage:
    def __init__(self, *, content: str, reference: object | None = None) -> None:
        self.id = 700
        self.content = content
        self.author = SimpleNamespace(id=100, display_name="Requester", bot=False)
        self.webhook_id = None
        self.guild = SimpleNamespace(id=1)
        self.channel = _FakeChannel()
        self.reference = reference
        self.attachments = ()
        self.replies: list[str] = []

    async def reply(self, content: str, *, mention_author: bool = False) -> object:
        del mention_author
        self.replies.append(content)
        return SimpleNamespace(id=900)


class ImageResearchDebugTraceRepositoryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.path = Path(self._temporary_directory.name) / "usage.sqlite3"
        self.repository = ImageResearchDebugTraceRepository(
            self.path,
            ImageResearchDiagnosticTraceSettings(
                enabled=True,
                retention_minutes=60,
                max_records=500,
                owner_lookup_enabled=True,
            ),
        )
        await self.repository.initialize()

    async def asyncTearDown(self) -> None:
        self._temporary_directory.cleanup()

    async def test_trace_persists_only_bounded_safe_lens_metadata_across_restart(self) -> None:
        await self.repository.write(
            request_id="request-1",
            request_message_id=100,
            response_message_id=200,
            intent="external_identification",
            result=_result(),
            final_answer="這應該是《Fixture Work》的角色「Fixture Entity」。",
        )

        restarted = ImageResearchDebugTraceRepository(
            self.path,
            ImageResearchDiagnosticTraceSettings(),
        )
        trace = await restarted.get_by_response_message_id(200)

        self.assertIsNotNone(trace)
        assert trace is not None
        self.assertEqual("serpapi_lens", trace.backend)
        self.assertEqual("probable", trace.consensus_status)
        self.assertEqual(3, len(trace.supporting_evidence))
        self.assertEqual(4, len(trace.normalized_lens_matches))
        self.assertIsNone(trace.normalized_lens_matches[-1]["target_url"])
        database_text = self.path.read_bytes().decode("latin-1", errors="ignore")
        self.assertNotIn("private-input", database_text)
        self.assertNotIn("SERPAPI_API_KEY", database_text)
        self.assertNotIn("base64", database_text.casefold())

    async def test_expired_trace_is_cleaned_and_cannot_be_returned(self) -> None:
        await self.repository.write(
            request_id="request-2",
            request_message_id=101,
            response_message_id=201,
            intent="external_identification",
            result=_result(),
            final_answer="answer",
        )
        with closing(sqlite3.connect(self.path)) as connection:
            connection.execute(
                "UPDATE image_research_debug_trace SET expires_at = ?",
                ((datetime.now(UTC) - timedelta(minutes=1)).isoformat(),),
            )
            connection.commit()

        self.assertIsNone(await self.repository.get_by_response_message_id(201))
        self.assertEqual((), await self.repository.recent())

    async def test_record_cap_removes_the_oldest_trace(self) -> None:
        capped = ImageResearchDebugTraceRepository(
            self.path,
            ImageResearchDiagnosticTraceSettings(max_records=1),
        )
        await capped.initialize()
        for request_id, response_id in (("first", 301), ("second", 302)):
            await capped.write(
                request_id=request_id,
                request_message_id=response_id - 100,
                response_message_id=response_id,
                intent="external_identification",
                result=_result(),
                final_answer=request_id,
            )

        traces = await capped.recent()

        self.assertEqual(1, len(traces))
        self.assertEqual("second", traces[0].request_id)

    async def test_owner_lookup_by_message_and_search_uses_only_unexpired_traces(self) -> None:
        await self.repository.write(
            request_id="request-3",
            request_message_id=102,
            response_message_id=202,
            intent="external_identification",
            result=_result(),
            final_answer="Fixture answer",
        )
        handler = AdminImageTraceHandler(self.repository, owner_lookup_enabled=True)

        by_message = await handler.by_message_id(202)
        results = await handler.search("Fixture Work")

        self.assertIsNotNone(by_message)
        self.assertEqual(1, len(results))
        assert by_message is not None
        detail = format_trace_detail(by_message)
        self.assertIn("supporting sources", detail)
        self.assertNotIn("private-input", detail)

    async def test_reply_source_request_shows_at_most_three_supported_sources(self) -> None:
        await self.repository.write(
            request_id="request-4",
            request_message_id=103,
            response_message_id=500,
            intent="external_identification",
            result=_result(),
            final_answer="answer",
        )
        referenced = SimpleNamespace(
            id=500,
            author=SimpleNamespace(id=999, display_name="AMI", bot=True),
            content="這應該是「Fixture Entity」。",
            webhook_id=None,
            created_at=datetime.now(UTC),
            attachments=(),
        )
        message = _FakeMessage(
            content="來源",
            reference=SimpleNamespace(message_id=500, resolved=referenced),
        )
        handler = MessageChatHandler(
            SimpleNamespace(),
            MessageTrigger(("AMI",), ContextTriggerMode.CONTAINS, case_sensitive=False),
            bot_user_id=999,
            response_sender=DiscordResponseSender(),
            image_research_trace_repository=self.repository,
        )

        await handler.handle_message(message)  # type: ignore[arg-type]

        self.assertEqual(1, len(message.replies))
        self.assertEqual(3, message.replies[0].count("https://source-"))
        self.assertNotIn("private-input", message.replies[0])

    async def test_completed_natural_image_answer_links_the_response_message_to_its_trace(self) -> None:
        service = _TraceChatService(_result())
        message = _FakeMessage(content="AMI identify this image")
        handler = MessageChatHandler(
            service,  # type: ignore[arg-type]
            MessageTrigger(("AMI",), ContextTriggerMode.CONTAINS, case_sensitive=False),
            bot_user_id=999,
            response_sender=DiscordResponseSender(),
            image_research_trace_repository=self.repository,
        )

        await handler.handle_message(message)  # type: ignore[arg-type]

        self.assertEqual(1, service.call_count)
        trace = await self.repository.get_by_response_message_id(900)
        self.assertIsNotNone(trace)
        assert trace is not None
        self.assertEqual(700, trace.request_message_id)
        self.assertEqual(900, trace.response_message_id)

    async def test_expired_reply_trace_reports_research_is_required_again(self) -> None:
        referenced = SimpleNamespace(
            id=999,
            author=SimpleNamespace(id=999, display_name="AMI", bot=True),
            content="old identification",
            webhook_id=None,
            created_at=datetime.now(UTC),
            attachments=(),
        )
        message = _FakeMessage(
            content="有連結嗎",
            reference=SimpleNamespace(message_id=999, resolved=referenced),
        )
        handler = MessageChatHandler(
            SimpleNamespace(),
            MessageTrigger(("AMI",), ContextTriggerMode.CONTAINS, case_sensitive=False),
            bot_user_id=999,
            response_sender=DiscordResponseSender(),
            image_research_trace_repository=self.repository,
        )

        await handler.handle_message(message)  # type: ignore[arg-type]

        self.assertEqual(["這次辨識的暫存來源已過期，需要重新搜尋圖片。"], message.replies)


if __name__ == "__main__":
    unittest.main()
