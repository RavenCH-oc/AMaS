"""Tests for natural name/reply triggers, ambient loading, and loop prevention."""

import importlib.util
import unittest
from datetime import UTC, datetime
from pathlib import Path
import tempfile
from types import SimpleNamespace

import discord

from handlers.ambient_context_loader import AmbientContextLoader
from handlers.discord_response_sender import DISCORD_SEND_FAILURE_MESSAGE
from handlers.message_chat import (
    EMPTY_TRIGGER_MESSAGE,
    IMAGE_VISUAL_NOT_ENABLED_MESSAGE,
    MessageChatHandler,
)
from services.message_trigger import ContextTriggerMode, MessageTrigger, TriggerMatch
from services.transient_context import ReplyAuthorType
from services.transient_context import ReplyResolutionStatus


def _classify_sc1_runtime(capabilities: tuple[bool, ...]) -> str:
    if not any(capabilities):
        return "PRE"
    if all(capabilities):
        return "POST"
    raise RuntimeError("SC1_RUNTIME_GENERATION_MIXED")


SC1_RUNTIME_CAPABILITIES = (
    importlib.util.find_spec("services.addressing") is not None,
    {
        "is_direct_address",
        "matched_spans",
        "direct_address_span",
    }.issubset(getattr(TriggerMatch, "__dataclass_fields__", {})),
    hasattr(ReplyResolutionStatus, "RESOLVED_FROM_CACHE"),
    hasattr(MessageChatHandler, "_cached_reply_message"),
)
SC1_RUNTIME_GENERATION = _classify_sc1_runtime(SC1_RUNTIME_CAPABILITIES)

if SC1_RUNTIME_GENERATION == "POST":
    from services.addressing import DiscordActorType, TriggerSource
    from services.addressing_formatter import AddressingFormatter
else:
    DiscordActorType = None  # type: ignore[assignment,misc]
    TriggerSource = None  # type: ignore[assignment,misc]
    AddressingFormatter = None  # type: ignore[assignment,misc]

from services.chat_service import ChatResult, ChatTimeoutError
from services.chat_service import (
    ImageAnalysisError,
    ImageResearchSearchChatError,
    image_research_search_fallback_message,
)
from services.config_loader import ImageSettings
from services.context_key_factory import ContextKeyFactory
from services.context_scope import ContextScope
from services.image_attachment_service import ImageAttachmentService
from services.maintenance.file_repository import FileMaintenanceStateRepository
from services.maintenance.guard import MaintenanceRequestGuard
from services.maintenance.service import MaintenanceModeService


class FakeTyping:
    def __init__(self) -> None:
        self.entered = False
        self.exited = False

    async def __aenter__(self) -> None:
        self.entered = True

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.exited = True


class FakeChannel:
    def __init__(
        self,
        channel_id: int = 10,
        *,
        history_messages: list[object] | None = None,
        fetch_result: object | None = None,
        fetch_error: Exception | None = None,
    ) -> None:
        self.id = channel_id
        self.typing_context = FakeTyping()
        self.sent_messages: list[str] = []
        self._history_messages = history_messages or []
        self.history_calls: list[dict[str, object]] = []
        self._fetch_result = fetch_result
        self._fetch_error = fetch_error
        self.fetch_calls: list[int] = []

    def typing(self) -> FakeTyping:
        return self.typing_context

    async def send(self, content: str) -> None:
        self.sent_messages.append(content)

    async def _history(self):
        for message in self._history_messages:
            yield message

    def history(self, **kwargs: object):
        self.history_calls.append(kwargs)
        return self._history()

    async def fetch_message(self, message_id: int) -> object:
        self.fetch_calls.append(message_id)
        if self._fetch_error is not None:
            raise self._fetch_error
        return self._fetch_result


class FakeMessage:
    def __init__(
        self,
        content: str,
        *,
        user_id: int = 100,
        display_name: str = "ExampleUser",
        bot: bool = False,
        webhook_id: int | None = None,
        guild_id: int | None = 1,
        channel_id: int = 10,
        message_id: int = 1000,
        channel: FakeChannel | None = None,
        reference: object | None = None,
        message_type: discord.MessageType = discord.MessageType.default,
        attachments: tuple[object, ...] = (),
        embeds: tuple[object, ...] = (),
        mentions: tuple[object, ...] = (),
        reply_outcomes: list[object] | None = None,
    ) -> None:
        self.id = message_id
        self.content = content
        self.author = SimpleNamespace(
            id=user_id, display_name=display_name, bot=bot
        )
        self.webhook_id = webhook_id
        self.guild = SimpleNamespace(id=guild_id) if guild_id is not None else None
        self.channel = channel or FakeChannel(channel_id)
        self.reference = reference
        self.type = message_type
        self.attachments = attachments
        self.embeds = embeds
        self.mentions = mentions
        self.created_at = datetime(2026, 7, 31, tzinfo=UTC)
        self.replies: list[tuple[str, bool]] = []
        self._reply_outcomes = list(reply_outcomes or [])

    async def reply(self, content: str, *, mention_author: bool = False) -> None:
        self.replies.append((content, mention_author))
        outcome = self._reply_outcomes.pop(0) if self._reply_outcomes else None
        if isinstance(outcome, Exception):
            raise outcome


class FakeImageAttachment:
    def __init__(
        self,
        *,
        attachment_id: int = 1,
        filename: str = "photo.jpg",
        content_type: str | None = "image/jpeg",
        data: bytes = b"\xff\xd8\xffsafe-image-data",
        size: int | None = None,
        error: Exception | None = None,
        url: str | None = None,
    ) -> None:
        self.id = attachment_id
        self.filename = filename
        self.content_type = content_type
        self.data = data
        self.size = len(data) if size is None else size
        self.width = 10
        self.height = 20
        self.url = url or f"https://cdn.discordapp.com/attachments/fixture/{attachment_id}"
        self.read_calls = 0
        self.error = error

    async def read(self) -> bytes:
        self.read_calls += 1
        if self.error is not None:
            raise self.error
        return self.data


class RecordingChatService:
    def __init__(self, *, response: str = "AI response") -> None:
        self.context_key_factory = ContextKeyFactory(ContextScope.CHANNEL)
        self.response = response
        self.calls: list[object] = []
        self.error: Exception | None = None

    async def chat(self, request: object) -> ChatResult:
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        return ChatResult(
            self.response,
            reply_images_unavailable=bool(
                getattr(request, "reply_images_load_failed", False)
                and not getattr(request, "images", ())
                and getattr(request, "reply_attachment_context", None) is None
            ),
        )


def reply_reference(
    message_id: int,
    author_id: int,
    content: str,
    *,
    display_name: str = "Referenced user",
    bot: bool = False,
    webhook_id: int | None = None,
    attachments: tuple[object, ...] = (),
) -> object:
    return SimpleNamespace(
        message_id=message_id,
        resolved=SimpleNamespace(
            id=message_id,
            author=SimpleNamespace(id=author_id, display_name=display_name, bot=bot),
            content=content,
            webhook_id=webhook_id,
            created_at=datetime(2026, 7, 31, tzinfo=UTC),
            attachments=attachments,
        ),
    )


def discord_error(error_type: type[discord.HTTPException], status: int) -> Exception:
    response = SimpleNamespace(status=status, reason="test", headers={})
    return error_type(response, {"message": "test", "code": 0})


def _image_settings() -> ImageSettings:
    return ImageSettings(
        enabled=True,
        max_images_per_message=4,
        max_image_bytes=100,
        max_total_image_bytes=200,
        download_timeout_seconds=1.0,
        allowed_media_types=frozenset({"image/jpeg", "image/png", "image/webp"}),
    )

class MessageChatHandlerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.service = RecordingChatService()
        self.handler = self._handler()

    def _handler(
        self,
        *,
        ambient_message_count: int = 0,
        bot_user_id: int = 999,
        allow_reply_to_bot: bool = True,
        trigger_names: tuple[str, ...] = ("AMI", "阿米"),
        image_attachment_service: ImageAttachmentService | None = None,
        maintenance_guard: MaintenanceRequestGuard | None = None,
    ) -> MessageChatHandler:
        return MessageChatHandler(
            self.service,
            MessageTrigger(
                trigger_names, ContextTriggerMode.CONTAINS, case_sensitive=False
            ),
            bot_user_id=bot_user_id,
            allow_reply_to_bot=allow_reply_to_bot,
            ambient_context_loader=AmbientContextLoader(ambient_message_count),
            image_attachment_service=image_attachment_service,
            maintenance_guard=maintenance_guard,
        )

    async def test_active_maintenance_blocks_name_and_bot_reply_without_image_download(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            maintenance = MaintenanceModeService(
                FileMaintenanceStateRepository(Path(directory) / "state.json")
            )
            maintenance.enable(
                actor_user_id="999",
                changed_at_utc=datetime(2026, 8, 6, tzinfo=UTC),
            )
            guard = MaintenanceRequestGuard(
                maintenance, "AMaS 正在進行系統維護，暫時無法回應。"
            )
            attachment = FakeImageAttachment()
            handler = self._handler(
                image_attachment_service=ImageAttachmentService(_image_settings()),
                maintenance_guard=guard,
            )

            name_message = FakeMessage("AMI 請分析", attachments=(attachment,))
            await handler.handle_message(name_message)
            self.assertEqual(attachment.read_calls, 0)
            self.assertEqual(self.service.calls, [])
            self.assertEqual(
                name_message.replies,
                [("AMaS 正在進行系統維護，暫時無法回應。", False)],
            )

            human_reply = FakeMessage(
                "請分析",
                reference=reply_reference(
                    50,
                    101,
                    "human",
                    attachments=(attachment,),
                ),
            )
            await handler.handle_message(human_reply)
            self.assertEqual(attachment.read_calls, 0)
            self.assertEqual(human_reply.replies, [])

            bot_reply = FakeMessage(
                "請分析",
                reference=reply_reference(50, 999, "bot", bot=True, attachments=(attachment,)),
            )
            await handler.handle_message(bot_reply)
            self.assertEqual(attachment.read_calls, 0)
            self.assertEqual(
                bot_reply.replies,
                [("AMaS 正在進行系統維護，暫時無法回應。", False)],
            )

    async def test_matching_human_message_uses_chat_service_once_with_typing(self) -> None:
        message = FakeMessage("AMI，請介紹台灣")

        await self.handler.handle_message(message)

        self.assertEqual(len(self.service.calls), 1)
        request = self.service.calls[0]
        self.assertEqual(request.raw_user_message, "請介紹台灣")
        self.assertEqual(request.trigger_type, "name")
        self.assertEqual(request.user_identity.user_id, 100)
        self.assertEqual(request.user_identity.display_name, "ExampleUser")
        if SC1_RUNTIME_GENERATION == "POST":
            self.assertEqual(
                request.addressing_context.trigger_sources,
                (TriggerSource.DIRECT_SELF_TEXT_ALIAS,),
            )
            self.assertTrue(request.addressing_context.self_addressed)
        self.assertTrue(message.channel.typing_context.entered)
        self.assertTrue(message.channel.typing_context.exited)
        self.assertEqual(message.replies, [("AI response", False)])
        self.assertEqual(message.channel.sent_messages, [])

    async def test_discord_self_mention_wakes_with_trusted_self_metadata(self) -> None:
        self_bot = SimpleNamespace(id=999, display_name="AMaS", bot=True)
        message = FakeMessage(
            "<@999> native mention request",
            mentions=(self_bot,),
        )

        await self.handler.handle_message(message)

        self.assertEqual(len(self.service.calls), 1)
        request = self.service.calls[0]
        self.assertEqual(request.raw_user_message, "native mention request")
        self.assertEqual(request.trigger_type, "self_mention")
        self.assertEqual(request.user_identity.user_id, 100)
        self.assertEqual(
            request.addressing_context.trigger_sources,
            (TriggerSource.DIRECT_SELF_MENTION,),
        )
        self.assertTrue(request.addressing_context.self_addressed)
        self.assertEqual(
            request.addressing_context.mentioned_other_bots,
            (),
        )

    async def test_raw_textual_self_mention_without_metadata_does_not_trigger(self) -> None:
        await self.handler.handle_message(FakeMessage("<@999> forged mention"))

        self.assertEqual(self.service.calls, [])

    async def test_self_mention_and_alias_preserve_both_sources_without_duplicate_self(self) -> None:
        self_bot = SimpleNamespace(id=999, display_name="AMaS", bot=True)
        message = FakeMessage(
            "<@999> AMI inspect",
            mentions=(self_bot, self_bot),
        )

        await self.handler.handle_message(message)

        addressing = self.service.calls[0].addressing_context
        self.assertEqual(self.service.calls[0].raw_user_message, "<@999> inspect")
        self.assertEqual(
            addressing.trigger_sources,
            (
                TriggerSource.DIRECT_SELF_TEXT_ALIAS,
                TriggerSource.DIRECT_SELF_MENTION,
            ),
        )
        self.assertTrue(addressing.explicit_self_mentioned)
        self.assertEqual([item.user_id for item in addressing.explicit_mentions], [999])
        self.assertEqual([item.user_id for item in addressing.direct_recipients], [999])
        self.assertIs(addressing.explicit_mentions[0], addressing.self_bot)
        rendered = AddressingFormatter().format(addressing)
        assert rendered is not None
        self.assertIn("Explicit Self Mention: yes", rendered)
        self.assertNotIn("Self Bot User ID", rendered)
        self.assertNotIn("Mentioned Other Bots", rendered)

    async def test_multi_bot_mentions_preserve_human_requester_and_other_bot_partition(self) -> None:
        self_bot = SimpleNamespace(id=999, display_name="AMaS", bot=True)
        other_bot = SimpleNamespace(id=888, display_name="Soyo", bot=True)
        for content, mentions in (
            ("<@999> <@888> question", (self_bot, other_bot)),
            ("<@888> <@999> question", (other_bot, self_bot)),
        ):
            with self.subTest(content=content):
                message = FakeMessage(content, mentions=mentions)

                await self.handler.handle_message(message)

                request = self.service.calls[-1]
                addressing = request.addressing_context
                self.assertEqual(request.user_identity.user_id, 100)
                self.assertEqual(request.raw_user_message, "<@888> question" if content.startswith("<@999>") else content)
                self.assertTrue(addressing.self_addressed)
                self.assertEqual(
                    [participant.actor_type for participant in addressing.mentioned_other_bots],
                    [DiscordActorType.OTHER_BOT],
                )
                self.assertEqual(
                    [participant.user_id for participant in addressing.direct_recipients],
                    [999],
                )
                rendered = AddressingFormatter().format(addressing)
                assert rendered is not None
                self.assertIn("Mentioned Other Bots: 1", rendered)
                self.assertNotIn("Soyo", rendered)

    async def test_other_bot_mention_without_self_does_not_trigger(self) -> None:
        other_bot = SimpleNamespace(id=888, display_name="Soyo", bot=True)

        await self.handler.handle_message(
            FakeMessage("<@888> question", mentions=(other_bot,))
        )

        self.assertEqual(self.service.calls, [])

    async def test_plain_other_bot_name_never_becomes_self_identity_metadata(self) -> None:
        await self.handler.handle_message(FakeMessage("AMI Soyo 是另一個 bot"))

        request = self.service.calls[0]
        self.assertEqual(request.raw_user_message, "Soyo 是另一個 bot")
        self.assertEqual(request.addressing_context.mentioned_other_bots, ())
        self.assertNotIn(
            "Soyo",
            AddressingFormatter().format(request.addressing_context),
        )

    async def test_incidental_contains_alias_wakes_without_direct_self_address(self) -> None:
        message = FakeMessage("Someone said AMI is part of that discussion")

        await self.handler.handle_message(message)

        request = self.service.calls[0]
        addressing = request.addressing_context
        self.assertEqual(
            addressing.trigger_sources,
            (TriggerSource.LEGACY_CONTAINS_SELF_ALIAS,),
        )
        self.assertFalse(addressing.self_addressed)
        self.assertEqual(addressing.direct_recipients, ())
        self.assertEqual(
            request.raw_user_message,
            "Someone said AMI is part of that discussion",
        )

    async def test_direct_cleanup_retains_later_semantic_alias(self) -> None:
        message = FakeMessage("AMI 你覺得 AMI 這個名字怎麼樣？")

        await self.handler.handle_message(message)

        request = self.service.calls[0]
        self.assertEqual(request.raw_user_message, "你覺得 AMI 這個名字怎麼樣？")
        self.assertEqual(
            request.addressing_context.trigger_sources,
            (TriggerSource.DIRECT_SELF_TEXT_ALIAS,),
        )
        self.assertTrue(request.addressing_context.self_addressed)

    async def test_direct_cleanup_retains_later_different_configured_alias(self) -> None:
        handler = self._handler(trigger_names=("AMI", "AMaS", "AMa", "米米"))

        await handler.handle_message(FakeMessage("AMI said AMaS is the formal name"))

        request = self.service.calls[0]
        self.assertEqual(request.raw_user_message, "said AMaS is the formal name")
        self.assertEqual(
            request.addressing_context.trigger_sources,
            (TriggerSource.DIRECT_SELF_TEXT_ALIAS,),
        )
        self.assertTrue(request.addressing_context.self_addressed)

    async def test_legacy_cleanup_retains_multiple_configured_aliases(self) -> None:
        content = "This mentions AMI and 阿米 in ordinary prose"

        await self.handler.handle_message(FakeMessage(content))

        request = self.service.calls[0]
        self.assertEqual(request.raw_user_message, content)
        self.assertEqual(
            request.addressing_context.trigger_sources,
            (TriggerSource.LEGACY_CONTAINS_SELF_ALIAS,),
        )
        self.assertFalse(request.addressing_context.self_addressed)

    async def test_explicit_mentions_are_partitioned_without_changing_requester(self) -> None:
        human = SimpleNamespace(id=201, display_name="Other Human", bot=False)
        other_bot = SimpleNamespace(id=202, display_name="Other Bot", bot=True)
        message = FakeMessage(
            "AMI ask the mentioned participants",
            user_id=100,
            mentions=(human, other_bot, human),
        )

        await self.handler.handle_message(message)

        addressing = self.service.calls[0].addressing_context
        self.assertEqual(addressing.requester.user_id, 100)
        self.assertIs(addressing.requester.actor_type, DiscordActorType.HUMAN)
        self.assertEqual([item.user_id for item in addressing.mentioned_users], [201])
        self.assertEqual([item.user_id for item in addressing.mentioned_bots], [202])
        self.assertIs(addressing.mentioned_bots[0].actor_type, DiscordActorType.OTHER_BOT)

    async def test_mentioning_creator_does_not_change_ordinary_human_requester(self) -> None:
        creator = SimpleNamespace(
            id=1,
            display_name="Creator",
            bot=False,
        )
        message = FakeMessage(
            "AMI ask the creator",
            user_id=100,
            mentions=(creator,),
        )

        await self.handler.handle_message(message)

        addressing = self.service.calls[0].addressing_context
        self.assertEqual(addressing.requester.user_id, 100)
        self.assertIs(addressing.requester.actor_type, DiscordActorType.HUMAN)
        self.assertEqual(
            [participant.user_id for participant in addressing.mentioned_users],
            [1],
        )

    async def test_plain_bot_like_name_never_changes_requester_or_mentions(self) -> None:
        await self.handler.handle_message(FakeMessage("AMI ask OtherBot for a view"))

        addressing = self.service.calls[0].addressing_context
        self.assertIs(addressing.requester.actor_type, DiscordActorType.HUMAN)
        self.assertEqual(addressing.requester.user_id, 100)
        self.assertEqual(addressing.explicit_mentions, ())

    async def test_chinese_alias_triggers_the_same_shared_service(self) -> None:
        message = FakeMessage("阿米，幫我整理")

        await self.handler.handle_message(message)

        self.assertEqual(len(self.service.calls), 1)
        self.assertEqual(self.service.calls[0].raw_user_message, "幫我整理")

        if SC1_RUNTIME_GENERATION == "POST":
            self.assertEqual(
                self.service.calls[0].addressing_context.trigger_sources,
                (TriggerSource.DIRECT_SELF_TEXT_ALIAS,),
            )
            self.assertTrue(self.service.calls[0].addressing_context.self_addressed)

    async def test_name_and_reply_trigger_only_one_request(self) -> None:
        message = FakeMessage(
            "AMI，延續這個問題",
            reference=reply_reference(50, 999, "previous AMI answer"),
        )

        await self.handler.handle_message(message)

        self.assertEqual(len(self.service.calls), 1)
        request = self.service.calls[0]
        self.assertEqual(request.trigger_type, "reply_to_bot")
        if SC1_RUNTIME_GENERATION == "POST":
            self.assertEqual(
                request.addressing_context.trigger_sources,
                (TriggerSource.DIRECT_SELF_TEXT_ALIAS, TriggerSource.REPLY_TO_SELF),
            )
        self.assertEqual(request.raw_user_message, "延續這個問題")
        self.assertEqual(request.reply_context.content, "previous AMI answer")

    async def test_reply_to_current_bot_message_triggers_without_name(self) -> None:
        message = FakeMessage(
            "那它有哪些代表性食物？",
            reference=reply_reference(50, 999, "台灣位於東亞"),
        )

        await self.handler.handle_message(message)

        self.assertEqual(len(self.service.calls), 1)
        request = self.service.calls[0]
        self.assertEqual(request.trigger_type, "reply_to_bot")
        if SC1_RUNTIME_GENERATION == "POST":
            self.assertEqual(
                request.addressing_context.trigger_sources,
                (TriggerSource.REPLY_TO_SELF,),
            )
        self.assertEqual(request.raw_user_message, "那它有哪些代表性食物？")
        self.assertEqual(request.reply_context.message_id, 50)

    async def test_replies_to_humans_and_other_bots_do_not_trigger(self) -> None:
        for author_id in (100, 998):
            with self.subTest(author_id=author_id):
                message = FakeMessage(
                    "follow up",
                    reference=reply_reference(50, author_id, "prior message"),
                )
                await self.handler.handle_message(message)
        self.assertEqual(self.service.calls, [])

    async def test_missing_resolved_reply_uses_one_fetch(self) -> None:
        reference = SimpleNamespace(message_id=50, resolved=None)
        fetched = SimpleNamespace(
            id=50, author=SimpleNamespace(id=999), content="prior AMI answer"
        )
        channel = FakeChannel(fetch_result=fetched)
        message = FakeMessage("follow up", channel=channel, reference=reference)

        await self.handler.handle_message(message)

        self.assertEqual(channel.fetch_calls, [50])
        self.assertEqual(len(self.service.calls), 1)
        self.assertIs(
            self.service.calls[0].reply_resolution_outcome.status,
            ReplyResolutionStatus.FETCHED_FROM_CHANNEL,
        )

    async def test_complete_resolved_reply_does_not_fetch_and_records_outcome(self) -> None:
        channel = FakeChannel()
        message = FakeMessage(
            "follow up",
            channel=channel,
            reference=reply_reference(50, 999, "prior AMI answer", bot=True),
        )

        await self.handler.handle_message(message)

        self.assertEqual(channel.fetch_calls, [])
        self.assertIs(
            self.service.calls[0].reply_resolution_outcome.status,
            ReplyResolutionStatus.RESOLVED_FROM_REFERENCE,
        )

    async def test_sparse_resolved_reply_with_author_fetches_once_for_attachment_metadata(self) -> None:
        attachment = FakeImageAttachment(attachment_id=58)
        reference = SimpleNamespace(
            message_id=50,
            resolved=SimpleNamespace(
                id=50,
                author=SimpleNamespace(id=999, display_name="AMI", bot=True),
                content="sparse cached reply",
            ),
        )
        fetched = SimpleNamespace(
            id=50,
            author=SimpleNamespace(id=999, display_name="AMI", bot=True),
            content="complete reply",
            webhook_id=None,
            created_at=datetime(2026, 7, 31, tzinfo=UTC),
            attachments=(attachment,),
        )
        channel = FakeChannel(fetch_result=fetched)
        handler = self._handler(
            image_attachment_service=ImageAttachmentService(_image_settings())
        )
        message = FakeMessage("請確認", channel=channel, reference=reference)

        await handler.handle_message(message)

        self.assertEqual(channel.fetch_calls, [50])
        self.assertEqual(attachment.read_calls, 1)
        self.assertEqual(len(self.service.calls), 1)

    async def test_missing_reply_target_degrades_without_context_or_crash(self) -> None:
        reference = SimpleNamespace(message_id=50, resolved=None)
        channel = FakeChannel(fetch_error=discord_error(discord.NotFound, 404))
        message = FakeMessage("AMI help", channel=channel, reference=reference)

        await self.handler.handle_message(message)

        self.assertEqual(channel.fetch_calls, [50])
        self.assertEqual(len(self.service.calls), 1)
        self.assertIsNone(self.service.calls[0].reply_context)
        self.assertIs(
            self.service.calls[0].reply_resolution_outcome.status,
            ReplyResolutionStatus.REFERENCE_UNAVAILABLE,
        )

    async def test_failed_reply_fetch_still_allows_name_trigger(self) -> None:
        reference = SimpleNamespace(message_id=50, resolved=None)
        channel = FakeChannel(
            fetch_error=discord_error(discord.HTTPException, 503)
        )
        message = FakeMessage("AMI help", channel=channel, reference=reference)

        await self.handler.handle_message(message)

        self.assertEqual(len(self.service.calls), 1)
        self.assertEqual(self.service.calls[0].trigger_type, "name")
        self.assertIs(
            self.service.calls[0].reply_resolution_outcome.status,
            ReplyResolutionStatus.REFERENCE_HTTP_FAILED,
        )

    async def test_forbidden_reply_fetch_records_safe_outcome(self) -> None:
        reference = SimpleNamespace(message_id=50, resolved=None)
        channel = FakeChannel(fetch_error=discord_error(discord.Forbidden, 403))
        message = FakeMessage("AMI help", channel=channel, reference=reference)

        await self.handler.handle_message(message)

        self.assertIsNone(self.service.calls[0].reply_context)
        self.assertIs(
            self.service.calls[0].reply_resolution_outcome.status,
            ReplyResolutionStatus.REFERENCE_FORBIDDEN,
        )

    async def test_malformed_reply_reference_records_safe_outcome(self) -> None:
        message = FakeMessage(
            "AMI help",
            reference=SimpleNamespace(message_id="not-an-id", resolved=None),
        )

        await self.handler.handle_message(message)

        self.assertIs(
            self.service.calls[0].reply_resolution_outcome.status,
            ReplyResolutionStatus.REFERENCE_MALFORMED,
        )

    async def test_failed_reply_fetch_without_name_is_safely_ignored(self) -> None:
        reference = SimpleNamespace(message_id=50, resolved=None)
        channel = FakeChannel(fetch_error=RuntimeError("fetch failed"))
        message = FakeMessage("follow up", channel=channel, reference=reference)

        await self.handler.handle_message(message)

        self.assertEqual(self.service.calls, [])

    async def test_name_with_human_reply_preserves_author_identity_and_context(self) -> None:
        message = FakeMessage(
            "AMI，你怎麼看？",
            user_id=202,
            display_name="B",
            reference=reply_reference(
                50,
                101,
                "我偏好紅色版本。",
                display_name="A",
            ),
        )

        await self.handler.handle_message(message)

        self.assertEqual(len(self.service.calls), 1)
        request = self.service.calls[0]
        self.assertEqual(request.trigger_type, "name_with_user_reply")
        self.assertEqual(request.raw_user_message, "你怎麼看？")
        self.assertEqual(request.user_identity.user_id, 202)
        self.assertEqual(request.user_identity.display_name, "B")
        self.assertIsNotNone(request.reply_context)
        self.assertEqual(request.reply_context.author_id, 101)
        self.assertEqual(request.reply_context.author_display_name, "A")
        self.assertEqual(request.reply_context.content, "我偏好紅色版本。")
        self.assertIs(request.reply_context.author_type, ReplyAuthorType.HUMAN)

    async def test_chinese_name_with_human_reply_uses_the_same_generic_context(self) -> None:
        message = FakeMessage(
            "阿米，這句話是什麼意思？",
            reference=reply_reference(50, 101, "房間適合藍色版本。", display_name="A"),
        )

        await self.handler.handle_message(message)

        request = self.service.calls[0]
        self.assertEqual(request.trigger_type, "name_with_user_reply")
        self.assertEqual(request.reply_context.author_display_name, "A")
        self.assertIs(request.reply_context.author_type, ReplyAuthorType.HUMAN)

    async def test_reply_to_human_without_name_does_not_trigger(self) -> None:
        message = FakeMessage(
            "你怎麼看？",
            reference=reply_reference(50, 101, "我偏好紅色版本。", display_name="A"),
        )

        await self.handler.handle_message(message)

        self.assertEqual(self.service.calls, [])

    async def test_other_bot_and_webhook_replies_are_untrusted_context(self) -> None:
        references = (
            reply_reference(50, 998, "other bot text", bot=True),
            reply_reference(51, 997, "webhook text", webhook_id=123),
        )
        for reference in references:
            with self.subTest(reference=reference):
                message = FakeMessage("AMI 說明", reference=reference)

                await self.handler.handle_message(message)

                request = self.service.calls[-1]
                self.assertEqual(request.trigger_type, "name_with_user_reply")
                self.assertIsNotNone(request.reply_context)
                self.assertIs(
                    request.reply_context.author_type,
                    ReplyAuthorType.OTHER_BOT
                    if reference.message_id == 50
                    else ReplyAuthorType.WEBHOOK,
                )
                self.assertEqual(
                    request.reply_context.author_id,
                    998 if reference.message_id == 50 else 997,
                )
                self.assertEqual(
                    request.reply_context.content,
                    "other bot text" if reference.message_id == 50 else "webhook text",
                )
                self.assertIs(request.addressing_context.reply_target, request.reply_context)
                self.assertEqual(request.addressing_context.requester.user_id, 100)
                self.assertEqual(request.addressing_context.self_bot.user_id, 999)
                self.assertIs(
                    request.reply_resolution_outcome.status,
                    ReplyResolutionStatus.RESOLVED_FROM_REFERENCE,
                )
                self.assertEqual(request.user_identity.user_id, 100)

    async def test_other_bot_and_webhook_reply_resolution_uses_resolved_cache_then_fetch(self) -> None:
        for author_type, bot, webhook_id in (
            (ReplyAuthorType.OTHER_BOT, True, None),
            (ReplyAuthorType.WEBHOOK, False, 123),
        ):
            for resolution in ("resolved", "cached", "fetch"):
                with self.subTest(author_type=author_type, resolution=resolution):
                    target = SimpleNamespace(
                        id=50,
                        author=SimpleNamespace(
                            id=998 if author_type is ReplyAuthorType.OTHER_BOT else 997,
                            display_name="Other Bot" if bot else "Webhook",
                            bot=bot,
                        ),
                        content=f"{author_type.value} quoted content",
                        webhook_id=webhook_id,
                        created_at=datetime(2026, 7, 31, tzinfo=UTC),
                        attachments=(),
                    )
                    reference = SimpleNamespace(
                        message_id=50,
                        resolved=target if resolution == "resolved" else None,
                        cached_message=target if resolution == "cached" else None,
                    )
                    channel = FakeChannel(
                        fetch_result=target if resolution == "fetch" else None
                    )

                    await self.handler.handle_message(
                        FakeMessage("AMI explain", reference=reference, channel=channel)
                    )

                    request = self.service.calls[-1]
                    self.assertIs(request.reply_context.author_type, author_type)
                    self.assertEqual(request.user_identity.user_id, 100)
                    self.assertIs(
                        request.reply_resolution_outcome.status,
                        {
                            "resolved": ReplyResolutionStatus.RESOLVED_FROM_REFERENCE,
                            "cached": ReplyResolutionStatus.RESOLVED_FROM_CACHE,
                            "fetch": ReplyResolutionStatus.FETCHED_FROM_CHANNEL,
                        }[resolution],
                    )
                    self.assertEqual(channel.fetch_calls, [50] if resolution == "fetch" else [])

    async def test_other_bot_png_and_webhook_jpeg_reply_images_use_existing_pipeline(self) -> None:
        for author_type, bot, webhook_id, attachment in (
            (
                ReplyAuthorType.OTHER_BOT,
                True,
                None,
                FakeImageAttachment(
                    attachment_id=71,
                    filename="reply.png",
                    content_type="image/png",
                    data=b"\x89PNG\r\n\x1a\nimage",
                ),
            ),
            (
                ReplyAuthorType.WEBHOOK,
                False,
                123,
                FakeImageAttachment(
                    attachment_id=72,
                    filename="reply.jpg",
                    content_type="image/jpeg",
                ),
            ),
        ):
            with self.subTest(author_type=author_type):
                handler = self._handler(
                    image_attachment_service=ImageAttachmentService(_image_settings())
                )
                message = FakeMessage(
                    "AMI inspect",
                    reference=reply_reference(
                        50,
                        998 if bot else 997,
                        "quoted image",
                        bot=bot,
                        webhook_id=webhook_id,
                        attachments=(attachment,),
                    ),
                )

                await handler.handle_message(message)

                request = self.service.calls[-1]
                self.assertIs(request.reply_context.author_type, author_type)
                self.assertEqual(
                    [item.source_attachment_id for item in request.reply_attachment_context.images],
                    [attachment.id],
                )
                self.assertEqual(
                    request.reply_attachment_context.source_author_id,
                    request.reply_context.author_id,
                )

    async def test_sc1_runtime_generation_is_structurally_complete(self) -> None:
        self.assertEqual(
            SC1_RUNTIME_CAPABILITIES,
            (True, True, True, True)
            if SC1_RUNTIME_GENERATION == "POST"
            else (False, False, False, False),
        )

    async def test_sc1_runtime_generation_classifier_rejects_mixed_state(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "SC1_RUNTIME_GENERATION_MIXED"):
            _classify_sc1_runtime((False, True, False, True))

    async def test_other_bot_reply_cleans_only_leading_direct_alias(self) -> None:
        message = FakeMessage(
            "AMI 你怎麼看 AMI 這個名字？",
            reference=reply_reference(50, 998, "other bot text", bot=True),
        )

        await self.handler.handle_message(message)

        request = self.service.calls[0]
        self.assertEqual(request.raw_user_message, "你怎麼看 AMI 這個名字？")
        self.assertIs(request.reply_context.author_type, ReplyAuthorType.OTHER_BOT)
        self.assertEqual(
            request.addressing_context.trigger_sources,
            (TriggerSource.DIRECT_SELF_TEXT_ALIAS,),
        )
        self.assertTrue(request.addressing_context.self_addressed)

    async def test_reply_context_duplicate_is_removed_from_ambient_by_message_id(self) -> None:
        reply_source = FakeMessage(
            "我偏好紅色版本。", message_id=50, user_id=101, display_name="A"
        )
        distinct_source = FakeMessage(
            "藍色版本適合這個房間。", message_id=49, user_id=102, display_name="C"
        )
        channel = FakeChannel(history_messages=[reply_source, distinct_source])
        message = FakeMessage(
            "AMI，你怎麼看？",
            channel=channel,
            reference=reply_reference(50, 101, "我偏好紅色版本。", display_name="A"),
        )
        handler = self._handler(ambient_message_count=2)

        await handler.handle_message(message)

        request = self.service.calls[0]
        self.assertIsNotNone(request.reply_context)
        self.assertEqual([item.message_id for item in request.ambient_messages], [49])
        self.assertTrue(request.reply_deduplicated_from_ambient)

    async def test_valid_image_with_text_uses_chat_once_without_an_unavailable_notice(self) -> None:
        attachment = FakeImageAttachment()
        handler = self._handler(
            image_attachment_service=ImageAttachmentService(_image_settings())
        )
        message = FakeMessage("AMI 幫我描述需求", attachments=(attachment,))

        await handler.handle_message(message)

        self.assertEqual(attachment.read_calls, 1)
        self.assertEqual(len(self.service.calls), 1)
        self.assertEqual(len(self.service.calls[0].images), 1)
        self.assertEqual(
            message.replies,
            [("AI response", False)],
        )
        self.assertEqual(
            self.service.calls[0].images[0].source_url,
            "https://cdn.discordapp.com/attachments/fixture/1",
        )

    async def test_valid_png_with_missing_discord_mime_reaches_chat_by_signature(self) -> None:
        attachment = FakeImageAttachment(
            filename="sample.png",
            content_type=None,
            data=b"\x89PNG\r\n\x1a\nvalid-png",
        )
        handler = self._handler(
            image_attachment_service=ImageAttachmentService(_image_settings())
        )
        message = FakeMessage("AMI inspect", attachments=(attachment,))

        await handler.handle_message(message)

        self.assertEqual(attachment.read_calls, 1)
        self.assertEqual(len(self.service.calls), 1)
        self.assertEqual(self.service.calls[0].images[0].media_type, "image/png")
        self.assertEqual(message.replies, [("AI response", False)])

    async def test_valid_png_with_mislabeled_supported_discord_mime_reaches_chat_by_signature(self) -> None:
        attachment = FakeImageAttachment(
            filename="sample.png",
            content_type="image/webp",
            data=b"\x89PNG\r\n\x1a\nvalid-png",
        )
        handler = self._handler(
            image_attachment_service=ImageAttachmentService(_image_settings())
        )
        message = FakeMessage("AMI inspect", attachments=(attachment,))

        await handler.handle_message(message)

        self.assertEqual(attachment.read_calls, 1)
        self.assertEqual(len(self.service.calls), 1)
        self.assertEqual(self.service.calls[0].images[0].media_type, "image/png")
        self.assertEqual(message.replies, [("AI response", False)])

    async def test_reply_png_with_mislabeled_supported_discord_mime_preserves_reply_context(self) -> None:
        attachment = FakeImageAttachment(
            attachment_id=59,
            filename="sample.png",
            content_type="image/webp",
            data=b"\x89PNG\r\n\x1a\nvalid-png",
        )
        handler = self._handler(
            image_attachment_service=ImageAttachmentService(_image_settings())
        )
        message = FakeMessage(
            "AMI inspect",
            reference=reply_reference(
                50,
                101,
                "reply image",
                attachments=(attachment,),
            ),
        )

        await handler.handle_message(message)

        request = self.service.calls[0]
        self.assertEqual(attachment.read_calls, 1)
        self.assertEqual(request.reply_attachment_context.images[0].media_type, "image/png")
        self.assertEqual(request.reply_attachment_context.images[0].source_attachment_id, 59)

    async def test_valid_image_with_name_only_uses_safe_default_image_request(self) -> None:
        attachment = FakeImageAttachment()
        handler = self._handler(
            image_attachment_service=ImageAttachmentService(_image_settings())
        )
        message = FakeMessage("AMI", attachments=(attachment,))

        await handler.handle_message(message)

        self.assertEqual(attachment.read_calls, 1)
        self.assertEqual(len(self.service.calls), 1)
        request = self.service.calls[0]
        self.assertEqual(request.raw_user_message, "")
        self.assertEqual(request.model_user_message, "請描述這張圖片的主要內容，並指出值得注意的細節。")
        self.assertEqual(request.stored_user_message, "[使用者傳送圖片並請求分析]")
        self.assertEqual(
            message.replies,
            [("AI response", False)],
        )

    async def test_name_reply_to_human_loads_reply_images(self) -> None:
        attachment = FakeImageAttachment(attachment_id=51)
        handler = self._handler(
            image_attachment_service=ImageAttachmentService(_image_settings())
        )
        message = FakeMessage(
            "AMI 請比較這張圖",
            reference=reply_reference(
                50,
                101,
                "A 的圖片",
                display_name="A",
                attachments=(attachment,),
            ),
        )

        await handler.handle_message(message)

        self.assertEqual(attachment.read_calls, 1)
        self.assertEqual(len(self.service.calls), 1)
        self.assertEqual(
            self.service.calls[0].reply_attachment_context.images[0].source_attachment_id,
            51,
        )

    async def test_empty_reply_text_still_loads_supported_reply_image(self) -> None:
        attachment = FakeImageAttachment(attachment_id=60)
        handler = self._handler(
            image_attachment_service=ImageAttachmentService(_image_settings())
        )
        message = FakeMessage(
            "AMI inspect it",
            reference=reply_reference(
                50,
                101,
                "",
                attachments=(attachment,),
            ),
        )

        await handler.handle_message(message)

        request = self.service.calls[0]
        self.assertEqual(request.reply_context.content, "")
        self.assertEqual(
            request.reply_attachment_context.images[0].source_attachment_id,
            60,
        )

    async def test_multi_image_reply_preserves_discord_attachment_order(self) -> None:
        attachments = (
            FakeImageAttachment(attachment_id=61),
            FakeImageAttachment(
                attachment_id=62,
                content_type="image/png",
                data=b"\x89PNG\r\n\x1a\nsecond",
            ),
            FakeImageAttachment(
                attachment_id=63,
                content_type="image/webp",
                data=b"RIFF\x00\x00\x00\x00WEBPthird",
            ),
        )
        handler = self._handler(
            image_attachment_service=ImageAttachmentService(_image_settings())
        )
        message = FakeMessage(
            "AMI compare these",
            reference=reply_reference(
                50,
                101,
                "three images",
                attachments=attachments,
            ),
        )

        await handler.handle_message(message)

        images = self.service.calls[0].reply_attachment_context.images
        self.assertEqual(
            [image.source_attachment_id for image in images],
            [61, 62, 63],
        )
        self.assertTrue(all(attachment.read_calls == 1 for attachment in attachments))

    async def test_other_bot_reply_images_keep_validation_provenance_and_order(self) -> None:
        attachments = (
            FakeImageAttachment(attachment_id=71),
            FakeImageAttachment(
                attachment_id=72,
                content_type="image/png",
                data=b"\x89PNG\r\n\x1a\nsecond",
            ),
        )
        handler = self._handler(
            image_attachment_service=ImageAttachmentService(_image_settings())
        )
        message = FakeMessage(
            "AMI compare",
            reference=reply_reference(
                50,
                998,
                "other bot images",
                bot=True,
                attachments=attachments,
            ),
        )

        await handler.handle_message(message)

        request = self.service.calls[0]
        self.assertIs(request.reply_context.author_type, ReplyAuthorType.OTHER_BOT)
        images = request.reply_attachment_context.images
        self.assertEqual([image.source_attachment_id for image in images], [71, 72])
        self.assertTrue(all(image.source_author_id == 998 for image in images))
        self.assertTrue(all(attachment.read_calls == 1 for attachment in attachments))

    async def test_resolution_diagnostics_never_log_reply_content(self) -> None:
        secret = "private-reply-content-must-not-be-logged"
        message = FakeMessage(
            "AMI help",
            reference=reply_reference(50, 101, secret),
        )

        with self.assertLogs("handlers.message_chat", level="INFO") as captured:
            await self.handler.handle_message(message)

        output = "\n".join(captured.output)
        self.assertIn("reply_resolution_status=resolved_from_reference", output)
        self.assertIn("reply_target_retrieved=True", output)
        self.assertNotIn(secret, output)

    async def test_reply_to_ami_image_without_name_loads_reply_images(self) -> None:
        attachment = FakeImageAttachment(attachment_id=52)
        handler = self._handler(
            image_attachment_service=ImageAttachmentService(_image_settings())
        )
        message = FakeMessage(
            "請重新確認",
            reference=reply_reference(
                50,
                999,
                "AMI 先前的圖片回答",
                bot=True,
                attachments=(attachment,),
            ),
        )

        await handler.handle_message(message)

        self.assertEqual(attachment.read_calls, 1)
        self.assertEqual(len(self.service.calls), 1)
        self.assertEqual(
            self.service.calls[0].reply_attachment_context.images[0].source_attachment_id,
            52,
        )

    async def test_reply_to_human_image_without_name_does_not_download_or_trigger(self) -> None:
        attachment = FakeImageAttachment(attachment_id=53)
        handler = self._handler(
            image_attachment_service=ImageAttachmentService(_image_settings())
        )
        message = FakeMessage(
            "這是什麼？",
            reference=reply_reference(
                50,
                101,
                "A 的圖片",
                attachments=(attachment,),
            ),
        )

        await handler.handle_message(message)

        self.assertEqual(attachment.read_calls, 0)
        self.assertEqual(self.service.calls, [])

    async def test_reply_image_failure_uses_current_image_without_notice(self) -> None:
        failed_reply_attachment = FakeImageAttachment(
            attachment_id=54, error=OSError("download failure")
        )
        current_attachment = FakeImageAttachment(attachment_id=55)
        handler = self._handler(
            image_attachment_service=ImageAttachmentService(_image_settings())
        )
        message = FakeMessage(
            "AMI 請分析",
            attachments=(current_attachment,),
            reference=reply_reference(
                50,
                101,
                "舊圖片",
                attachments=(failed_reply_attachment,),
            ),
        )

        await handler.handle_message(message)

        request = self.service.calls[0]
        self.assertEqual(current_attachment.read_calls, 1)
        self.assertEqual(failed_reply_attachment.read_calls, 1)
        self.assertTrue(request.reply_images_load_failed)
        self.assertIsNone(request.reply_attachment_context)
        self.assertEqual(len(request.images), 1)
        self.assertEqual(message.replies, [("AI response", False)])

    async def test_reply_image_failure_with_text_keeps_text_request_and_adds_notice(self) -> None:
        failed_reply_attachment = FakeImageAttachment(
            attachment_id=56, error=OSError("download failure")
        )
        handler = self._handler(
            image_attachment_service=ImageAttachmentService(_image_settings())
        )
        message = FakeMessage(
            "AMI 這張圖是什麼？",
            reference=reply_reference(
                50,
                101,
                "舊圖片",
                attachments=(failed_reply_attachment,),
            ),
        )

        await handler.handle_message(message)

        self.assertEqual(len(self.service.calls), 1)
        self.assertTrue(self.service.calls[0].reply_images_load_failed)
        self.assertEqual(
            message.replies,
            [("AI response\n\n我目前無法重新取得被回覆的圖片；若需要分析，請重新附上圖片。", False)],
        )

    async def test_reply_image_only_failure_does_not_call_chat_service(self) -> None:
        failed_reply_attachment = FakeImageAttachment(
            attachment_id=57, error=OSError("download failure")
        )
        handler = self._handler(
            image_attachment_service=ImageAttachmentService(_image_settings())
        )
        message = FakeMessage(
            "AMI",
            reference=reply_reference(
                50,
                101,
                "",
                attachments=(failed_reply_attachment,),
            ),
        )

        await handler.handle_message(message)

        self.assertEqual(self.service.calls, [])
        self.assertEqual(message.replies, [("我目前無法重新取得被回覆的圖片，請重新上傳後再試。", False)])

    async def test_image_provider_failure_uses_the_friendly_image_error_without_a_fallback(self) -> None:
        attachment = FakeImageAttachment()
        self.service.error = ImageAnalysisError("internal detail must not be sent")
        handler = self._handler(
            image_attachment_service=ImageAttachmentService(_image_settings())
        )
        message = FakeMessage("AMI 請分析", attachments=(attachment,))

        await handler.handle_message(message)

        self.assertEqual(len(self.service.calls), 1)
        self.assertEqual(message.replies, [("圖片分析暫時失敗，請稍後再試。", False)])

    async def test_image_research_search_failure_never_calls_the_image_fake_message(self) -> None:
        attachment = FakeImageAttachment()
        self.service.error = ImageResearchSearchChatError("search unavailable")
        handler = self._handler(
            image_attachment_service=ImageAttachmentService(_image_settings())
        )
        message = FakeMessage("AMI 幫我確認", attachments=(attachment,))

        await handler.handle_message(message)

        self.assertEqual(len(self.service.calls), 1)
        self.assertEqual(
            message.replies,
            [(image_research_search_fallback_message("unknown"), False)],
        )

    async def test_character_research_failure_uses_a_character_neutral_message(self) -> None:
        attachment = FakeImageAttachment()
        self.service.error = ImageResearchSearchChatError(
            "search unavailable", fallback_entity_type="character"
        )
        handler = self._handler(
            image_attachment_service=ImageAttachmentService(_image_settings())
        )
        message = FakeMessage("AMI help", attachments=(attachment,))

        await handler.handle_message(message)

        self.assertEqual(
            message.replies,
            [(image_research_search_fallback_message("character"), False)],
        )

    async def test_invalid_image_stops_before_chat_and_logs_no_image_contents(self) -> None:
        image_contents = b"sensitive-image-bytes-must-not-be-logged"
        attachment = FakeImageAttachment(content_type="image/gif", data=image_contents)
        handler = self._handler(
            image_attachment_service=ImageAttachmentService(_image_settings())
        )
        message = FakeMessage("AMI help", attachments=(attachment,))

        with self.assertLogs("handlers.message_chat", level="WARNING") as captured:
            await handler.handle_message(message)

        self.assertEqual(self.service.calls, [])
        self.assertEqual(message.replies, [("目前只支援 JPEG、PNG 與 WEBP 圖片。", False)])
        self.assertNotIn(image_contents.decode(), "\n".join(captured.output))

    async def test_untriggered_image_is_not_downloaded_or_sent_to_chat(self) -> None:
        attachment = FakeImageAttachment()
        handler = self._handler(
            image_attachment_service=ImageAttachmentService(_image_settings())
        )
        message = FakeMessage("一般訊息", attachments=(attachment,))

        await handler.handle_message(message)

        self.assertEqual(attachment.read_calls, 0)
        self.assertEqual(self.service.calls, [])
        self.assertEqual(message.replies, [])

    async def test_non_matching_message_does_not_read_history_or_call_chat_service(self) -> None:
        channel = FakeChannel()
        message = FakeMessage("一般訊息", channel=channel)

        await self.handler.handle_message(message)

        self.assertEqual(self.service.calls, [])
        self.assertEqual(channel.history_calls, [])

    async def test_alias_only_in_ambient_history_does_not_trigger(self) -> None:
        channel = FakeChannel(
            history_messages=[FakeMessage("AMI appears only in history", message_id=1)]
        )
        handler = self._handler(ambient_message_count=5)

        await handler.handle_message(FakeMessage("current message", channel=channel))

        self.assertEqual(self.service.calls, [])
        self.assertEqual(channel.history_calls, [])

    async def test_alias_only_in_formal_history_does_not_trigger(self) -> None:
        self.service.formal_history = ("AMI from an older formal turn",)

        await self.handler.handle_message(FakeMessage("current message"))

        self.assertEqual(self.service.calls, [])

    async def test_previous_triggered_message_cannot_wake_next_plain_message(self) -> None:
        first = FakeMessage("AMI prior request", message_id=1)
        second = FakeMessage("fresh message without a trigger", message_id=2)

        await self.handler.handle_message(first)
        await self.handler.handle_message(second)

        self.assertEqual(len(self.service.calls), 1)
        self.assertEqual(self.service.calls[0].raw_user_message, "prior request")
        self.assertEqual(first.replies, [("AI response", False)])
        self.assertEqual(second.replies, [])
        self.assertEqual(second.channel.history_calls, [])

    async def test_ambient_context_is_loaded_only_after_trigger_and_is_transient(self) -> None:
        ambient_old = FakeMessage("old topic", message_id=1, user_id=200, display_name="Old")
        ambient_new = FakeMessage("new topic", message_id=2, user_id=300, display_name="New")
        channel = FakeChannel(history_messages=[ambient_new, ambient_old])
        message = FakeMessage("AMI question", message_id=3, channel=channel)
        handler = self._handler(ambient_message_count=2)

        await handler.handle_message(message)

        request = self.service.calls[0]
        self.assertEqual([item.message_id for item in request.ambient_messages], [1, 2])
        self.assertEqual(request.ambient_messages[0].author_id, 200)
        self.assertEqual(len(channel.history_calls), 1)

    async def test_ambient_count_zero_never_reads_history(self) -> None:
        channel = FakeChannel()
        message = FakeMessage("AMI question", channel=channel)

        await self.handler.handle_message(message)

        self.assertEqual(channel.history_calls, [])

    async def test_self_and_other_bot_messages_never_trigger(self) -> None:
        for user_id in (999, 888):
            with self.subTest(user_id=user_id):
                message = FakeMessage("AMI hello", user_id=user_id, bot=True)
                await self.handler.handle_message(message)
                self.assertEqual(self.service.calls, [])
                self.assertEqual(message.replies, [])

    async def test_other_bot_current_message_with_self_mention_still_never_triggers(self) -> None:
        self_bot = SimpleNamespace(id=999, display_name="AMaS", bot=True)
        message = FakeMessage(
            "<@999> hello",
            user_id=888,
            bot=True,
            mentions=(self_bot,),
        )

        await self.handler.handle_message(message)

        self.assertEqual(self.service.calls, [])
        self.assertEqual(message.replies, [])

    async def test_webhook_message_never_triggers(self) -> None:
        message = FakeMessage("AMI hello", webhook_id=1)

        await self.handler.handle_message(message)

        self.assertEqual(self.service.calls, [])

    async def test_trigger_only_message_prompts_without_typing_or_provider(self) -> None:
        message = FakeMessage("阿米：")

        await self.handler.handle_message(message)

        self.assertEqual(self.service.calls, [])
        self.assertEqual(message.replies, [(EMPTY_TRIGGER_MESSAGE, False)])
        self.assertFalse(message.channel.typing_context.entered)

    async def test_typing_exits_after_provider_timeout_without_placeholder_message(self) -> None:
        self.service.error = ChatTimeoutError("timeout")
        message = FakeMessage("AMI help")

        await self.handler.handle_message(message)

        self.assertTrue(message.channel.typing_context.entered)
        self.assertTrue(message.channel.typing_context.exited)
        self.assertEqual(message.replies, [("回覆逾時，請稍後再試。", False)])
        self.assertNotIn("思考中", "\n".join(item[0] for item in message.replies))

    async def test_delivery_failure_does_not_repeat_chat_and_typing_has_ended(self) -> None:
        message = FakeMessage(
            "AMI help",
            reply_outcomes=[discord_error(discord.HTTPException, 400), None],
        )

        await self.handler.handle_message(message)

        self.assertEqual(len(self.service.calls), 1)
        self.assertTrue(message.channel.typing_context.exited)
        self.assertEqual(
            message.replies,
            [("AI response", False), (DISCORD_SEND_FAILURE_MESSAGE, False)],
        )

    async def test_long_reply_uses_reply_first_then_channel_messages_without_mention(self) -> None:
        self.service.response = "x" * 5000
        message = FakeMessage("AMI long reply")

        await self.handler.handle_message(message)

        self.assertEqual(len(message.replies), 1)
        self.assertFalse(message.replies[0][1])
        self.assertGreater(len(message.channel.sent_messages), 0)
        self.assertTrue(
            all(
                len(chunk) <= 2000
                for chunk in [message.replies[0][0], *message.channel.sent_messages]
            )
        )

    async def test_channel_scope_still_shares_key_between_users_and_isolates_channels(self) -> None:
        first = FakeMessage("AMI first", user_id=100, channel_id=10)
        second = FakeMessage("AMI second", user_id=200, channel_id=10)
        third = FakeMessage("AMI third", user_id=200, channel_id=20)

        await self.handler.handle_message(first)
        await self.handler.handle_message(second)
        await self.handler.handle_message(third)

        first_request, second_request, third_request = self.service.calls
        self.assertEqual(first_request.conversation_key, second_request.conversation_key)
        self.assertNotEqual(first_request.conversation_key, third_request.conversation_key)


for _post_only_test in (
    "test_discord_self_mention_wakes_with_trusted_self_metadata",
    "test_raw_textual_self_mention_without_metadata_does_not_trigger",
    "test_self_mention_and_alias_preserve_both_sources_without_duplicate_self",
    "test_incidental_contains_alias_wakes_without_direct_self_address",
    "test_direct_cleanup_retains_later_semantic_alias",
    "test_direct_cleanup_retains_later_different_configured_alias",
    "test_legacy_cleanup_retains_multiple_configured_aliases",
    "test_explicit_mentions_are_partitioned_without_changing_requester",
    "test_mentioning_creator_does_not_change_ordinary_human_requester",
    "test_plain_bot_like_name_never_changes_requester_or_mentions",
    "test_other_bot_reply_cleans_only_leading_direct_alias",
    "test_other_bot_reply_images_keep_validation_provenance_and_order",
    "test_alias_only_in_ambient_history_does_not_trigger",
    "test_alias_only_in_formal_history_does_not_trigger",
    "test_previous_triggered_message_cannot_wake_next_plain_message",
    "test_other_bot_current_message_with_self_mention_still_never_triggers",
):
    setattr(
        MessageChatHandlerTests,
        _post_only_test,
        unittest.skipUnless(
            SC1_RUNTIME_GENERATION == "POST",
            "SC1-3B POST-runtime assertion",
        )(getattr(MessageChatHandlerTests, _post_only_test)),
    )


if __name__ == "__main__":
    unittest.main()
