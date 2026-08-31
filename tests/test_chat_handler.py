"""Tests for Discord-to-LLM handling with prompt-budget controls."""

import asyncio
import unittest
from types import SimpleNamespace

from handlers.chat import ChatHandler, split_discord_message
from services.config_loader import ContextSettings
from services.context_manager import ContextManager, ConversationKey
from services.context_key_factory import ContextKeyFactory
from services.context_scope import ContextScope
from services.conversation_formatter import ConversationFormatter
from services.conversation_summary import ConversationSummary
from services.discord_identity import DiscordUserIdentity
from services.llm.base import ConversationMessage
from services.llm.deepseek import DeepSeekAPIError
from services.prompt_budget import (
    PromptBudgetManager,
    PromptBudgetResult,
    PromptTooLargeError,
    UserInputTooLargeError,
)
from services.token_estimator import ConservativeTokenEstimator


class FakeInteractionResponse:
    def __init__(self) -> None:
        self.deferred = False
        self.thinking = False
        self.messages: list[tuple[str, bool]] = []

    async def defer(self, *, thinking: bool = False) -> None:
        self.deferred = True
        self.thinking = thinking

    async def send_message(self, content: str, *, ephemeral: bool = False) -> None:
        self.messages.append((content, ephemeral))


class FakeFollowup:
    def __init__(self) -> None:
        self.messages: list[str] = []

    async def send(self, content: str) -> None:
        self.messages.append(content)


class FakeInteraction:
    def __init__(
        self,
        *,
        guild_id: int | None = 1,
        channel_id: int = 10,
        user_id: int = 100,
        display_name: str | None = None,
    ) -> None:
        self.guild_id = guild_id
        self.channel_id = channel_id
        self.user = SimpleNamespace(id=user_id, display_name=display_name)
        self.response = FakeInteractionResponse()
        self.followup = FakeFollowup()


class FakePromptBuilder:
    def __init__(self, system_prompt: str = "Test system prompt") -> None:
        self.system_prompt = system_prompt
        self.calls = 0

    def build_system_prompt(
        self,
        summary: ConversationSummary | None = None,
        *,
        includes_images: bool = False,
    ) -> str:
        self.calls += 1
        if summary is None:
            return self.system_prompt
        return f"{self.system_prompt}\n<summary>{summary.text}</summary>"


class RecordingProvider:
    def __init__(self, response: str = "DeepSeek answer") -> None:
        self.response = response
        self.calls: list[dict[str, object]] = []

    async def generate(self, **kwargs: object) -> str:
        self.calls.append(kwargs)
        return self.response


class ErrorProvider:
    async def generate(self, **kwargs: object) -> str:
        raise DeepSeekAPIError("The API request failed.")


class SlowProvider:
    async def generate(self, **kwargs: object) -> str:
        await asyncio.sleep(1)
        return "Too late"


class SerialProvider:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.first_started = asyncio.Event()
        self.release_first = asyncio.Event()

    async def generate(self, **kwargs: object) -> str:
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            self.first_started.set()
            await self.release_first.wait()
            return "First answer"
        return "Second answer"


class ParallelProvider:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.both_started = asyncio.Event()
        self.release = asyncio.Event()

    async def generate(self, **kwargs: object) -> str:
        self.calls.append(kwargs)
        if len(self.calls) == 2:
            self.both_started.set()
        await self.release.wait()
        return "Parallel answer"


class FixedBudgetManager:
    def __init__(self, conversation_messages: tuple[ConversationMessage, ...]) -> None:
        self._conversation_messages = conversation_messages
        self.calls: list[dict[str, object]] = []

    def fit(self, **kwargs: object) -> PromptBudgetResult:
        self.calls.append(kwargs)
        return PromptBudgetResult(
            conversation_messages=self._conversation_messages,
            estimated_system_tokens=10,
            estimated_history_tokens=20,
            estimated_user_tokens=30,
            estimated_total_input_tokens=60,
            available_input_tokens=100,
            removed_message_count=2,
        )


class RejectingBudgetManager:
    def __init__(self, error: Exception) -> None:
        self._error = error

    def fit(self, **kwargs: object) -> PromptBudgetResult:
        raise self._error


class RaisingSummaryCoordinator:
    async def maybe_summarize(self, key: ConversationKey) -> None:
        raise RuntimeError("summary coordinator failed")


def default_budget_manager() -> PromptBudgetManager:
    settings = ContextSettings(
        max_messages=20,
        max_prompt_tokens=1000,
        reserved_output_tokens=100,
        max_user_input_tokens=500,
        summary_trigger_tokens=500,
        summary_target_tokens=100,
        summary_min_messages=6,
    )
    return PromptBudgetManager(settings, ConservativeTokenEstimator())


def scoped_handler(
    provider: RecordingProvider,
    context_manager: ContextManager,
    scope: ContextScope,
) -> ChatHandler:
    return ChatHandler(
        provider,
        FakePromptBuilder(),
        context_manager,
        default_budget_manager(),
        context_key_factory=ContextKeyFactory(scope),
        conversation_formatter=ConversationFormatter(),
    )


class ChatHandlerTests(unittest.IsolatedAsyncioTestCase):
    async def test_first_ask_uses_empty_history_and_saves_full_exchange(self) -> None:
        context_manager = ContextManager()
        provider = RecordingProvider()
        prompt_builder = FakePromptBuilder("Sensitive system prompt")
        handler = ChatHandler(
            provider, prompt_builder, context_manager, default_budget_manager()
        )
        interaction = FakeInteraction()

        with self.assertLogs("services.chat_service", level="INFO") as logs:
            await handler.handle_ask(interaction, "  Sensitive user content  ")

        self.assertTrue(interaction.response.deferred)
        self.assertTrue(interaction.response.thinking)
        self.assertEqual(prompt_builder.calls, 1)
        self.assertEqual(provider.calls[0]["system_prompt"], "Sensitive system prompt")
        self.assertEqual(provider.calls[0]["conversation_messages"], ())
        self.assertEqual(
            provider.calls[0]["user_message"],
            "[Discord User]\nID: 100\nDisplay Name: User 100\nMessage:\n"
            "  Sensitive user content  ",
        )
        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        self.assertEqual(
            await context_manager.get_messages(key),
            (
                ConversationMessage(
                    role="user",
                    content="  Sensitive user content  ",
                    author_id=100,
                    author_display_name="User 100",
                ),
                ConversationMessage(role="assistant", content="DeepSeek answer"),
            ),
        )
        log_output = "\n".join(logs.output)
        self.assertIn("system_tokens=", log_output)
        self.assertIn("removed_message_count=", log_output)
        self.assertNotIn("Sensitive system prompt", log_output)
        self.assertNotIn("Sensitive user content", log_output)

    async def test_second_dependent_ask_receives_selected_exchange_once(self) -> None:
        context_manager = ContextManager()
        provider = RecordingProvider()
        handler = ChatHandler(
            provider, FakePromptBuilder(), context_manager, default_budget_manager()
        )
        first_interaction = FakeInteraction()
        first_interaction.id = 1001
        second_interaction = FakeInteraction()
        second_interaction.id = 1002

        await handler.handle_ask(
            first_interaction, "deployment_id-732 is pending approval."
        )
        await handler.handle_ask(
            second_interaction, "What is deployment_id-732?"
        )

        history = provider.calls[1]["conversation_messages"]
        assert isinstance(history, tuple)
        self.assertEqual(len(history), 2)
        rendered_history = "\n".join(message.content for message in history)
        current_user_message = provider.calls[1]["user_message"]
        assert isinstance(current_user_message, str)
        self.assertEqual(
            rendered_history.count("deployment_id-732 is pending approval."), 1
        )
        self.assertEqual(current_user_message.count("What is deployment_id-732?"), 1)
        self.assertNotIn("What is deployment_id-732?", rendered_history)
        stored = await context_manager.get_messages(
            ConversationKey(guild_id=1, channel_id=10, user_id=100)
        )
        self.assertEqual(stored[0].source_message_id, 1001)
        self.assertEqual(stored[2].source_message_id, 1002)

    async def test_provider_receives_budget_trimmed_history(self) -> None:
        context_manager = ContextManager()
        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        historical_text = "budget_anchor-914 retained evidence " * 160
        await context_manager.append_exchange(
            key,
            ConversationMessage(
                role="user",
                content=historical_text,
                author_id=100,
                author_display_name="User 100",
                source_message_id=2001,
            ),
            ConversationMessage(role="assistant", content=historical_text),
        )
        provider = RecordingProvider("full response")
        handler = ChatHandler(
            provider, FakePromptBuilder(), context_manager, default_budget_manager()
        )
        interaction = FakeInteraction()
        interaction.id = 2002

        with self.assertLogs("services.chat_service", level="INFO") as logs:
            await handler.handle_ask(interaction, "What is budget_anchor-914?")

        provider_history = provider.calls[0]["conversation_messages"]
        provider_user_message = provider.calls[0]["user_message"]
        assert isinstance(provider_history, tuple)
        assert isinstance(provider_user_message, str)
        self.assertEqual(provider_history, ())
        self.assertNotIn(historical_text, provider_user_message)
        self.assertIn("budget_anchor-914", provider_user_message)
        self.assertIn("removed_message_count=2", "\n".join(logs.output))
        stored_messages = await context_manager.get_messages(key)
        self.assertEqual(stored_messages[0].source_message_id, 2001)
        self.assertEqual(stored_messages[-2].source_message_id, 2002)
        self.assertEqual(stored_messages[-1], ConversationMessage(role="assistant", content="full response"))

    async def test_channel_scope_shares_context_and_identifies_each_user(self) -> None:
        context_manager = ContextManager()
        provider = RecordingProvider()
        handler = scoped_handler(provider, context_manager, ContextScope.CHANNEL)
        example_user = FakeInteraction(user_id=100, display_name="ExampleUser")
        example_user.id = 3001
        alice = FakeInteraction(user_id=200, display_name="Alice")
        alice.id = 3002

        await handler.handle_ask(
            example_user, "project_id-73 is Blue Penguin."
        )
        await handler.handle_ask(
            alice, "What is project_id-73?"
        )

        history = provider.calls[1]["conversation_messages"]
        assert isinstance(history, tuple)
        self.assertEqual(len(history), 2)
        self.assertIn("role=user relation=OTHER type=HUMAN", history[0].content)
        self.assertIn("[Participant: ExampleUser]", history[0].content)
        self.assertNotIn("ID: 100", history[0].content)
        self.assertIn("project_id-73", history[0].content)
        self.assertIn("ID: 200", provider.calls[1]["user_message"])
        key = ContextKeyFactory(ContextScope.CHANNEL).create(
            guild_id=1,
            channel_id=10,
            identity=DiscordUserIdentity(100, "ExampleUser", "<@100>"),
        )
        stored = await context_manager.get_messages(key)
        self.assertEqual(stored[0].content, "project_id-73 is Blue Penguin.")
        self.assertEqual(stored[0].author_id, 100)
        self.assertEqual(stored[0].source_message_id, 3001)
        self.assertEqual(stored[2].author_id, 200)
        self.assertEqual(stored[2].source_message_id, 3002)

    async def test_scope_isolation_and_guild_sharing(self) -> None:
        channel_context = ContextManager()
        channel_provider = RecordingProvider()
        channel_handler = scoped_handler(
            channel_provider, channel_context, ContextScope.CHANNEL
        )
        channel_first = FakeInteraction(channel_id=10)
        channel_first.id = 4001
        channel_second = FakeInteraction(channel_id=20)
        channel_second.id = 4002
        await channel_handler.handle_ask(channel_first, "scope_anchor-10 begins here.")
        await channel_handler.handle_ask(channel_second, "What is scope_anchor-10?")
        self.assertEqual(channel_provider.calls[1]["conversation_messages"], ())
        channel_factory = ContextKeyFactory(ContextScope.CHANNEL)
        self.assertEqual(
            len(
                await channel_context.get_messages(
                    channel_factory.create(
                        guild_id=1,
                        channel_id=10,
                        identity=DiscordUserIdentity(100, "User 100", "<@100>"),
                    )
                )
            ),
            2,
        )
        self.assertEqual(
            len(
                await channel_context.get_messages(
                    channel_factory.create(
                        guild_id=1,
                        channel_id=20,
                        identity=DiscordUserIdentity(100, "User 100", "<@100>"),
                    )
                )
            ),
            2,
        )

        guild_context = ContextManager()
        guild_provider = RecordingProvider()
        guild_handler = scoped_handler(guild_provider, guild_context, ContextScope.GUILD)
        guild_first = FakeInteraction(channel_id=10)
        guild_first.id = 5001
        guild_second = FakeInteraction(channel_id=20, user_id=200)
        guild_second.id = 5002
        await guild_handler.handle_ask(
            guild_first, "guild_anchor-44 is shared across this guild."
        )
        await guild_handler.handle_ask(
            guild_second, "What is guild_anchor-44?"
        )
        guild_history = guild_provider.calls[1]["conversation_messages"]
        assert isinstance(guild_history, tuple)
        self.assertEqual(len(guild_history), 2)
        self.assertIn("guild_anchor-44", guild_history[0].content)
        self.assertIn("role=user relation=OTHER type=HUMAN", guild_history[0].content)
        guild_key = ContextKeyFactory(ContextScope.GUILD).create(
            guild_id=1,
            channel_id=10,
            identity=DiscordUserIdentity(100, "User 100", "<@100>"),
        )
        stored = await guild_context.get_messages(guild_key)
        self.assertEqual([message.author_id for message in stored[::2]], [100, 200])
        self.assertEqual([message.source_message_id for message in stored[::2]], [5001, 5002])

    async def test_user_channel_scope_does_not_share_between_users(self) -> None:
        context_manager = ContextManager()
        provider = RecordingProvider()
        handler = scoped_handler(provider, context_manager, ContextScope.USER_CHANNEL)

        await handler.handle_ask(FakeInteraction(user_id=100), "first")
        await handler.handle_ask(FakeInteraction(user_id=200), "second")

        self.assertEqual(provider.calls[1]["conversation_messages"], ())

    async def test_clear_uses_channel_scope_key_and_does_not_call_provider(self) -> None:
        context_manager = ContextManager()
        provider = RecordingProvider()
        handler = scoped_handler(provider, context_manager, ContextScope.CHANNEL)
        first_user = FakeInteraction(user_id=100)
        second_user = FakeInteraction(user_id=200)

        await handler.handle_ask(first_user, "shared history")
        await handler.handle_clear(second_user)

        key = ContextKeyFactory(ContextScope.CHANNEL).create(
            guild_id=1,
            channel_id=10,
            identity=DiscordUserIdentity(100, "User 100", "<@100>"),
        )
        self.assertEqual(await context_manager.get_messages(key), ())
        self.assertIsNone(await context_manager.get_summary(key))
        self.assertEqual(len(provider.calls), 1)

    async def test_existing_summary_is_included_in_the_provider_system_prompt(self) -> None:
        context_manager = ContextManager()
        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        expected = (ConversationMessage(role="user", content="old message"),)
        await context_manager.append_message(key, expected[0])
        await context_manager.commit_summary(
            key,
            expected_messages=expected,
            summary=ConversationSummary("已知偏好：繁體中文", 1, 1),
            remove_message_count=1,
        )
        provider = RecordingProvider()
        handler = ChatHandler(
            provider,
            FakePromptBuilder(),
            context_manager,
            default_budget_manager(),
        )

        await handler.handle_ask(FakeInteraction(), "What did we discuss earlier?")

        system_prompt = provider.calls[0]["system_prompt"]
        assert isinstance(system_prompt, str)
        self.assertIn("<summary>已知偏好：繁體中文</summary>", system_prompt)

    async def test_summary_failure_keeps_the_normal_request_path_available(self) -> None:
        context_manager = ContextManager()
        provider = RecordingProvider()
        handler = ChatHandler(
            provider,
            FakePromptBuilder(),
            context_manager,
            default_budget_manager(),
            RaisingSummaryCoordinator(),
        )

        with self.assertLogs("services.chat_service", level="ERROR"):
            await handler.handle_ask(FakeInteraction(), "normal question")

        self.assertEqual(len(provider.calls), 1)
        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        self.assertEqual(len(await context_manager.get_messages(key)), 2)

    async def test_user_input_too_large_does_not_call_provider_or_write_context(self) -> None:
        context_manager = ContextManager()
        provider = RecordingProvider()
        handler = ChatHandler(
            provider,
            FakePromptBuilder(),
            context_manager,
            RejectingBudgetManager(UserInputTooLargeError("too large")),
        )
        interaction = FakeInteraction()

        with self.assertLogs("handlers.chat", level="WARNING"):
            await handler.handle_ask(interaction, "Very long input")

        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        self.assertEqual(provider.calls, [])
        self.assertEqual(await context_manager.get_messages(key), ())
        self.assertEqual(interaction.followup.messages, ["你的訊息太長，請縮短後再試。"])

    async def test_prompt_too_large_does_not_call_provider_or_write_context(self) -> None:
        context_manager = ContextManager()
        provider = RecordingProvider()
        handler = ChatHandler(
            provider,
            FakePromptBuilder(),
            context_manager,
            RejectingBudgetManager(PromptTooLargeError("prompt too large")),
        )
        interaction = FakeInteraction()

        with self.assertLogs("handlers.chat", level="ERROR"):
            await handler.handle_ask(interaction, "Hello")

        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        self.assertEqual(provider.calls, [])
        self.assertEqual(await context_manager.get_messages(key), ())
        self.assertEqual(
            interaction.followup.messages,
            ["目前提示詞長度超出可用範圍，請聯絡 Bot 管理者調整設定。"],
        )

    async def test_provider_error_does_not_save_new_messages(self) -> None:
        context_manager = ContextManager()
        handler = ChatHandler(
            ErrorProvider(), FakePromptBuilder(), context_manager, default_budget_manager()
        )
        interaction = FakeInteraction()

        with self.assertLogs("handlers.chat", level="ERROR"):
            await handler.handle_ask(interaction, "Hello")

        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        self.assertEqual(await context_manager.get_messages(key), ())
        self.assertEqual(
            interaction.followup.messages,
            ["抱歉，目前無法取得 AI 回覆，請稍後再試。"],
        )

    async def test_timeout_does_not_save_new_messages(self) -> None:
        context_manager = ContextManager()
        handler = ChatHandler(
            SlowProvider(),
            FakePromptBuilder(),
            context_manager,
            default_budget_manager(),
            request_timeout_seconds=0.01,
        )
        interaction = FakeInteraction()

        with self.assertLogs("handlers.chat", level="ERROR"):
            await handler.handle_ask(interaction, "Hello")

        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        self.assertEqual(await context_manager.get_messages(key), ())
        self.assertEqual(interaction.followup.messages, ["抱歉，回覆逾時，請稍後再試。"])

    async def test_different_users_do_not_receive_each_others_history(self) -> None:
        context_manager = ContextManager()
        provider = RecordingProvider()
        handler = ChatHandler(
            provider, FakePromptBuilder(), context_manager, default_budget_manager()
        )

        await handler.handle_ask(FakeInteraction(user_id=100), "First user's question")
        await handler.handle_ask(FakeInteraction(user_id=200), "Second user's question")

        self.assertEqual(provider.calls[1]["conversation_messages"], ())

    async def test_same_key_requests_are_serialized_until_exchange_is_saved(self) -> None:
        context_manager = ContextManager()
        provider = SerialProvider()
        handler = ChatHandler(
            provider, FakePromptBuilder(), context_manager, default_budget_manager()
        )
        first_interaction = FakeInteraction()
        first_interaction.id = 6001
        second_interaction = FakeInteraction()
        second_interaction.id = 6002

        first_task = asyncio.create_task(
            handler.handle_ask(first_interaction, "First question")
        )
        await provider.first_started.wait()
        second_task = asyncio.create_task(
            handler.handle_ask(second_interaction, "Second question")
        )
        await asyncio.sleep(0)
        self.assertEqual(len(provider.calls), 1)

        provider.release_first.set()
        await asyncio.gather(first_task, second_task)

        self.assertEqual(len(provider.calls), 2)
        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        stored = await context_manager.get_messages(key)
        self.assertEqual(
            [message.content for message in stored],
            ["First question", "First answer", "Second question", "Second answer"],
        )
        self.assertEqual([message.source_message_id for message in stored[::2]], [6001, 6002])

    async def test_different_keys_can_call_provider_in_parallel(self) -> None:
        context_manager = ContextManager()
        provider = ParallelProvider()
        handler = ChatHandler(
            provider, FakePromptBuilder(), context_manager, default_budget_manager()
        )
        first_task = asyncio.create_task(
            handler.handle_ask(FakeInteraction(user_id=100), "First question")
        )
        second_task = asyncio.create_task(
            handler.handle_ask(FakeInteraction(user_id=200), "Second question")
        )

        try:
            await asyncio.wait_for(provider.both_started.wait(), timeout=0.1)
        finally:
            provider.release.set()
            await asyncio.gather(first_task, second_task)

        self.assertEqual(len(provider.calls), 2)

    async def test_clear_only_removes_current_context_without_calling_provider(self) -> None:
        context_manager = ContextManager()
        provider = RecordingProvider()
        handler = ChatHandler(
            provider, FakePromptBuilder(), context_manager, default_budget_manager()
        )
        current_key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        other_key = ConversationKey(guild_id=1, channel_id=20, user_id=100)
        await context_manager.append_message(
            current_key, ConversationMessage(role="user", content="current")
        )
        await context_manager.append_message(
            other_key, ConversationMessage(role="user", content="other")
        )
        interaction = FakeInteraction()

        await handler.handle_clear(interaction)

        self.assertEqual(provider.calls, [])
        self.assertEqual(await context_manager.get_messages(current_key), ())
        self.assertEqual(
            await context_manager.get_messages(other_key),
            (ConversationMessage(role="user", content="other"),),
        )
        self.assertTrue(interaction.response.deferred)
        self.assertEqual(interaction.followup.messages, ["已清除目前對話的短期上下文。"])

    async def test_blank_input_does_not_call_provider_or_write_context(self) -> None:
        context_manager = ContextManager()
        provider = RecordingProvider()
        handler = ChatHandler(
            provider, FakePromptBuilder(), context_manager, default_budget_manager()
        )
        interaction = FakeInteraction()

        await handler.handle_ask(interaction, "   ")

        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        self.assertEqual(provider.calls, [])
        self.assertFalse(interaction.response.deferred)
        self.assertEqual(await context_manager.get_messages(key), ())
        self.assertEqual(interaction.response.messages, [("請輸入要詢問的內容。", True)])

    async def test_long_response_is_split_into_discord_safe_messages(self) -> None:
        response = "x" * 5000
        handler = ChatHandler(
            RecordingProvider(response),
            FakePromptBuilder(),
            ContextManager(),
            default_budget_manager(),
        )
        interaction = FakeInteraction()

        await handler.handle_ask(interaction, "Hello")

        self.assertGreater(len(interaction.followup.messages), 1)
        self.assertTrue(all(len(chunk) <= 2000 for chunk in interaction.followup.messages))
        self.assertEqual("".join(interaction.followup.messages), response)

    def test_code_fences_remain_balanced_when_splitting(self) -> None:
        content = f"```python\n{'x' * 5000}\n```"

        chunks = split_discord_message(content)

        self.assertTrue(all(len(chunk) <= 2000 for chunk in chunks))
        self.assertTrue(all(chunk.count("```") % 2 == 0 for chunk in chunks))

    def test_ping_command_is_still_registered(self) -> None:
        import main

        command_names = {command.name for command in main.bot.tree.get_commands()}
        self.assertIn("ping", command_names)
        self.assertIn("admin_clear", command_names)
        self.assertIn("context_status", command_names)
        self.assertIn("ami-debug", command_names)


if __name__ == "__main__":
    unittest.main()
