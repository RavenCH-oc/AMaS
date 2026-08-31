"""Slash search adapter tests without a Discord connection or search provider."""

import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from handlers.search import (
    SEARCH_FAILED_MESSAGE,
    SEARCH_UNAVAILABLE_MESSAGE,
    SearchHandler,
)
from services.chat_service import (
    ChatRequest,
    ChatResult,
    ChatService,
    SearchExecutionChatError,
)
from services.config_loader import SearchPolicySettings, SearchSettings
from services.context_key_factory import ContextKeyFactory
from services.context_scope import ContextScope
from services.maintenance.file_repository import FileMaintenanceStateRepository
from services.maintenance.guard import MaintenanceRequestGuard
from services.maintenance.service import MaintenanceModeService
from services.search.models import SearchOverride
from services.search.search_orchestrator import SearchOrchestrator
from services.search.search_plan_builder import SearchPlanBuilder
from services.search.search_policy_engine import SearchPolicyEngine


def policy() -> SearchPolicySettings:
    return SearchPolicySettings(
        automatic_detection_enabled=True,
        explicit_command_enabled=True,
        image_clue_extraction_enabled=True,
        force_search_on_correction_request=True,
        force_search_on_verification_request=True,
        force_search_on_recent_time_terms=True,
        force_search_on_price_terms=True,
        force_search_on_version_terms=True,
        force_search_on_law_policy_terms=True,
        force_search_on_news_terms=True,
        auto_search_on_unknown_entity=True,
        max_query_count=4,
        max_query_characters=240,
        max_clue_characters=2000,
    )


class _User:
    id = 10
    display_name = "Tester"
    mention = "<@10>"


class _Response:
    def __init__(self) -> None:
        self.deferred = False
        self.messages: list[tuple[str, bool]] = []

    async def defer(self, *, thinking: bool) -> None:
        self.deferred = thinking

    async def send_message(self, content: str, *, ephemeral: bool = False) -> None:
        self.messages.append((content, ephemeral))


class _Followup:
    def __init__(self) -> None:
        self.messages: list[tuple[str, bool]] = []

    async def send(self, content: str, *, ephemeral: bool = False) -> None:
        self.messages.append((content, ephemeral))


class _Interaction:
    def __init__(self) -> None:
        self.id = 100
        self.user = _User()
        self.guild_id = 1
        self.channel_id = 2
        self.response = _Response()
        self.followup = _Followup()


class _FakeChatService(ChatService):
    def __init__(self, *, fail: bool = False) -> None:
        self._factory = ContextKeyFactory(ContextScope.CHANNEL)
        self.fail = fail
        self.preflight_requests: list[ChatRequest] = []
        self.chat_requests: list[ChatRequest] = []

    @property
    def context_key_factory(self) -> ContextKeyFactory:
        return self._factory

    async def preflight(self, request: ChatRequest) -> ChatRequest:
        self.preflight_requests.append(request)
        return request

    async def chat(self, request: ChatRequest) -> ChatResult:
        self.chat_requests.append(request)
        if self.fail:
            raise SearchExecutionChatError("fixture")
        return ChatResult("verified answer")


class SearchHandlerTests(unittest.IsolatedAsyncioTestCase):
    async def test_text_slash_search_converges_on_chat_force_search_path(self) -> None:
        service = _FakeChatService()
        handler = SearchHandler(service)
        interaction = _Interaction()

        await handler.handle_search(interaction, "verify current fixture")

        self.assertTrue(interaction.response.deferred)
        self.assertEqual(len(service.preflight_requests), 1)
        self.assertEqual(len(service.chat_requests), 1)
        self.assertIs(
            service.chat_requests[0].search_override,
            SearchOverride.FORCE_SEARCH,
        )
        self.assertEqual(interaction.followup.messages, [("verified answer", False)])

    async def test_text_slash_required_failure_uses_safe_existing_message(self) -> None:
        service = _FakeChatService(fail=True)
        handler = SearchHandler(service)
        interaction = _Interaction()

        await handler.handle_search(interaction, "verify current fixture")

        self.assertEqual(len(service.chat_requests), 1)
        self.assertEqual(interaction.followup.messages, [(SEARCH_FAILED_MESSAGE, False)])

    async def test_public_slash_search_safely_reports_missing_production_provider(self) -> None:
        config = SearchSettings(True, policy(), False)
        handler = SearchHandler(
            SearchOrchestrator(config, SearchPolicyEngine(config.policy), SearchPlanBuilder(config.policy))
        )
        interaction = _Interaction()

        await handler.handle_search(interaction, "ExamplePhone X2 release date")

        self.assertTrue(interaction.response.deferred)
        self.assertEqual(interaction.followup.messages, [(SEARCH_UNAVAILABLE_MESSAGE, True)])

    async def test_blank_query_stops_before_defer_or_provider_work(self) -> None:
        config = SearchSettings(True, policy(), False)
        handler = SearchHandler(
            SearchOrchestrator(config, SearchPolicyEngine(config.policy), SearchPlanBuilder(config.policy))
        )
        interaction = _Interaction()

        await handler.handle_search(interaction, "   ")

        self.assertFalse(interaction.response.deferred)
        self.assertEqual(len(interaction.response.messages), 1)
        self.assertEqual(interaction.followup.messages, [])

    async def test_active_maintenance_blocks_real_search_handler_before_defer(self) -> None:
        config = SearchSettings(True, policy(), False)
        with tempfile.TemporaryDirectory() as directory:
            maintenance = MaintenanceModeService(
                FileMaintenanceStateRepository(Path(directory) / "state.json")
            )
            maintenance.enable(
                actor_user_id="999",
                changed_at_utc=datetime(2026, 8, 6, tzinfo=UTC),
            )
            handler = SearchHandler(
                SearchOrchestrator(
                    config, SearchPolicyEngine(config.policy), SearchPlanBuilder(config.policy)
                ),
                maintenance_guard=MaintenanceRequestGuard(
                    maintenance, "AMaS 正在進行系統維護，暫時無法回應。"
                ),
            )
            interaction = _Interaction()

            await handler.handle_search(interaction, "ExamplePhone X2 release date")

        self.assertFalse(interaction.response.deferred)
        self.assertEqual(
            interaction.response.messages,
            [("AMaS 正在進行系統維護，暫時無法回應。", True)],
        )
        self.assertEqual(interaction.followup.messages, [])


if __name__ == "__main__":
    unittest.main()
