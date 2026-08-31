"""Content-free `/search_status` projection tests."""

import unittest

from handlers.admin_search import AdminSearchHandler
from services.application.lifecycle import ApplicationLifecycle
from services.config_loader import SearchPolicySettings, SearchSettings
from services.observability.health_registry import HealthRegistry


def configuration() -> SearchSettings:
    return SearchSettings(
        True,
        SearchPolicySettings(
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
        ),
        False,
    )


class AdminSearchHandlerTests(unittest.IsolatedAsyncioTestCase):
    async def test_status_contains_configuration_only_not_query_or_result_data(self) -> None:
        lifecycle = ApplicationLifecycle()
        registry = HealthRegistry(
            lifecycle, recent_error_capacity=10, rate_limits_enabled=True,
            search_enabled=True, search_explicit_command_enabled=True,
            search_image_clue_extraction_enabled=True,
        )
        await registry.mark_search_initialized(
            provider_configured=False, fake_provider_active=False
        )
        status = AdminSearchHandler(configuration()).status(
            (await registry.snapshot()).search_status
        )
        self.assertTrue(status.policy_initialized)
        self.assertFalse(status.provider_configured)
        self.assertFalse(hasattr(status, "query"))
        self.assertFalse(hasattr(status, "url"))


if __name__ == "__main__":
    unittest.main()
