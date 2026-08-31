"""Local fake-only composition guards for SC1-7E."""

from __future__ import annotations

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import main
from services.config_loader import load_bot_settings


class ExternalTextResearchRuntimeCompositionTests(unittest.IsolatedAsyncioTestCase):
    def test_disabled_flag_constructs_no_external_research_clients(self) -> None:
        settings = load_bot_settings()
        self.assertFalse(settings.search.external_text_research_enabled)
        with (
            patch.object(main, "DeepSeekSearchDecisionClassifier") as classifier,
            patch.object(main, "GeminiSearchProvider") as gemini,
        ):
            coordinator, resources = main._build_external_text_research_runtime(
                settings,
                {},
            )

        self.assertIsNone(coordinator)
        self.assertEqual(resources, ())
        classifier.assert_not_called()
        gemini.assert_not_called()

    def test_enabled_flag_constructs_exactly_one_classifier_and_research_client(
        self,
    ) -> None:
        settings = load_bot_settings()
        settings = replace(
            settings,
            search=replace(settings.search, external_text_research_enabled=True),
        )
        classifier_instance = SimpleNamespace(last_observation=None)
        gemini_instance = object()
        coordinator_instance = object()
        with (
            patch.object(
                main,
                "DeepSeekSearchDecisionClassifier",
                return_value=classifier_instance,
            ) as classifier,
            patch.object(
                main,
                "GeminiSearchProvider",
                return_value=gemini_instance,
            ) as gemini,
            patch.object(main, "GeminiSearchSettings") as gemini_settings,
            patch.object(main, "SearchDecisionPolicy") as decision_policy,
            patch.object(main, "ResearchService") as research_service,
            patch.object(main, "ExternalResearchEvidenceBudgeter") as budgeter,
            patch.object(
                main,
                "TextResearchCoordinator",
                return_value=coordinator_instance,
            ) as coordinator,
        ):
            result, resources = main._build_external_text_research_runtime(
                settings,
                {"GEMINI_API_KEY": "fake-key"},
            )

        self.assertIs(result, coordinator_instance)
        self.assertEqual(resources, (classifier_instance, gemini_instance))
        classifier.assert_called_once_with(
            model=settings.providers.deepseek.model,
            base_url=settings.providers.deepseek.base_url,
        )
        gemini_settings.assert_called_once_with(api_key="fake-key")
        gemini.assert_called_once()
        decision_policy.assert_called_once_with(classifier_instance)
        research_service.assert_called_once_with(gemini_instance)
        budgeter.assert_called_once_with(
            settings.search.external_research_max_evidence_chars
        )
        coordinator.assert_called_once()

    async def test_shutdown_closes_close_only_resource_once(self) -> None:
        class CloseOnlyResource:
            def __init__(self) -> None:
                self.calls = 0

            async def close(self) -> None:
                self.calls += 1

        bot = main.DiscordBot()
        resource = CloseOnlyResource()
        bot._register_closeable(resource)
        bot._register_closeable(resource)

        await bot.close()
        await bot.close()

        self.assertEqual(resource.calls, 1)


if __name__ == "__main__":
    unittest.main()
