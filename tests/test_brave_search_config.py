"""Offline validation tests for opt-in Brave startup configuration."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from services.config_loader import ConfigValidationError, load_bot_settings
from services.startup.startup_validator import StartupValidationError, StartupValidator
from tests.test_config_loader import valid_config


def _brave_config(*, enabled: bool) -> dict[str, object]:
    config = valid_config()
    search = config["search"]
    assert isinstance(search, dict)
    search.update({
        "provider": {
            "type": "brave", "enabled": enabled,
            "base_url": "https://api.search.brave.com", "timeout_seconds": 15,
            "max_retries": 1, "result_count": 8, "max_total_results": 20,
            "country": "TW", "search_lang": "zh-hant", "ui_lang": "zh-TW",
            "safe_search": "moderate", "extra_snippets": True,
        },
        "execution": {
            "max_concurrent": 2, "queue_timeout_seconds": 10,
            "max_queries_per_request": 4, "require_results_for_required_mode": True,
            "minimum_usable_results": 1, "max_evidence_characters": 12000,
            "max_snippet_characters_per_result": 1200, "max_sources_in_final_answer": 6,
        },
    })
    return config


class BraveSearchConfigTests(unittest.IsolatedAsyncioTestCase):
    async def test_disabled_provider_neither_requires_key_nor_exposes_one(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(_brave_config(enabled=False)), encoding="utf-8")
            settings = load_bot_settings(path)
            self.assertFalse(settings.search.provider.enabled)  # type: ignore[union-attr]

    async def test_enabled_provider_requires_key_at_startup(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config = _brave_config(enabled=True)
            usage = config["usage"]
            assert isinstance(usage, dict)
            usage["database_path"] = str(Path(directory) / "usage.sqlite3")
            path.write_text(json.dumps(config), encoding="utf-8")
            environment = {
                "DISCORD_TOKEN": "discord", "DEEPSEEK_API_KEY": "deepseek",
                "DASHSCOPE_API_KEY": "qwen", "QWEN_BASE_URL": "https://example.com/v1",
            }
            with self.assertRaises(StartupValidationError) as raised:
                await StartupValidator(config_path=path, environment=environment).validate()
            self.assertIn("BRAVE_SEARCH_API_KEY", str(raised.exception))
            self.assertNotIn("deepseek", str(raised.exception))

    async def test_enabled_brave_provider_does_not_require_key_when_search_is_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config = _brave_config(enabled=True)
            search = config["search"]
            assert isinstance(search, dict)
            search["enabled"] = False
            usage = config["usage"]
            assert isinstance(usage, dict)
            usage["database_path"] = str(Path(directory) / "usage.sqlite3")
            path.write_text(json.dumps(config), encoding="utf-8")
            environment = {
                "DISCORD_TOKEN": "discord", "DEEPSEEK_API_KEY": "deepseek",
                "DASHSCOPE_API_KEY": "qwen", "QWEN_BASE_URL": "https://example.com/v1",
            }

            settings = await StartupValidator(config_path=path, environment=environment).validate()

            self.assertFalse(settings.search.enabled)

    async def test_invalid_production_host_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config = _brave_config(enabled=False)
            search = config["search"]
            assert isinstance(search, dict)
            provider = search["provider"]
            assert isinstance(provider, dict)
            provider["base_url"] = "https://not-brave.example"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaises(ConfigValidationError):
                load_bot_settings(path)
