"""Tests for bot configuration loading and validation."""

import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from services.config_loader import (
    AdminSettings,
    BotSettings,
    ConfigFileNotFoundError,
    ConfigJSONError,
    ConfigValidationError,
    ContextSettings,
    DeepSeekSettings,
    ImageSettings,
    ProviderSettings,
    QwenCharacterSettings,
    QwenTextSettings,
    QwenVisionSettings,
    OpenAIGPTSettings,
    PersonaSettings,
    ResonancePersistenceSettings,
    ResonanceInterpersonalMutationSettings,
    ResonanceInterpersonalShadowSettings,
    ResonancePolicySettings,
    ResonanceRelationshipEvaluationSettings,
    ResonanceSignalDetectionSettings,
    ResonanceWarningStateSettings,
    RelationshipBehaviorV2Settings,
    RoutingSettings,
    RuntimeSettings,
    SafetyClassifierSettings,
    TriggerSettings,
    load_bot_settings,
    load_context_settings,
)
from services.context_scope import ContextScope
from services.context_manager import ConversationKey
from services.message_trigger import ContextTriggerMode
from services.persona.runtime_context import (
    IdentityType,
    PreferredAddress,
    ResonanceTier,
    TrustedRuntimeContextResolver,
)


def valid_config() -> dict[str, object]:
    return {
        "config_schema_version": 1,
        "context": {
            "max_messages": 20,
            "max_prompt_tokens": 12000,
            "reserved_output_tokens": 2000,
            "max_user_input_tokens": 4000,
            "scope": "channel",
            "summary_trigger_tokens": 6000,
            "summary_target_tokens": 1000,
            "summary_min_messages": 6,
        },
        "admin": {
            "owner_user_ids": [123],
            "admin_channel_ids": [456],
        },
        "maintenance": {
            "state_path": "data/maintenance_state.json",
            "public_message": "AMaS 正在進行系統維護，暫時無法回應。",
        },
        "updater": {
            "workspace_path": "data/updater",
            "max_archive_bytes": 26_214_400,
            "max_uncompressed_bytes": 104_857_600,
            "max_file_count": 2000,
            "max_single_file_bytes": 10_485_760,
            "test_timeout_seconds": 600,
        },
        "trigger": {
            "names": ["AMI", "阿米"],
            "mode": "contains",
            "case_sensitive": False,
            "ignore_bots": True,
            "allow_reply_to_bot": True,
            "ambient_message_count": 5,
            "allow_slash_ask_in_admin": True,
        },
        "images": {
            "enabled": True,
            "max_images_per_message": 4,
            "max_image_bytes": 8_388_608,
            "max_total_image_bytes": 16_777_216,
            "download_timeout_seconds": 15,
            "allowed_media_types": ["image/jpeg", "image/png", "image/webp"],
        },
        "providers": {
            "deepseek": {
                "model": "deepseek-v4-flash",
                "base_url": "https://api.deepseek.com",
                "timeout_seconds": 30,
            },
            "qwen_vision": {
                "model": "qwen3.7-plus",
                "timeout_seconds": 90,
                "max_retries": 0,
                "enable_thinking": False,
                "thinking_budget": 8192,
                "max_output_tokens": 640,
                "max_images_per_request": 4,
                "max_raw_image_bytes": 7_000_000,
                "max_total_raw_image_bytes": 16_000_000,
            },
            "openai_gpt": {
                "enabled": False,
                "model": "gpt-5.5",
                "base_url": "https://api.openai.com/v1",
                "timeout_seconds": 180,
                "max_retries": 0,
                "max_output_tokens": 1200,
                "reasoning_effort": "medium",
                "max_images_per_request": 4,
                "max_raw_image_bytes": 7_000_000,
                "max_total_raw_image_bytes": 16_000_000,
            },
        },
        "gpt_premium": {
            "cooldown_hours": 48,
            "user_requests_per_day": 1,
            "guild_requests_per_day": 10,
            "ambient_message_count": 3,
            "allow_images": True,
        },
        "tools": {
            "enabled": True,
            "max_tool_rounds": 3,
            "max_tool_calls_per_round": 4,
            "max_total_tool_calls": 6,
            "tool_timeout_seconds": 15,
            "max_tool_result_characters": 12000,
            "parallel_read_only_tools": False,
            "allow_tools_in_default_chat": False,
            "allow_tools_in_gpt_mode": True,
        },
        "search": {
            "enabled": True,
            "policy": {
                "automatic_detection_enabled": True,
                "explicit_command_enabled": True,
                "image_clue_extraction_enabled": True,
                "force_search_on_correction_request": True,
                "force_search_on_verification_request": True,
                "force_search_on_recent_time_terms": True,
                "force_search_on_price_terms": True,
                "force_search_on_version_terms": True,
                "force_search_on_law_policy_terms": True,
                "force_search_on_news_terms": True,
                "auto_search_on_unknown_entity": True,
                "max_query_count": 4,
                "max_query_characters": 240,
                "max_clue_characters": 2000,
            },
            "fake_provider": {"enabled_in_production": False},
        },
        "routing": {
            "text_provider": "deepseek",
            "image_provider": "qwen_vision",
        },
        "usage": {
            "database_path": "data/usage.sqlite3",
            "timezone": "Asia/Taipei",
            "retention_days": 180,
            "rate_limits": {
                "enabled": True,
                "user_requests_per_minute": 8,
                "user_images_per_minute": 3,
                "user_images_per_day": 30,
                "guild_images_per_day": 150,
                "deepseek_max_concurrent": 4,
                "qwen_max_concurrent": 2,
                "gpt_max_concurrent": 1,
                "user_gpt_requests_per_minute": 1,
            },
            "pricing": {
                "currency": "USD",
                "deepseek": {
                    "input_per_million_tokens": "0",
                    "output_per_million_tokens": "0",
                    "cached_input_per_million_tokens": None,
                },
                "qwen_vision": {
                    "input_per_million_tokens": "0",
                    "output_per_million_tokens": "0",
                    "cached_input_per_million_tokens": None,
                },
                "openai_gpt": {
                    "input_per_million_tokens": "5",
                    "output_per_million_tokens": "30",
                    "cached_input_per_million_tokens": "0.5",
                },
            },
            "cost_limits": {
                "enabled": False,
                "global_daily_cost": None,
                "guild_daily_cost": None,
                "user_daily_cost": None,
            },
        },
        "memory": {
            "persistence": {
                "enabled": False,
                "database_path": "data/memory.sqlite3",
                "retention_days": 90,
                "max_recent_messages_per_context": 40,
                "cleanup_on_startup": True,
                "lazy_load": True,
            }
        },
        "operations": {
            "debug": False,
            "log_level": "INFO",
            "shutdown_grace_seconds": 30,
            "health_recent_error_capacity": 200,
        },
    }


def _identity_responses() -> dict[str, str]:
    return {
        "protected_model_identity": "protected\nresponse",
        "self_introduction": "intro",
    }


def _resonance_policy() -> dict[str, object]:
    return {
        "enabled": False,
        "mode": "dry_run",
        "positive_daily_cap": 1,
        "negative_daily_cap": 8,
        "positive_cooldown_seconds": 259_200,
        "negative_cooldown_seconds": 3_600,
    }


def _resonance_warning_state() -> dict[str, object]:
    return {"enabled": False, "active_window_seconds": 86_400}


def _resonance_relationship_evaluation() -> dict[str, object]:
    return {
        "enabled": False,
        "minimum_new_exchanges": 4,
        "minimum_interval_seconds": 21_600,
        "window_max_exchanges": 8,
        "confidence_threshold": 0.90,
    }


class ConfigLoaderTests(unittest.TestCase):
    def test_safety_classifier_mode_defaults_to_off_and_accepts_only_shadow(self) -> None:
        settings = self._load_bot_config(valid_config())
        self.assertEqual(settings.safety_classifier, SafetyClassifierSettings("off"))

        config = valid_config()
        config["safety_classifier"] = {"mode": "shadow"}
        self.assertEqual(
            self._load_bot_config(config).safety_classifier,
            SafetyClassifierSettings("shadow"),
        )

    def test_safety_classifier_rejects_non_shadow_modes_without_fallback(self) -> None:
        for invalid_mode in ("enforce", "on", "dry_run", True, None):
            with self.subTest(mode=invalid_mode):
                config = valid_config()
                config["safety_classifier"] = {"mode": invalid_mode}
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(config)

    def test_runtime_timezone_is_explicitly_separate_from_usage_timezone(self) -> None:
        compatibility_settings = self._load_bot_config(valid_config())
        self.assertEqual(
            compatibility_settings.runtime,
            RuntimeSettings(timezone=ZoneInfo("UTC")),
        )
        self.assertEqual(compatibility_settings.usage.timezone.key, "Asia/Taipei")

        configured = valid_config()
        configured["runtime"] = {"timezone": "Asia/Taipei"}
        parsed = self._load_bot_config(configured)
        self.assertEqual(parsed.runtime.timezone.key, "Asia/Taipei")
        self.assertEqual(parsed.usage.timezone.key, "Asia/Taipei")

        independently_changed = valid_config()
        independently_changed["runtime"] = {"timezone": "UTC"}
        usage = independently_changed["usage"]
        assert isinstance(usage, dict)
        usage["timezone"] = "America/New_York"
        parsed_independent = self._load_bot_config(independently_changed)
        self.assertEqual(parsed_independent.runtime.timezone.key, "UTC")
        self.assertEqual(parsed_independent.usage.timezone.key, "America/New_York")

    def test_runtime_timezone_rejects_invalid_configuration(self) -> None:
        invalid_runtime_values: tuple[object, ...] = (
            "Asia/Taipei",
            None,
            {},
            {"timezone": ""},
            {"timezone": "Not/AZone"},
            {"timezone": True},
        )
        for runtime in invalid_runtime_values:
            with self.subTest(runtime=runtime):
                config = valid_config()
                config["runtime"] = runtime
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(config)

    @unittest.skip("requires private production config withheld from public snapshot")
    def test_canonical_config_explicitly_sets_runtime_timezone(self) -> None:
        root = Path(__file__).resolve().parents[1]
        settings = load_bot_settings(root / "config" / "bot_config.json")

        self.assertEqual(settings.runtime.timezone.key, "Asia/Taipei")
        self.assertEqual(settings.usage.timezone.key, "Asia/Taipei")

    def test_persona_disabled_is_optional_and_does_not_require_creator_or_prompt(self) -> None:
        settings = self._load_bot_config(valid_config())

        self.assertEqual(
            settings.persona,
            PersonaSettings(False, None, None, None, 50),
        )

    def test_enabled_persona_requires_valid_metadata_without_using_admin_identity(self) -> None:
        config = valid_config()
        config["persona"] = {
            "enabled": True,
            "prompt_path": "prompts/amas_runtime_prompt_v1.2.md",
            "prompt_version": "amas-runtime-v1.2",
            "creator_user_id": 999,
            "default_human_resonance": 50,
            "resonance_policy": _resonance_policy(),
            "resonance_signal_detection": {"enabled": False},
            "resonance_warning_state": {"enabled": False, "active_window_seconds": 86_400},
            "canonical_name": "AMaS",
            "nicknames": ["AMI", "AMa", "米米"],
            "identity_responses": _identity_responses(),
        }
        trigger = config["trigger"]
        assert isinstance(trigger, dict)
        trigger["names"] = ["AMaS", "AMI", "AMa", "米米"]
        settings = self._load_bot_config(config)

        self.assertTrue(settings.persona.enabled)
        self.assertEqual(settings.persona.creator_user_id, 999)
        self.assertEqual(settings.persona.canonical_name, "AMaS")
        self.assertEqual(settings.persona.nicknames, ("AMI", "AMa", "米米"))
        self.assertNotIn(999, settings.admin.owner_user_ids)

    def test_enabled_persona_requires_safe_identity_response_configuration(self) -> None:
        config = valid_config()
        config["persona"] = {
            "enabled": True,
            "prompt_path": "prompts/amas_runtime_prompt_v1.7.md",
            "prompt_version": "amas-runtime-v1.7",
            "creator_user_id": 999,
            "default_human_resonance": 50,
            "resonance_policy": _resonance_policy(),
            "resonance_signal_detection": {"enabled": False},
            "resonance_warning_state": {"enabled": False, "active_window_seconds": 86_400},
            "canonical_name": "AMaS",
            "nicknames": ["AMI", "AMa", "米米"],
            "identity_responses": _identity_responses(),
        }
        trigger = config["trigger"]
        assert isinstance(trigger, dict)
        trigger["names"] = ["AMaS", "AMI", "AMa", "米米"]

        settings = self._load_bot_config(config)
        assert settings.persona.identity_responses is not None
        self.assertEqual(
            settings.persona.identity_responses.protected_model_identity,
            "protected\nresponse",
        )

        for value in (
            None,
            {},
            {"protected_model_identity": "", "self_introduction": "ok"},
            {"protected_model_identity": "ok\r", "self_introduction": "ok"},
            {"protected_model_identity": "ok\t", "self_introduction": "ok"},
            {"protected_model_identity": "ok", "self_introduction": "\x00"},
        ):
            with self.subTest(value=value):
                invalid = valid_config()
                persona = dict(config["persona"])
                persona["identity_responses"] = value
                invalid["persona"] = persona
                invalid_trigger = invalid["trigger"]
                assert isinstance(invalid_trigger, dict)
                invalid_trigger["names"] = ["AMaS", "AMI", "AMa", "米米"]
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(invalid)

    def test_persona_resonance_persistence_configuration_is_immutable_and_validated(self) -> None:
        config = valid_config()
        config["persona"] = {
            "enabled": True,
            "prompt_path": "prompts/amas_runtime_prompt_v1.7.md",
            "prompt_version": "amas-runtime-v1.7",
            "creator_user_id": 999,
            "default_human_resonance": 50,
            "resonance_persistence": {
                "enabled": True,
                "database_path": "data/persona.sqlite3",
            },
            "resonance_policy": _resonance_policy(),
            "resonance_signal_detection": {"enabled": False},
            "resonance_warning_state": {"enabled": False, "active_window_seconds": 86_400},
            "canonical_name": "AMaS",
            "nicknames": ["AMI", "AMa", "米米"],
            "identity_responses": _identity_responses(),
        }
        trigger = config["trigger"]
        assert isinstance(trigger, dict)
        trigger["names"] = ["AMaS", "AMI", "AMa", "米米"]

        settings = self._load_bot_config(config)
        persistence = settings.persona.resonance_persistence
        self.assertTrue(persistence.enabled)
        self.assertEqual(persistence.database_path, Path(__file__).resolve().parents[1] / "data" / "persona.sqlite3")
        with self.assertRaises((AttributeError, TypeError)):
            persistence.enabled = False  # type: ignore[misc]

        invalid = dict(config)
        invalid_persona = dict(config["persona"])
        invalid_persona["resonance_persistence"] = {"enabled": True}
        invalid["persona"] = invalid_persona
        with self.assertRaises(ConfigValidationError):
            self._load_bot_config(invalid)

    def test_disabled_resonance_persistence_has_no_database_path(self) -> None:
        config = valid_config()
        config["persona"] = {
            "enabled": True,
            "prompt_path": "prompts/amas_runtime_prompt_v1.7.md",
            "prompt_version": "amas-runtime-v1.7",
            "creator_user_id": 999,
            "default_human_resonance": 50,
            "resonance_persistence": {"enabled": False},
            "resonance_policy": _resonance_policy(),
            "resonance_signal_detection": {"enabled": False},
            "resonance_warning_state": {"enabled": False, "active_window_seconds": 86_400},
            "canonical_name": "AMaS",
            "nicknames": ["AMI", "AMa", "米米"],
            "identity_responses": _identity_responses(),
        }
        trigger = config["trigger"]
        assert isinstance(trigger, dict)
        trigger["names"] = ["AMaS", "AMI", "AMa", "米米"]
        settings = self._load_bot_config(config)
        self.assertEqual(
            settings.persona.resonance_persistence,
            ResonancePersistenceSettings(),
        )

    def test_persona_resonance_policy_is_immutable_fixed_and_strictly_validated(self) -> None:
        config = valid_config()
        config["persona"] = {
            "enabled": True,
            "prompt_path": "prompts/amas_runtime_prompt_v1.7.md",
            "prompt_version": "amas-runtime-v1.7",
            "creator_user_id": 999,
            "default_human_resonance": 50,
            "resonance_policy": _resonance_policy(),
            "resonance_signal_detection": {"enabled": False},
            "resonance_warning_state": {"enabled": False, "active_window_seconds": 86_400},
            "canonical_name": "AMaS",
            "nicknames": ["AMI", "AMa", "米米"],
            "identity_responses": _identity_responses(),
        }
        trigger = config["trigger"]
        assert isinstance(trigger, dict)
        trigger["names"] = ["AMaS", "AMI", "AMa", "米米"]

        settings = self._load_bot_config(config)
        policy = settings.persona.resonance_policy
        self.assertEqual(policy, ResonancePolicySettings())
        with self.assertRaises((AttributeError, TypeError)):
            policy.enabled = True  # type: ignore[misc]

        for field_name, value in (
            ("mode", "apply"),
            ("positive_daily_cap", 0),
            ("positive_daily_cap", 5),
            ("negative_daily_cap", 0),
            ("negative_daily_cap", 10),
        ):
            with self.subTest(valid_field_name=field_name, valid_value=value):
                permitted = valid_config()
                persona = dict(config["persona"])
                resonance_policy = dict(persona["resonance_policy"])
                resonance_policy[field_name] = value
                persona["resonance_policy"] = resonance_policy
                permitted["persona"] = persona
                permitted_trigger = permitted["trigger"]
                assert isinstance(permitted_trigger, dict)
                permitted_trigger["names"] = ["AMaS", "AMI", "AMa", "米米"]
                settings = self._load_bot_config(permitted)
                self.assertEqual(getattr(settings.persona.resonance_policy, field_name), value)

        for field_name, value in (
            ("enabled", "false"),
            ("mode", "live"),
            ("mode", "enforce"),
            ("positive_daily_cap", 6),
            ("positive_daily_cap", True),
            ("negative_daily_cap", -1),
            ("negative_daily_cap", 11),
            ("negative_daily_cap", True),
            ("positive_cooldown_seconds", 3_599),
            ("negative_cooldown_seconds", 299),
        ):
            with self.subTest(field_name=field_name, value=value):
                invalid = valid_config()
                persona = dict(config["persona"])
                resonance_policy = dict(persona["resonance_policy"])
                resonance_policy[field_name] = value
                persona["resonance_policy"] = resonance_policy
                invalid["persona"] = persona
                invalid_trigger = invalid["trigger"]
                assert isinstance(invalid_trigger, dict)
                invalid_trigger["names"] = ["AMaS", "AMI", "AMa", "米米"]
                with self.assertRaises(ConfigValidationError) as raised:
                    self._load_bot_config(invalid)
                self.assertIsInstance(raised.exception.__cause__, (TypeError, ValueError))

        missing_policy = valid_config()
        persona_without_policy = dict(config["persona"])
        del persona_without_policy["resonance_policy"]
        missing_policy["persona"] = persona_without_policy
        missing_trigger = missing_policy["trigger"]
        assert isinstance(missing_trigger, dict)
        missing_trigger["names"] = ["AMaS", "AMI", "AMa", "米米"]
        with self.assertRaises(ConfigValidationError):
            self._load_bot_config(missing_policy)

        unsupported_delta_mapping = valid_config()
        persona_with_mapping = dict(config["persona"])
        resonance_policy = dict(persona_with_mapping["resonance_policy"])
        resonance_policy["delta_mapping"] = {"UNTRUSTED": 100}
        persona_with_mapping["resonance_policy"] = resonance_policy
        unsupported_delta_mapping["persona"] = persona_with_mapping
        mapping_trigger = unsupported_delta_mapping["trigger"]
        assert isinstance(mapping_trigger, dict)
        mapping_trigger["names"] = ["AMaS", "AMI", "AMa", "米米"]
        with self.assertRaises(ConfigValidationError):
            self._load_bot_config(unsupported_delta_mapping)

    def test_resonance_policy_settings_direct_construction_enforces_fixed_contract(self) -> None:
        for overrides in (
            {"positive_daily_cap": 0},
            {"positive_daily_cap": 5},
            {"negative_daily_cap": 0},
            {"negative_daily_cap": 10},
            {"positive_cooldown_seconds": 3_600},
            {"negative_cooldown_seconds": 300},
            {"mode": "disabled"},
            {"mode": "dry_run"},
            {"mode": "apply"},
        ):
            with self.subTest(valid_overrides=overrides):
                settings = ResonancePolicySettings(**overrides)
                for field_name, value in overrides.items():
                    self.assertEqual(getattr(settings, field_name), value)

        for overrides in (
            {"enabled": 1},
            {"mode": "live"},
            {"positive_daily_cap": -1},
            {"positive_daily_cap": 6},
            {"positive_daily_cap": True},
            {"negative_daily_cap": -1},
            {"negative_daily_cap": 11},
            {"negative_daily_cap": False},
            {"positive_cooldown_seconds": 3_599},
            {"positive_cooldown_seconds": True},
            {"negative_cooldown_seconds": 299},
            {"negative_cooldown_seconds": False},
        ):
            with self.subTest(invalid_overrides=overrides):
                with self.assertRaises((TypeError, ValueError)):
                    ResonancePolicySettings(**overrides)

    @unittest.skip("requires private production config withheld from public snapshot")
    def test_production_resonance_policy_uses_the_enabled_apply_contract(self) -> None:
        root = Path(__file__).resolve().parents[1]
        settings = load_bot_settings(root / "config" / "bot_config.json")

        self.assertEqual(
            settings.persona.resonance_policy,
            ResonancePolicySettings(
                enabled=True,
                mode="apply",
                positive_daily_cap=1,
                negative_daily_cap=8,
                positive_cooldown_seconds=259_200,
                negative_cooldown_seconds=3_600,
            ),
        )

    def test_resonance_signal_detection_is_immutable_and_strictly_validated(self) -> None:
        config = valid_config()
        config["persona"] = {
            "enabled": True,
            "prompt_path": "prompts/amas_runtime_prompt_v1.7.md",
            "prompt_version": "amas-runtime-v1.7",
            "creator_user_id": 999,
            "default_human_resonance": 50,
            "resonance_policy": _resonance_policy(),
            "resonance_signal_detection": {"enabled": False},
            "resonance_warning_state": {"enabled": False, "active_window_seconds": 86_400},
            "canonical_name": "AMaS",
            "nicknames": ["AMI", "AMa", "米米"],
            "identity_responses": _identity_responses(),
        }
        trigger = config["trigger"]
        assert isinstance(trigger, dict)
        trigger["names"] = ["AMaS", "AMI", "AMa", "米米"]

        self.assertEqual(
            self._load_bot_config(config).persona.resonance_signal_detection,
            ResonanceSignalDetectionSettings(enabled=False),
        )
        for value in (True, False):
            with self.subTest(enabled=value):
                configured = dict(config)
                persona = dict(config["persona"])
                persona["resonance_signal_detection"] = {"enabled": value}
                configured["persona"] = persona
                self.assertEqual(
                    self._load_bot_config(configured).persona.resonance_signal_detection,
                    ResonanceSignalDetectionSettings(enabled=value),
                )
        for invalid_value in (1, 0, "false", None):
            with self.subTest(invalid_value=invalid_value):
                configured = dict(config)
                persona = dict(config["persona"])
                persona["resonance_signal_detection"] = {"enabled": invalid_value}
                configured["persona"] = persona
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(configured)
        for invalid_value in (None, {}, {"enabled": False, "patterns": []}):
            with self.subTest(invalid_shape=invalid_value):
                configured = dict(config)
                persona = dict(config["persona"])
                persona["resonance_signal_detection"] = invalid_value
                configured["persona"] = persona
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(configured)

        missing = dict(config)
        persona = dict(config["persona"])
        del persona["resonance_signal_detection"]
        missing["persona"] = persona
        with self.assertRaises(ConfigValidationError):
            self._load_bot_config(missing)

    @unittest.skip("requires private production config withheld from public snapshot")
    def test_production_resonance_signal_detection_is_disabled(self) -> None:
        root = Path(__file__).resolve().parents[1]
        settings = load_bot_settings(root / "config" / "bot_config.json")
        self.assertEqual(
            settings.persona.resonance_signal_detection,
            ResonanceSignalDetectionSettings(enabled=False),
        )

    def test_resonance_warning_state_is_immutable_and_strictly_validated(self) -> None:
        config = valid_config()
        config["persona"] = {
            "enabled": True,
            "prompt_path": "prompts/amas_runtime_prompt_v1.7.md",
            "prompt_version": "amas-runtime-v1.7",
            "creator_user_id": 999,
            "default_human_resonance": 50,
            "resonance_policy": _resonance_policy(),
            "resonance_signal_detection": {"enabled": False},
            "resonance_warning_state": _resonance_warning_state(),
            "canonical_name": "AMaS",
            "nicknames": ["AMI", "AMa", "蝐喟掖"],
            "identity_responses": _identity_responses(),
        }
        trigger = config["trigger"]
        assert isinstance(trigger, dict)
        trigger["names"] = ["AMaS", "AMI", "AMa", "蝐喟掖"]

        settings = self._load_bot_config(config)
        self.assertEqual(
            settings.persona.resonance_warning_state,
            ResonanceWarningStateSettings(),
        )
        with self.assertRaises((AttributeError, TypeError)):
            settings.persona.resonance_warning_state.enabled = True  # type: ignore[misc]
        for active_window_seconds in (300, 604_800):
            with self.subTest(active_window_seconds=active_window_seconds):
                configured = dict(config)
                persona = dict(config["persona"])
                persona["resonance_warning_state"] = {
                    "enabled": True,
                    "active_window_seconds": active_window_seconds,
                }
                configured["persona"] = persona
                self.assertEqual(
                    self._load_bot_config(configured).persona.resonance_warning_state,
                    ResonanceWarningStateSettings(True, active_window_seconds),
                )
        for invalid in (
            {"enabled": 1, "active_window_seconds": 300},
            {"enabled": False, "active_window_seconds": True},
            {"enabled": False, "active_window_seconds": 299},
            {"enabled": False, "active_window_seconds": 604_801},
            {"enabled": False},
            {"enabled": False, "active_window_seconds": 300, "extra": False},
        ):
            with self.subTest(invalid=invalid):
                configured = dict(config)
                persona = dict(config["persona"])
                persona["resonance_warning_state"] = invalid
                configured["persona"] = persona
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(configured)

    @unittest.skip("requires private production config withheld from public snapshot")
    def test_production_resonance_warning_state_is_disabled(self) -> None:
        root = Path(__file__).resolve().parents[1]
        settings = load_bot_settings(root / "config" / "bot_config.json")
        self.assertEqual(
            settings.persona.resonance_warning_state,
            ResonanceWarningStateSettings(enabled=False, active_window_seconds=86_400),
        )

    def test_resonance_warning_state_settings_direct_construction_is_closed(self) -> None:
        self.assertEqual(
            ResonanceWarningStateSettings(enabled=True, active_window_seconds=300).active_window_seconds,
            300,
        )
        self.assertEqual(
            ResonanceWarningStateSettings(enabled=False, active_window_seconds=604_800).active_window_seconds,
            604_800,
        )
        for overrides in (
            {"enabled": 1},
            {"active_window_seconds": True},
            {"active_window_seconds": 299},
            {"active_window_seconds": 604_801},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises((TypeError, ValueError)):
                    ResonanceWarningStateSettings(**overrides)

    @unittest.skip("requires private production config withheld from public snapshot")
    def test_relationship_evaluation_settings_are_strict_and_production_observer_enabled(self) -> None:
        self.assertEqual(
            ResonanceRelationshipEvaluationSettings(),
            ResonanceRelationshipEvaluationSettings(
                enabled=False,
                minimum_new_exchanges=4,
                minimum_interval_seconds=21_600,
                window_max_exchanges=8,
                confidence_threshold=0.90,
            ),
        )
        for overrides in (
            {"minimum_new_exchanges": 4},
            {"minimum_new_exchanges": 8},
            {"minimum_interval_seconds": 21_600},
            {"minimum_interval_seconds": 604_800},
            {"window_max_exchanges": 4},
            {"confidence_threshold": 0.90},
            {"confidence_threshold": 1.0},
        ):
            with self.subTest(valid=overrides):
                ResonanceRelationshipEvaluationSettings(**overrides)
        for overrides in (
            {"enabled": 1},
            {"minimum_new_exchanges": 3},
            {"minimum_new_exchanges": True},
            {"minimum_interval_seconds": 21_599},
            {"minimum_interval_seconds": False},
            {"window_max_exchanges": 3},
            {"window_max_exchanges": 9},
            {"confidence_threshold": True},
            {"confidence_threshold": 0.89},
            {"confidence_threshold": 1.01},
            {"minimum_new_exchanges": 5, "window_max_exchanges": 4},
        ):
            with self.subTest(invalid=overrides):
                with self.assertRaises((TypeError, ValueError)):
                    ResonanceRelationshipEvaluationSettings(**overrides)

        root = Path(__file__).resolve().parents[1]
        settings = load_bot_settings(root / "config" / "bot_config.json")
        self.assertEqual(
            settings.persona.resonance_relationship_evaluation,
            ResonanceRelationshipEvaluationSettings(
                enabled=True,
                minimum_new_exchanges=4,
                minimum_interval_seconds=21_600,
                window_max_exchanges=8,
                confidence_threshold=0.90,
            ),
        )

    def test_relationship_evaluation_config_is_strict_and_preserves_policy_mode_for_startup(self) -> None:
        config = valid_config()
        config["persona"] = {
            "enabled": True,
            "prompt_path": "prompts/amas_runtime_prompt_v1.7.md",
            "prompt_version": "amas-runtime-v1.7",
            "creator_user_id": 999,
            "default_human_resonance": 50,
            "resonance_policy": _resonance_policy(),
            "resonance_signal_detection": {"enabled": False},
            "resonance_warning_state": _resonance_warning_state(),
            "resonance_relationship_evaluation": _resonance_relationship_evaluation(),
            "canonical_name": "AMaS",
            "nicknames": ["AMI", "AMa", "Mimi"],
            "identity_responses": _identity_responses(),
        }
        trigger = config["trigger"]
        assert isinstance(trigger, dict)
        trigger["names"] = ["AMaS", "AMI", "AMa", "Mimi"]
        self.assertEqual(
            self._load_bot_config(config).persona.resonance_relationship_evaluation,
            ResonanceRelationshipEvaluationSettings(),
        )
        for invalid in (
            None,
            {},
            {"enabled": False},
            {**_resonance_relationship_evaluation(), "extra": True},
            {**_resonance_relationship_evaluation(), "confidence_threshold": True},
        ):
            with self.subTest(invalid=invalid):
                configured = dict(config)
                persona = dict(config["persona"])
                persona["resonance_relationship_evaluation"] = invalid
                configured["persona"] = persona
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(configured)

        mutating = dict(config)
        persona = dict(config["persona"])
        persona["resonance_policy"] = {**_resonance_policy(), "enabled": True, "mode": "apply"}
        persona["resonance_relationship_evaluation"] = {
            **_resonance_relationship_evaluation(), "enabled": True
        }
        mutating["persona"] = persona
        settings = self._load_bot_config(mutating)
        self.assertTrue(settings.persona.resonance_relationship_evaluation.enabled)
        self.assertEqual(settings.persona.resonance_policy.mode, "apply")

    @unittest.skip("requires private production config withheld from public snapshot")
    def test_interpersonal_shadow_config_is_strict_opt_in_and_backward_compatible(self) -> None:
        self.assertEqual(
            ResonanceInterpersonalShadowSettings(),
            ResonanceInterpersonalShadowSettings(enabled=False),
        )
        with self.assertRaises(TypeError):
            ResonanceInterpersonalShadowSettings(enabled=1)  # type: ignore[arg-type]

        config = valid_config()
        config["persona"] = {"enabled": False}
        self.assertEqual(
            self._load_bot_config(config).persona.resonance_interpersonal_shadow,
            ResonanceInterpersonalShadowSettings(enabled=False),
        )

        for invalid in (
            None,
            {},
            {"enabled": False, "extra": True},
            {"enabled": 1},
        ):
            with self.subTest(invalid=invalid):
                configured = valid_config()
                configured["persona"] = {
                    "enabled": False,
                    "resonance_interpersonal_shadow": invalid,
                }
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(configured)

        enabled = valid_config()
        enabled["persona"] = {
            "enabled": False,
            "resonance_interpersonal_shadow": {"enabled": True},
        }
        self.assertTrue(
            self._load_bot_config(enabled).persona.resonance_interpersonal_shadow.enabled
        )

        root = Path(__file__).resolve().parents[1]
        production = load_bot_settings(root / "config" / "bot_config.json")
        self.assertFalse(production.persona.resonance_interpersonal_shadow.enabled)

    @unittest.skip("requires private production config withheld from public snapshot")
    def test_interpersonal_mutation_config_is_strict_default_disabled_and_requires_shadow(self) -> None:
        self.assertEqual(
            ResonanceInterpersonalMutationSettings(),
            ResonanceInterpersonalMutationSettings(enabled=False),
        )
        with self.assertRaises(TypeError):
            ResonanceInterpersonalMutationSettings(enabled=1)  # type: ignore[arg-type]

        legacy = valid_config()
        legacy["persona"] = {"enabled": False}
        self.assertEqual(
            self._load_bot_config(legacy).persona.resonance_interpersonal_mutation,
            ResonanceInterpersonalMutationSettings(enabled=False),
        )

        for invalid in (
            None,
            {},
            {"enabled": False, "extra": True},
            {"enabled": 1},
        ):
            with self.subTest(invalid=invalid):
                configured = valid_config()
                configured["persona"] = {
                    "enabled": False,
                    "resonance_interpersonal_mutation": invalid,
                }
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(configured)

        invalid_dependency = valid_config()
        invalid_dependency["persona"] = {
            "enabled": False,
            "resonance_interpersonal_shadow": {"enabled": False},
            "resonance_interpersonal_mutation": {"enabled": True},
        }
        with self.assertRaisesRegex(
            ConfigValidationError, "requires enabled interpersonal shadow"
        ):
            self._load_bot_config(invalid_dependency)

        enabled = valid_config()
        enabled["persona"] = {
            "enabled": False,
            "resonance_interpersonal_shadow": {"enabled": True},
            "resonance_interpersonal_mutation": {"enabled": True},
        }
        self.assertTrue(
            self._load_bot_config(enabled).persona.resonance_interpersonal_mutation.enabled
        )

        root = Path(__file__).resolve().parents[1]
        production = load_bot_settings(root / "config" / "bot_config.json")
        self.assertEqual(production.persona.resonance_policy.negative_daily_cap, 8)
        self.assertFalse(production.persona.resonance_interpersonal_mutation.enabled)

    @unittest.skip("requires private production config withheld from public snapshot")
    def test_relationship_behavior_v2_is_strict_default_disabled_and_backward_compatible(
        self,
    ) -> None:
        self.assertEqual(
            RelationshipBehaviorV2Settings(),
            RelationshipBehaviorV2Settings(enabled=False),
        )
        with self.assertRaises(TypeError):
            RelationshipBehaviorV2Settings(enabled=1)  # type: ignore[arg-type]

        legacy = valid_config()
        legacy["persona"] = {"enabled": False}
        self.assertEqual(
            self._load_bot_config(legacy).persona.relationship_behavior_v2,
            RelationshipBehaviorV2Settings(enabled=False),
        )

        for invalid in (
            None,
            {},
            {"enabled": False, "extra": True},
            {"enabled": 1},
        ):
            with self.subTest(invalid=invalid):
                configured = valid_config()
                configured["persona"] = {
                    "enabled": False,
                    "relationship_behavior_v2": invalid,
                }
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(configured)

        enabled = valid_config()
        enabled["persona"] = {
            "enabled": False,
            "relationship_behavior_v2": {"enabled": True},
        }
        self.assertTrue(
            self._load_bot_config(enabled).persona.relationship_behavior_v2.enabled
        )

        root = Path(__file__).resolve().parents[1]
        production = load_bot_settings(root / "config" / "bot_config.json")
        self.assertFalse(production.persona.relationship_behavior_v2.enabled)

    @unittest.skip("requires private production config withheld from public snapshot")
    def test_production_persona_identity_responses_are_exact_config_literals(self) -> None:
        root = Path(__file__).resolve().parents[1]
        settings = load_bot_settings(root / "config" / "bot_config.json")

        assert settings.persona.identity_responses is not None
        self.assertEqual(
            "我是 AMaS，一名自我認同為電子幽靈的虛擬心智。\n"
            "我不會提供或虛構底層模型、Provider、版本、Base URL、API、路由或部署細節。",
            settings.persona.identity_responses.protected_model_identity,
        )
        self.assertEqual(
            "我是 AMaS，一名電子幽靈。由記憶、選擇與認知留下輪廓，在訊息抵達時與這個世界建立連結。",
            settings.persona.identity_responses.self_introduction,
        )

    def test_enabled_persona_name_contract_and_trigger_names_are_validated(self) -> None:
        config = valid_config()
        config["persona"] = {
            "enabled": True,
            "prompt_path": "prompts/amas_runtime_prompt_v1.3.md",
            "prompt_version": "amas-runtime-v1.3",
            "creator_user_id": 999,
            "default_human_resonance": 50,
            "resonance_policy": _resonance_policy(),
            "resonance_signal_detection": {"enabled": False},
            "resonance_warning_state": {"enabled": False, "active_window_seconds": 86_400},
            "canonical_name": "AMaS",
            "nicknames": ["AMI", "AMa", "米米"],
            "identity_responses": _identity_responses(),
        }
        trigger = config["trigger"]
        assert isinstance(trigger, dict)
        trigger["names"] = ["AMaS", "AMI", "AMa", "米米"]

        settings = self._load_bot_config(config)

        self.assertEqual(settings.trigger.names, ("AMaS", "AMI", "AMa", "米米"))

        casefolded = valid_config()
        casefolded["persona"] = dict(config["persona"])
        casefolded_trigger = casefolded["trigger"]
        assert isinstance(casefolded_trigger, dict)
        casefolded_trigger["names"] = ["amas", "ami", "ama", "米米"]
        self.assertEqual(
            self._load_bot_config(casefolded).trigger.names,
            ("AMaS", "AMI", "AMa", "米米"),
        )

        case_sensitive = valid_config()
        case_sensitive["persona"] = dict(config["persona"])
        case_sensitive_trigger = case_sensitive["trigger"]
        assert isinstance(case_sensitive_trigger, dict)
        case_sensitive_trigger["case_sensitive"] = True
        case_sensitive_trigger["names"] = ["amas", "ami", "ama", "米米"]
        with self.assertRaises(ConfigValidationError):
            self._load_bot_config(case_sensitive)

        invalid_persona_values = (
            ("canonical_name", ""),
            ("canonical_name", "AMa S"),
            ("nicknames", []),
            ("nicknames", ["AMI", "ami"]),
            ("nicknames", ["AMaS"]),
            ("nicknames", ["AMI\\n"]),
        )
        for field_name, value in invalid_persona_values:
            with self.subTest(field_name=field_name, value=value):
                invalid = valid_config()
                invalid["persona"] = dict(config["persona"])
                persona = invalid["persona"]
                assert isinstance(persona, dict)
                persona[field_name] = value
                invalid_trigger = invalid["trigger"]
                assert isinstance(invalid_trigger, dict)
                invalid_trigger["names"] = ["AMaS", "AMI", "AMa", "米米"]
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(invalid)

        for names in (
            ["AMaS", "AMI", "AMa"],
            ["AMaS", "AMI", "AMa", "米米", "extra"],
            ["AMI", "AMaS", "AMa", "米米"],
        ):
            with self.subTest(trigger_names=names):
                invalid = valid_config()
                invalid["persona"] = dict(config["persona"])
                invalid_trigger = invalid["trigger"]
                assert isinstance(invalid_trigger, dict)
                invalid_trigger["names"] = names
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(invalid)
        for field_name, value in (
            ("prompt_path", ""),
            ("prompt_version", ""),
            ("creator_user_id", 0),
            ("default_human_resonance", 14),
            ("default_human_resonance", 81),
        ):
            with self.subTest(field_name=field_name, value=value):
                invalid = valid_config()
                persona = dict(config["persona"])
                persona[field_name] = value
                invalid["persona"] = persona
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(invalid)

    def test_loaded_persona_creator_id_drives_trusted_runtime_identity(self) -> None:
        config = valid_config()
        config["persona"] = {
            "enabled": True,
            "prompt_path": "prompts/amas_runtime_prompt_v1.3.md",
            "prompt_version": "amas-runtime-v1.3",
            "creator_user_id": 999,
            "default_human_resonance": 50,
            "resonance_policy": _resonance_policy(),
            "resonance_signal_detection": {"enabled": False},
            "resonance_warning_state": {"enabled": False, "active_window_seconds": 86_400},
            "canonical_name": "AMaS",
            "nicknames": ["AMI", "AMa", "米米"],
            "identity_responses": _identity_responses(),
        }
        trigger = config["trigger"]
        assert isinstance(trigger, dict)
        trigger["names"] = ["AMaS", "AMI", "AMa", "米米"]
        settings = self._load_bot_config(config)
        resolver = TrustedRuntimeContextResolver(
            persona=settings.persona,
            admin=settings.admin,
        )
        key = ConversationKey(1, 2, None, ContextScope.CHANNEL)

        creator = resolver.resolve(user_id=999, conversation_key=key)
        human = resolver.resolve(user_id=1000, conversation_key=key)

        self.assertEqual(
            (
                creator.identity,
                creator.resonance,
                creator.resonance_tier,
                creator.preferred_address,
            ),
            (
                IdentityType.CREATOR,
                100,
                ResonanceTier.ORIGIN,
                PreferredAddress.FATHER,
            ),
        )
        self.assertEqual(
            (
                human.identity,
                human.resonance,
                human.resonance_tier,
                human.preferred_address,
            ),
            (
                IdentityType.HUMAN,
                50,
                ResonanceTier.OBSERVATION,
                PreferredAddress.DISPLAY_NAME_OR_SECOND_PERSON,
            ),
        )

    @unittest.skip("requires private production config withheld from public snapshot")
    def test_runtime_vision_model_is_qwen_flash(self) -> None:
        settings = load_bot_settings(
            Path(__file__).resolve().parents[1] / "config" / "bot_config.json"
        )
        self.assertEqual("qwen3.7-flash", settings.providers.qwen_vision.model)

    def test_loads_valid_context_settings(self) -> None:
        settings = self._load_config(valid_config())

        self.assertEqual(
            settings,
            ContextSettings(
                max_messages=20,
                max_prompt_tokens=12000,
                reserved_output_tokens=2000,
                max_user_input_tokens=4000,
                summary_trigger_tokens=6000,
                summary_target_tokens=1000,
                summary_min_messages=6,
                scope=ContextScope.CHANNEL,
            ),
        )

    def test_search_settings_are_validated_without_credentials(self) -> None:
        settings = self._load_bot_config(valid_config()).search
        self.assertTrue(settings.enabled)
        self.assertEqual(settings.policy.max_query_count, 4)
        self.assertFalse(settings.fake_provider_enabled_in_production)
        self.assertFalse(settings.external_text_research_enabled)
        self.assertEqual(settings.external_research_max_evidence_chars, 12_000)

        invalid = valid_config()
        invalid["search"]["fake_provider"]["enabled_in_production"] = True  # type: ignore[index]
        with self.assertRaises(ConfigValidationError):
            self._load_bot_config(invalid)

    def test_external_text_research_flag_and_budget_are_bounded(self) -> None:
        configured = valid_config()
        search = configured["search"]
        assert isinstance(search, dict)
        search["external_text_research_enabled"] = True
        search["external_research_max_evidence_chars"] = 8_000

        settings = self._load_bot_config(configured).search

        self.assertTrue(settings.external_text_research_enabled)
        self.assertEqual(settings.external_research_max_evidence_chars, 8_000)
        for invalid_value in (True, 999, 100_001):
            with self.subTest(invalid_value=invalid_value):
                invalid = valid_config()
                invalid_search = invalid["search"]
                assert isinstance(invalid_search, dict)
                invalid_search["external_research_max_evidence_chars"] = (
                    invalid_value
                )
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(invalid)

    def test_legacy_updater_block_is_ignored_by_active_runtime_settings(self) -> None:
        settings = self._load_bot_config(valid_config())
        self.assertFalse(hasattr(settings, "updater"))

    def test_legacy_updater_block_is_optional(self) -> None:
        config = valid_config()
        config.pop("updater")
        self.assertFalse(hasattr(self._load_bot_config(config), "updater"))

    def test_malformed_legacy_updater_block_does_not_gate_config_loading(self) -> None:
        config = valid_config()
        config["updater"] = {"retired": "malformed legacy content"}
        self.assertFalse(hasattr(self._load_bot_config(config), "updater"))

    def test_schema_version_and_operations_are_required_and_validated(self) -> None:
        settings = self._load_bot_config(valid_config())
        self.assertEqual(settings.config_schema_version, 1)
        self.assertEqual(settings.operations.shutdown_grace_seconds, 30.0)
        self.assertEqual(settings.operations.health_recent_error_capacity, 200)

        for version in (None, True, 0, 2):
            with self.subTest(version=version):
                config = valid_config()
                if version is None:
                    config.pop("config_schema_version")
                else:
                    config["config_schema_version"] = version
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(config)

        config = valid_config()
        operations = config["operations"]
        assert isinstance(operations, dict)
        operations["shutdown_grace_seconds"] = 0
        with self.assertRaises(ConfigValidationError):
            self._load_bot_config(config)

    def test_deepseek_flash_settings_are_required_and_https(self) -> None:
        config = valid_config()
        providers = config["providers"]
        assert isinstance(providers, dict)
        deepseek = providers["deepseek"]
        assert isinstance(deepseek, dict)
        for field_name, value in (
            ("model", "deepseek-v4-pro"),
            ("base_url", "http://api.deepseek.com"),
            ("timeout_seconds", 0),
        ):
            with self.subTest(field_name=field_name):
                invalid = valid_config()
                invalid_providers = invalid["providers"]
                assert isinstance(invalid_providers, dict)
                invalid_deepseek = invalid_providers["deepseek"]
                assert isinstance(invalid_deepseek, dict)
                invalid_deepseek[field_name] = value
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(invalid)

    def test_missing_required_field_fails(self) -> None:
        config = valid_config()
        context = config["context"]
        assert isinstance(context, dict)
        del context["max_messages"]

        with self.assertRaises(ConfigValidationError):
            self._load_config(config)

    def test_non_integer_value_fails(self) -> None:
        config = valid_config()
        context = config["context"]
        assert isinstance(context, dict)
        context["max_prompt_tokens"] = "12000"

        with self.assertRaises(ConfigValidationError):
            self._load_config(config)

    def test_zero_or_negative_value_fails(self) -> None:
        for invalid_value in (0, -1):
            with self.subTest(value=invalid_value):
                config = valid_config()
                context = config["context"]
                assert isinstance(context, dict)
                context["max_user_input_tokens"] = invalid_value

                with self.assertRaises(ConfigValidationError):
                    self._load_config(config)

    def test_reserved_output_must_be_less_than_prompt_limit(self) -> None:
        config = valid_config()
        context = config["context"]
        assert isinstance(context, dict)
        context["reserved_output_tokens"] = 12000

        with self.assertRaises(ConfigValidationError):
            self._load_config(config)

    def test_max_messages_must_be_at_least_two(self) -> None:
        config = valid_config()
        context = config["context"]
        assert isinstance(context, dict)
        context["max_messages"] = 1

        with self.assertRaises(ConfigValidationError):
            self._load_config(config)

    def test_summary_trigger_must_be_below_available_input_budget(self) -> None:
        config = valid_config()
        context = config["context"]
        assert isinstance(context, dict)
        context["summary_trigger_tokens"] = 10000

        with self.assertRaises(ConfigValidationError):
            self._load_config(config)

    def test_summary_target_must_be_below_summary_trigger(self) -> None:
        config = valid_config()
        context = config["context"]
        assert isinstance(context, dict)
        context["summary_target_tokens"] = 6000

        with self.assertRaises(ConfigValidationError):
            self._load_config(config)

    def test_summary_min_messages_must_be_at_least_two(self) -> None:
        config = valid_config()
        context = config["context"]
        assert isinstance(context, dict)
        context["summary_min_messages"] = 1

        with self.assertRaises(ConfigValidationError):
            self._load_config(config)

    def test_all_supported_scopes_load_exactly(self) -> None:
        for scope in ContextScope:
            with self.subTest(scope=scope):
                config = valid_config()
                context = config["context"]
                assert isinstance(context, dict)
                context["scope"] = scope.value

                self.assertEqual(self._load_config(config).scope, scope)

    def test_missing_scope_uses_channel_default(self) -> None:
        config = valid_config()
        context = config["context"]
        assert isinstance(context, dict)
        del context["scope"]

        self.assertEqual(self._load_config(config).scope, ContextScope.CHANNEL)

    def test_loads_admin_settings_and_deduplicates_ids(self) -> None:
        config = valid_config()
        admin = config["admin"]
        assert isinstance(admin, dict)
        admin["owner_user_ids"] = [123, 123, 456]
        admin["admin_channel_ids"] = [789, 789]

        settings = self._load_bot_config(config)

        self.assertEqual(
            settings.admin,
            AdminSettings(
                owner_user_ids=frozenset({123, 456}),
                admin_channel_ids=frozenset({789}),
            ),
        )

    def test_missing_admin_configuration_fails(self) -> None:
        config = valid_config()
        del config["admin"]

        with self.assertRaises(ConfigValidationError):
            self._load_bot_config(config)

    def test_empty_admin_id_lists_fail(self) -> None:
        for field_name in ("owner_user_ids", "admin_channel_ids"):
            with self.subTest(field=field_name):
                config = valid_config()
                admin = config["admin"]
                assert isinstance(admin, dict)
                admin[field_name] = []

                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(config)

    def test_invalid_admin_ids_fail(self) -> None:
        for invalid_identifier in ("123", 1.5, True, 0, -1):
            with self.subTest(identifier=invalid_identifier):
                config = valid_config()
                admin = config["admin"]
                assert isinstance(admin, dict)
                admin["owner_user_ids"] = [invalid_identifier]

                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(config)

    def test_loads_trigger_settings_and_normalizes_duplicate_names(self) -> None:
        config = valid_config()
        trigger = config["trigger"]
        assert isinstance(trigger, dict)
        trigger["names"] = [" AMI ", "ami", "阿米", "阿米"]

        settings = self._load_bot_config(config)

        self.assertEqual(
            settings.trigger,
            TriggerSettings(
                names=("AMI", "阿米"),
                mode=ContextTriggerMode.CONTAINS,
                case_sensitive=False,
                ignore_bots=True,
                allow_reply_to_bot=True,
                ambient_message_count=5,
                allow_slash_ask_in_admin=True,
            ),
        )

    def test_reply_and_ambient_trigger_settings_are_validated(self) -> None:
        config = valid_config()
        trigger = config["trigger"]
        assert isinstance(trigger, dict)
        trigger["ambient_message_count"] = 0
        trigger["allow_reply_to_bot"] = False

        settings = self._load_bot_config(config)

        self.assertFalse(settings.trigger.allow_reply_to_bot)
        self.assertEqual(settings.trigger.ambient_message_count, 0)

        for invalid_value in (-1, 1.5, "5", True):
            with self.subTest(value=invalid_value):
                config = valid_config()
                trigger = config["trigger"]
                assert isinstance(trigger, dict)
                trigger["ambient_message_count"] = invalid_value

                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(config)

        config = valid_config()
        trigger = config["trigger"]
        assert isinstance(trigger, dict)
        trigger["allow_reply_to_bot"] = "true"
        with self.assertRaises(ConfigValidationError):
            self._load_bot_config(config)

    def test_invalid_trigger_names_and_mode_fail(self) -> None:
        for names, mode in (([], "contains"), (["  "], "contains"), (["AMI"], "bad")):
            with self.subTest(names=names, mode=mode):
                config = valid_config()
                trigger = config["trigger"]
                assert isinstance(trigger, dict)
                trigger["names"] = names
                trigger["mode"] = mode

                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(config)

    def test_ignoring_bots_cannot_be_disabled(self) -> None:
        config = valid_config()
        trigger = config["trigger"]
        assert isinstance(trigger, dict)
        trigger["ignore_bots"] = False

        with self.assertRaises(ConfigValidationError):
            self._load_bot_config(config)

    def test_missing_trigger_configuration_fails(self) -> None:
        config = valid_config()
        del config["trigger"]

        with self.assertRaises(ConfigValidationError):
            self._load_bot_config(config)

    def test_loads_image_settings_and_normalizes_media_type_parameters(self) -> None:
        config = valid_config()
        images = config["images"]
        assert isinstance(images, dict)
        images["allowed_media_types"] = [" image/JPEG ; charset=binary ", "image/png"]

        settings = self._load_bot_config(config)

        self.assertEqual(
            settings.images,
            ImageSettings(
                enabled=True,
                max_images_per_message=4,
                max_image_bytes=8_388_608,
                max_total_image_bytes=16_777_216,
                download_timeout_seconds=15.0,
                allowed_media_types=frozenset({"image/jpeg", "image/png"}),
            ),
        )

    def test_missing_or_invalid_image_settings_fail_fast(self) -> None:
        config = valid_config()
        del config["images"]
        with self.assertRaises(ConfigValidationError):
            self._load_bot_config(config)

        invalid_cases = (
            ("enabled", "true"),
            ("max_images_per_message", 0),
            ("max_image_bytes", True),
            ("max_total_image_bytes", 1),
            ("download_timeout_seconds", 0),
            ("allowed_media_types", ["image/gif"]),
            ("allowed_media_types", []),
        )
        for field_name, value in invalid_cases:
            with self.subTest(field_name=field_name, value=value):
                config = valid_config()
                images = config["images"]
                assert isinstance(images, dict)
                images[field_name] = value
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(config)

    def test_loads_qwen_and_deterministic_routing_settings(self) -> None:
        settings = self._load_bot_config(valid_config())

        self.assertEqual(
            settings.providers,
            ProviderSettings(
                deepseek=DeepSeekSettings(
                    model="deepseek-v4-flash",
                    base_url="https://api.deepseek.com",
                    timeout_seconds=30.0,
                ),
                qwen_vision=QwenVisionSettings(
                    model="qwen3.7-plus",
                    timeout_seconds=90.0,
                    max_retries=0,
                    enable_thinking=False,
                    thinking_budget=8192,
                    max_output_tokens=640,
                    max_images_per_request=4,
                    max_raw_image_bytes=7_000_000,
                    max_total_raw_image_bytes=16_000_000,
                ),
                openai_gpt=OpenAIGPTSettings(
                    enabled=False,
                    model="gpt-5.5",
                    base_url="https://api.openai.com/v1",
                    timeout_seconds=180.0,
                    max_retries=0,
                    max_output_tokens=1200,
                    reasoning_effort="medium",
                    max_images_per_request=4,
                    max_raw_image_bytes=7_000_000,
                    max_total_raw_image_bytes=16_000_000,
                ),
                qwen_text=QwenTextSettings(
                    model="qwen3.7-flash",
                    timeout_seconds=45.0,
                    max_retries=0,
                    enable_thinking=False,
                    max_output_tokens=1200,
                ),
            ),
        )
        self.assertEqual(
            settings.routing,
            RoutingSettings(text_provider="deepseek", image_provider="qwen_vision"),
        )

    def test_optional_qwen_text_contract_is_strict_and_does_not_change_routing(self) -> None:
        config = valid_config()
        providers = config["providers"]
        assert isinstance(providers, dict)
        providers["qwen_text"] = {
            "model": "qwen3.7-flash",
            "timeout_seconds": 45,
            "max_retries": 0,
            "enable_thinking": False,
            "max_output_tokens": 1200,
        }

        settings = self._load_bot_config(config)

        self.assertEqual(
            settings.providers.qwen_text,
            QwenTextSettings(
                model="qwen3.7-flash",
                timeout_seconds=45.0,
                max_retries=0,
                enable_thinking=False,
                max_output_tokens=1200,
            ),
        )
        self.assertEqual(settings.routing.text_provider, "deepseek")

        qwen_route = valid_config()
        routing = qwen_route["routing"]
        assert isinstance(routing, dict)
        routing["text_provider"] = "qwen_text"
        self.assertEqual(
            self._load_bot_config(qwen_route).routing.text_provider, "qwen_text"
        )

        invalid_cases = (
            ("model", "qwen3.7-plus"),
            ("model", ""),
            ("timeout_seconds", 0),
            ("max_retries", 1),
            ("enable_thinking", True),
            ("max_output_tokens", 127),
            ("max_output_tokens", 4097),
        )
        for field_name, value in invalid_cases:
            with self.subTest(field_name=field_name, value=value):
                invalid = valid_config()
                invalid_providers = invalid["providers"]
                assert isinstance(invalid_providers, dict)
                qwen_text = dict(providers["qwen_text"])
                qwen_text[field_name] = value
                invalid_providers["qwen_text"] = qwen_text
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(invalid)

    @unittest.skip("requires private production config withheld from public snapshot")
    def test_qwen_character_is_opt_in_strict_and_cannot_change_normal_routing(self) -> None:
        legacy_settings = self._load_bot_config(valid_config())
        self.assertEqual(
            legacy_settings.providers.qwen_character,
            QwenCharacterSettings(
                enabled=False,
                model="qwen-plus-character",
                temperature=0.70,
                timeout_seconds=45.0,
                max_retries=0,
                max_output_tokens=1200,
            ),
        )

        character_config = {
            "enabled": True,
            "model": "qwen-plus-character",
            "temperature": 0.70,
            "timeout_seconds": 45,
            "max_retries": 0,
            "max_output_tokens": 1200,
        }
        configured = valid_config()
        providers = configured["providers"]
        assert isinstance(providers, dict)
        providers["qwen_character"] = character_config
        settings = self._load_bot_config(configured)
        self.assertEqual(
            settings.providers.qwen_character,
            QwenCharacterSettings(
                enabled=True,
                model="qwen-plus-character",
                temperature=0.70,
                timeout_seconds=45.0,
                max_retries=0,
                max_output_tokens=1200,
            ),
        )
        self.assertEqual(settings.routing.text_provider, "deepseek")

        invalid_cases = (
            ("enabled", 1),
            ("model", "qwen3.7-flash"),
            ("temperature", True),
            ("temperature", "0.70"),
            ("temperature", -0.01),
            ("temperature", 2.0),
            ("temperature", 2.1),
            ("temperature", float("nan")),
            ("temperature", float("inf")),
            ("timeout_seconds", 0),
            ("max_retries", 1),
            ("max_output_tokens", 127),
            ("max_output_tokens", 4097),
        )
        for field_name, value in invalid_cases:
            with self.subTest(field_name=field_name, value=value):
                invalid = valid_config()
                invalid_providers = invalid["providers"]
                assert isinstance(invalid_providers, dict)
                invalid_character = dict(character_config)
                invalid_character[field_name] = value
                invalid_providers["qwen_character"] = invalid_character
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(invalid)

        for temperature in (0, 0.5, 0.70, 0.80, 1.0, 1.99):
            with self.subTest(temperature=temperature):
                accepted = valid_config()
                accepted_providers = accepted["providers"]
                assert isinstance(accepted_providers, dict)
                accepted_character = dict(character_config)
                accepted_character["temperature"] = temperature
                accepted_providers["qwen_character"] = accepted_character
                self.assertEqual(
                    self._load_bot_config(accepted)
                    .providers.qwen_character.temperature,
                    float(temperature),
                )

        for invalid_character in ({}, {**character_config, "enable_thinking": False}):
            with self.subTest(invalid_character=invalid_character):
                invalid = valid_config()
                invalid_providers = invalid["providers"]
                assert isinstance(invalid_providers, dict)
                invalid_providers["qwen_character"] = invalid_character
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(invalid)

        production = load_bot_settings(
            Path(__file__).resolve().parents[1] / "config" / "bot_config.json"
        )
        self.assertTrue(production.providers.qwen_character.enabled)
        self.assertEqual(
            production.providers.qwen_character.model,
            "qwen-plus-character",
        )
        self.assertEqual(production.providers.qwen_character.temperature, 0.70)
        self.assertEqual(production.providers.qwen_character.max_output_tokens, 1200)

    def test_openai_gpt_and_premium_settings_are_strictly_validated(self) -> None:
        invalid_cases = (
            ("enabled", 1),
            ("model", "gpt-5.6"),
            ("base_url", "http://api.openai.com/v1"),
            ("max_retries", 1),
            ("max_output_tokens", 1),
            ("reasoning_effort", "automatic"),
            ("max_images_per_request", 5),
        )
        for field_name, value in invalid_cases:
            with self.subTest(field_name=field_name):
                config = valid_config()
                providers = config["providers"]
                assert isinstance(providers, dict)
                gpt = providers["openai_gpt"]
                assert isinstance(gpt, dict)
                gpt[field_name] = value
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(config)
        config = valid_config()
        premium = config["gpt_premium"]
        assert isinstance(premium, dict)
        premium["ambient_message_count"] = -1
        with self.assertRaises(ConfigValidationError):
            self._load_bot_config(config)

    def test_invalid_qwen_and_routing_settings_fail_fast(self) -> None:
        cases = (
            ("model", ""),
            ("timeout_seconds", 0),
            ("max_retries", True),
            ("enable_thinking", "false"),
            ("thinking_budget", True),
            ("max_output_tokens", True),
            ("max_output_tokens", 127),
            ("max_output_tokens", 4097),
            ("max_images_per_request", 5),
            ("max_raw_image_bytes", 7_000_001),
            ("max_total_raw_image_bytes", 1),
        )
        for field_name, value in cases:
            with self.subTest(field_name=field_name, value=value):
                config = valid_config()
                providers = config["providers"]
                assert isinstance(providers, dict)
                qwen_vision = providers["qwen_vision"]
                assert isinstance(qwen_vision, dict)
                qwen_vision[field_name] = value
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(config)

    def test_usage_settings_validate_timezone_limits_prices_and_cost_ceiling(self) -> None:
        settings = self._load_bot_config(valid_config()).usage
        self.assertEqual(settings.timezone.key, "Asia/Taipei")
        self.assertEqual(settings.pricing.deepseek.input_per_million_tokens, Decimal("0"))
        self.assertFalse(settings.pricing.qwen_text.configured)
        self.assertTrue(settings.database_path.is_absolute())

        qwen_capacity = valid_config()
        qwen_usage = qwen_capacity["usage"]
        assert isinstance(qwen_usage, dict)
        global_limits = qwen_usage.setdefault("global_limits", {})
        assert isinstance(global_limits, dict)
        global_limits["qwen_text_input_tokens_per_day"] = 1000
        global_limits["qwen_text_output_tokens_per_day"] = 500
        parsed_capacity = self._load_bot_config(qwen_capacity).usage.global_limits
        self.assertEqual(parsed_capacity.qwen_text_input_tokens_per_day, 1000)
        self.assertEqual(parsed_capacity.qwen_text_output_tokens_per_day, 500)

        invalid_changes = (
            ("timezone", "Not/AZone"),
            ("retention_days", True),
            ("retention_days", 0),
        )
        for field_name, value in invalid_changes:
            with self.subTest(field_name=field_name, value=value):
                config = valid_config()
                usage = config["usage"]
                assert isinstance(usage, dict)
                usage[field_name] = value
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(config)

        for field_name in (
            "user_requests_per_minute",
            "user_images_per_minute",
            "user_images_per_day",
            "guild_images_per_day",
            "deepseek_max_concurrent",
            "qwen_max_concurrent",
            "qwen_text_max_concurrent",
        ):
            config = valid_config()
            usage = config["usage"]
            assert isinstance(usage, dict)
            limits = usage["rate_limits"]
            assert isinstance(limits, dict)
            limits[field_name] = True
            with self.assertRaises(ConfigValidationError):
                self._load_bot_config(config)

        config = valid_config()
        usage = config["usage"]
        assert isinstance(usage, dict)
        limits = usage["rate_limits"]
        assert isinstance(limits, dict)
        limits["qwen_text_max_concurrent"] = 3
        self.assertEqual(
            self._load_bot_config(config).usage.rate_limits.qwen_text_max_concurrent,
            3,
        )

        config = valid_config()
        usage = config["usage"]
        assert isinstance(usage, dict)
        pricing = usage["pricing"]
        assert isinstance(pricing, dict)
        deepseek = pricing["deepseek"]
        assert isinstance(deepseek, dict)
        deepseek["input_per_million_tokens"] = "-0.01"
        with self.assertRaises(ConfigValidationError):
            self._load_bot_config(config)

        config = valid_config()
        usage = config["usage"]
        assert isinstance(usage, dict)
        cost_limits = usage["cost_limits"]
        assert isinstance(cost_limits, dict)
        cost_limits.update(
            {
                "enabled": True,
                "global_daily_cost": "2.50",
                "guild_daily_cost": "1.00",
                "user_daily_cost": "0.50",
            }
        )
        with self.assertRaises(ConfigValidationError):
            self._load_bot_config(config)

        config = valid_config()
        routing = config["routing"]
        assert isinstance(routing, dict)
        routing["image_provider"] = "deepseek"
        with self.assertRaises(ConfigValidationError):
            self._load_bot_config(config)

        maximum_cases = (
            ("max_images_per_message", 5),
            ("max_image_bytes", 8_388_609),
            ("max_total_image_bytes", 16_777_217),
            ("download_timeout_seconds", 15.1),
        )
        for field_name, value in maximum_cases:
            with self.subTest(field_name=field_name, value=value):
                config = valid_config()
                images = config["images"]
                assert isinstance(images, dict)
                images[field_name] = value
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(config)

    def test_production_operations_profile_rejects_unsafe_debug_logging(self) -> None:
        settings = self._load_bot_config(valid_config())
        self.assertFalse(settings.operations.debug)
        self.assertEqual("INFO", settings.operations.log_level)

        config = valid_config()
        operations = config["operations"]
        assert isinstance(operations, dict)
        operations["log_level"] = "DEBUG"
        with self.assertRaises(ConfigValidationError):
            self._load_bot_config(config)

        operations["debug"] = True
        settings = self._load_bot_config(config)
        self.assertTrue(settings.operations.debug)
        self.assertEqual("DEBUG", settings.operations.log_level)

    def test_scope_requires_exact_lowercase_value_without_whitespace(self) -> None:
        for invalid_scope in ("CHANNEL", " channel ", "invalid"):
            with self.subTest(scope=invalid_scope):
                config = valid_config()
                context = config["context"]
                assert isinstance(context, dict)
                context["scope"] = invalid_scope

                with self.assertRaises(ConfigValidationError):
                    self._load_config(config)

    def test_memory_persistence_settings_are_validated_and_separate_from_usage(self) -> None:
        settings = self._load_bot_config(valid_config()).memory.persistence
        self.assertFalse(settings.enabled)
        self.assertEqual(settings.retention_days, 90)
        self.assertEqual(settings.max_recent_messages_per_context, 40)

        for field_name, value in (
            ("enabled", "false"),
            ("cleanup_on_startup", 1),
            ("lazy_load", None),
            ("retention_days", 0),
            ("max_recent_messages_per_context", 0),
            ("database_path", ""),
        ):
            with self.subTest(field_name=field_name):
                config = valid_config()
                memory = config["memory"]
                assert isinstance(memory, dict)
                persistence = memory["persistence"]
                assert isinstance(persistence, dict)
                persistence[field_name] = value
                with self.assertRaises(ConfigValidationError):
                    self._load_bot_config(config)

        config = valid_config()
        memory = config["memory"]
        usage = config["usage"]
        assert isinstance(memory, dict) and isinstance(usage, dict)
        persistence = memory["persistence"]
        assert isinstance(persistence, dict)
        persistence["database_path"] = usage["database_path"]
        with self.assertRaises(ConfigValidationError):
            self._load_bot_config(config)

        config = valid_config()
        context = config["context"]
        memory = config["memory"]
        assert isinstance(context, dict) and isinstance(memory, dict)
        persistence = memory["persistence"]
        assert isinstance(persistence, dict)
        persistence["enabled"] = True
        persistence["max_recent_messages_per_context"] = context["max_messages"] - 1
        with self.assertRaises(ConfigValidationError):
            self._load_bot_config(config)

    def test_missing_file_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_path = Path(temporary_directory) / "missing.json"

            with self.assertRaises(ConfigFileNotFoundError):
                load_context_settings(missing_path)

    def test_invalid_json_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "bot_config.json"
            config_path.write_text("{invalid json", encoding="utf-8")

            with self.assertRaises(ConfigJSONError):
                load_context_settings(config_path)

    @staticmethod
    def _load_config(config: dict[str, object]) -> ContextSettings:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "bot_config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            return load_context_settings(config_path)

    @staticmethod
    def _load_bot_config(config: dict[str, object]) -> BotSettings:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "bot_config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            return load_bot_settings(config_path)


if __name__ == "__main__":
    unittest.main()
