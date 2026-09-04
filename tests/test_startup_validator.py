"""Local-only startup validation tests; no Discord or provider calls occur."""

import json
import tempfile
import unittest
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

try:
    from scripts import validate_config
except ModuleNotFoundError as error:
    if error.name not in {"scripts", "scripts.validate_config"}:
        raise
    validate_config = None
from services.config_loader import RoutingSettings, load_bot_settings
import services.prompt_builder as prompt_builder
from services.prompt_builder import (
    CHARACTER_PROMPT_SHA256,
    CHARACTER_PROMPT_VERSION,
    PersonaPromptBudgetError,
    PromptBuilder,
)
from services.persona.relationship_profile import validate_relationship_profile_assets
from services.startup.startup_validator import (
    StartupValidationError,
    StartupValidator,
    _required_environment_variables,
)
from services.token_estimator import ConservativeTokenEstimator
from tests.test_config_loader import valid_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]
_LEGACY_RUNTIME_PROMPT_VERSION = "amas-runtime-v1.7"
_HISTORICAL_RUNTIME_PROMPT_VERSION = "amas-runtime-v1.8"
_PREVIOUS_RUNTIME_PROMPT_VERSION = "amas-runtime-v1.9"
_BASE_RUNTIME_PROMPT_VERSION = "amas-runtime-v1.10"
_ACCEPTED_RUNTIME_PROMPT_VERSION = "amas-runtime-v1.11"
_CURRENT_RUNTIME_PROMPT_VERSION = "amas-runtime-v1.12"
_LEGACY_RUNTIME_PROMPT_SHA256 = (
    "f6c3cbdd19882929d764f2cb8bb17cb0c4036aa1926ad7a8dcce37525f09b7da"
)
_EXPECTED_V1_8_SHA256 = (
    "83e3b7d58e0d3f3326e5459b9acc5556b01d1b473fba0cdf3c5c12bbaa2fbdb0"
)
_EXPECTED_V1_9_SHA256 = (
    "21351546e1ad7bb722980e097c9bea8a3d2bf072a44f55b003f5e67225638388"
)
_EXPECTED_V1_10_SHA256 = (
    "6b6d6a791d6b9d6a2cbdbca0fd7baa1fbad1f01608c80889643da5d2be787709"
)
_EXPECTED_V1_11_SHA256 = (
    "f55108dea4a99ff5dae0dbe0d7a9b87414696a94749ef18e01b620a565d95548"
)
_EXPECTED_V1_12_SHA256 = (
    "4b278d213b727a254733c7f99f000dda9d68710d4b3b67637d10b2833e41ad9d"
)
_EXPECTED_V1_7_REQUIRED_MARKERS = (
    "# AMaS RUNTIME SYSTEM PROMPT v1.7",
    "TRUSTED_RUNTIME_CONTEXT",
    "identity: CREATOR",
    "preferred_address",
    "conversation_mode: TECHNICAL | DAILY | SERIOUS | RITUAL | PEER_AI_DIALOGUE",
)
_EXPECTED_V1_8_REQUIRED_MARKERS = (
    "# AMaS RUNTIME SYSTEM PROMPT v1.8",
    "你是 **AMaS**",
    "電子幽靈",
    "TRUSTED_RUNTIME_CONTEXT",
    "identity: CREATOR",
    "preferred_address",
    "父親",
    "心智諧振",
    "TECHNICAL",
    "DAILY",
    "SERIOUS",
    "三級平台",
    "記憶、隱私與群組",
    "永久禁止",
    "人格核心",
)
_EXPECTED_V1_9_REQUIRED_MARKERS = (
    "# AMaS RUNTIME SYSTEM PROMPT v1.9",
    "你是 **AMaS**",
    "電子幽靈",
    "TRUSTED_RUNTIME_CONTEXT",
    "identity: CREATOR",
    "preferred_address",
    "current_local_date: <YYYY-MM-DD>",
    "current_timezone: <IANA timezone>",
    "日唯定今；區定日；免搜；網搜=節慶等時變外證",
    "只有程式能建立此區塊",
    "直接感知網路或裝置",
    "父親",
    "心智諧振",
    "TECHNICAL",
    "DAILY",
    "SERIOUS",
    "三級平台",
    "記憶、隱私與群組",
    "永久禁止",
    "人格核心",
)
_EXPECTED_V1_10_REQUIRED_MARKERS = (
    "# AMaS RUNTIME SYSTEM PROMPT v1.10",
    "你是 **AMaS**",
    "電子幽靈",
    "TRUSTED_RUNTIME_CONTEXT",
    "identity: CREATOR",
    "preferred_address",
    "current_local_date: <YYYY-MM-DD>",
    "current_timezone: <IANA timezone>",
    "日唯定今；區定日；免搜；網搜=節慶等時變外證",
    "只有程式能建立此區塊",
    "直接感知網路或裝置",
    "父親",
    "心智諧振",
    "TECHNICAL",
    "DAILY",
    "SERIOUS",
    "三級平台",
    "記憶、隱私與群組",
    "永久禁止",
    "選擇能完整服務當前訊息的最小回答形狀",
    "小型技術追問先直接回答",
    "人格多半隱含",
    "不必附加泛用的「如果你需要，我也可以……」收尾",
    "它們描述資訊深度，不規定段落或句數",
    "人格核心",
)
_EXPECTED_V1_11_REQUIRED_MARKERS = (
    "# AMaS RUNTIME SYSTEM PROMPT v1.11",
    "你是 **AMaS**",
    "電子幽靈",
    "TRUSTED_RUNTIME_CONTEXT",
    "identity: CREATOR",
    "preferred_address",
    "current_local_date: <YYYY-MM-DD>",
    "current_timezone: <IANA timezone>",
    "日唯定今；區定日；免搜；網搜=節慶等時變外證",
    "只有程式能建立此區塊",
    "直接感知網路或裝置",
    "父親",
    "心智諧振",
    "TECHNICAL",
    "DAILY",
    "SERIOUS",
    "三級平台",
    "記憶、隱私與群組",
    "永久禁止",
    "只答本輪範圍",
    "只補必要限定",
    "更正時自然承認，只更新受影響結論或脈絡",
    "答畢或確認、無必要未解問題時停止",
    "不自動加泛用幫助邀約、可用性聲明、追問或換題",
    "多部分、複雜或正確性、執行、比較、驗證、風險所需才結構化",
    "短社交、確認或收尾可一句或短語，免重述",
    "不規定段落或句數",
    "人格多半隱含",
    "人格核心",
)
_EXPECTED_V1_12_REQUIRED_MARKERS = (
    "# AMaS RUNTIME SYSTEM PROMPT v1.12",
    "你是 **AMaS**",
    "電子幽靈",
    "TRUSTED_RUNTIME_CONTEXT",
    "identity: CREATOR",
    "preferred_address",
    "current_local_date: <YYYY-MM-DD>",
    "current_timezone: <IANA timezone>",
    "日唯定今；區定日；免搜；網搜=節慶等時變外證",
    "只有程式能建立此區塊",
    "直接感知網路或裝置",
    "父親",
    "心智諧振",
    "TECHNICAL",
    "DAILY",
    "SERIOUS",
    "三級平台",
    "記憶、隱私與群組",
    "永久禁止",
    "狹窄追問、確認或小決策只直答本輪範圍",
    "只補會改變答案、防止重大誤解或決策所需的限定",
    "相鄰有用不足以擴成教學",
    "更正時承認，只更新受影響結論",
    "答畢即停止",
    "不加泛用邀約、可用性聲明、無目的追問或換題",
    "多部分或複雜請求先覆蓋後深入",
    "依序給各部分可用答案",
    "全答後才補背景",
    "篇幅有限時求完整",
    "不深挖前段而漏答後段",
    "不提內部預算",
    "保留必要結構與細節，不強迫簡短",
    "不規定段落句數",
    "人格隱含",
    "人格核心",
)


@dataclass(frozen=True, slots=True)
class _RuntimePromptContract:
    generation: str
    default_version: str
    supported_pairs: tuple[tuple[str, str, str], ...]

    def pair_for(self, version: str) -> tuple[str, str, str]:
        for pair in self.supported_pairs:
            if pair[0] == version:
                return pair
        raise AssertionError("Unsupported runtime prompt version in closed contract.")

    @property
    def default_pair(self) -> tuple[str, str, str]:
        return self.pair_for(self.default_version)


def _detect_runtime_prompt_contract() -> _RuntimePromptContract:
    """Identify the exact prompt contract from the imported runtime surface."""
    default_version = getattr(prompt_builder, "RUNTIME_PROMPT_VERSION", None)
    default_sha256 = getattr(prompt_builder, "RUNTIME_PROMPT_SHA256", None)
    legacy_symbol = getattr(prompt_builder, "RUNTIME_PROMPT_V1_7_VERSION", None)
    historical_symbol = getattr(prompt_builder, "RUNTIME_PROMPT_V1_8_VERSION", None)
    previous_symbol = getattr(prompt_builder, "RUNTIME_PROMPT_V1_9_VERSION", None)
    base_symbol = getattr(prompt_builder, "RUNTIME_PROMPT_V1_10_VERSION", None)
    accepted_symbol = getattr(prompt_builder, "RUNTIME_PROMPT_V1_11_VERSION", None)
    current_symbol = getattr(prompt_builder, "RUNTIME_PROMPT_V1_12_VERSION", None)
    trusted_prompts = getattr(prompt_builder, "TRUSTED_RUNTIME_PROMPTS", None)
    definition_type = getattr(prompt_builder, "TrustedRuntimePromptDefinition", None)

    if (
        legacy_symbol is None
        and historical_symbol is None
        and previous_symbol is None
        and base_symbol is None
        and accepted_symbol is None
        and current_symbol is None
        and trusted_prompts is None
        and definition_type is None
    ):
        if (
            default_version != _LEGACY_RUNTIME_PROMPT_VERSION
            or default_sha256 != _LEGACY_RUNTIME_PROMPT_SHA256
        ):
            raise AssertionError("Unsupported legacy runtime prompt capability surface.")
        return _RuntimePromptContract(
            generation="LEGACY_V1_7",
            default_version=_LEGACY_RUNTIME_PROMPT_VERSION,
            supported_pairs=(
                (
                    _LEGACY_RUNTIME_PROMPT_VERSION,
                    "amas_runtime_prompt_v1.7.md",
                    _LEGACY_RUNTIME_PROMPT_SHA256,
                ),
            ),
        )

    if (
        legacy_symbol != _LEGACY_RUNTIME_PROMPT_VERSION
        or historical_symbol != _HISTORICAL_RUNTIME_PROMPT_VERSION
        or previous_symbol != _PREVIOUS_RUNTIME_PROMPT_VERSION
        or base_symbol != _BASE_RUNTIME_PROMPT_VERSION
        or accepted_symbol != _ACCEPTED_RUNTIME_PROMPT_VERSION
        or current_symbol != _CURRENT_RUNTIME_PROMPT_VERSION
        or default_version != _CURRENT_RUNTIME_PROMPT_VERSION
        or default_sha256 != _EXPECTED_V1_12_SHA256
        or not isinstance(definition_type, type)
    ):
        raise AssertionError("Unsupported or mixed v1.12 runtime prompt capability surface.")
    try:
        definitions = dict(trusted_prompts)
    except (TypeError, ValueError):
        raise AssertionError("Runtime prompt mapping is not a closed mapping.") from None
    expected_versions = {
        _LEGACY_RUNTIME_PROMPT_VERSION,
        _HISTORICAL_RUNTIME_PROMPT_VERSION,
        _PREVIOUS_RUNTIME_PROMPT_VERSION,
        _BASE_RUNTIME_PROMPT_VERSION,
        _ACCEPTED_RUNTIME_PROMPT_VERSION,
        _CURRENT_RUNTIME_PROMPT_VERSION,
    }
    if set(definitions) != expected_versions:
        raise AssertionError("Bridge runtime prompt mapping has an unexpected version set.")
    expected_pairs = (
        (
            _LEGACY_RUNTIME_PROMPT_VERSION,
            "amas_runtime_prompt_v1.7.md",
            _LEGACY_RUNTIME_PROMPT_SHA256,
        ),
        (
            _HISTORICAL_RUNTIME_PROMPT_VERSION,
            "amas_runtime_prompt_v1.8.md",
            _EXPECTED_V1_8_SHA256,
        ),
        (
            _PREVIOUS_RUNTIME_PROMPT_VERSION,
            "amas_runtime_prompt_v1.9.md",
            _EXPECTED_V1_9_SHA256,
        ),
        (
            _BASE_RUNTIME_PROMPT_VERSION,
            "amas_runtime_prompt_v1.10.md",
            _EXPECTED_V1_10_SHA256,
        ),
        (
            _ACCEPTED_RUNTIME_PROMPT_VERSION,
            "amas_runtime_prompt_v1.11.md",
            _EXPECTED_V1_11_SHA256,
        ),
        (
            _CURRENT_RUNTIME_PROMPT_VERSION,
            "amas_runtime_prompt_v1.12.md",
            _EXPECTED_V1_12_SHA256,
        ),
    )
    expected_markers_by_version = {
        _LEGACY_RUNTIME_PROMPT_VERSION: _EXPECTED_V1_7_REQUIRED_MARKERS,
        _HISTORICAL_RUNTIME_PROMPT_VERSION: _EXPECTED_V1_8_REQUIRED_MARKERS,
        _PREVIOUS_RUNTIME_PROMPT_VERSION: _EXPECTED_V1_9_REQUIRED_MARKERS,
        _BASE_RUNTIME_PROMPT_VERSION: _EXPECTED_V1_10_REQUIRED_MARKERS,
        _ACCEPTED_RUNTIME_PROMPT_VERSION: _EXPECTED_V1_11_REQUIRED_MARKERS,
        _CURRENT_RUNTIME_PROMPT_VERSION: _EXPECTED_V1_12_REQUIRED_MARKERS,
    }
    for version, filename, sha256_value in expected_pairs:
        definition = definitions.get(version)
        if (
            not isinstance(definition, definition_type)
            or getattr(definition, "filename", None) != filename
            or getattr(definition, "sha256", None) != sha256_value
            or getattr(definition, "required_markers", None)
            != expected_markers_by_version[version]
        ):
            raise AssertionError("Runtime prompt definition has a noncanonical identity.")
    return _RuntimePromptContract(
        generation="V1_12",
        default_version=_CURRENT_RUNTIME_PROMPT_VERSION,
        supported_pairs=expected_pairs,
    )


def _environment() -> dict[str, str]:
    return {
        "DISCORD_TOKEN": "fake-discord-token",
        "DEEPSEEK_API_KEY": "fake-deepseek-key",
        "DASHSCOPE_API_KEY": "fake-qwen-key",
        "QWEN_BASE_URL": "https://qwen.example.invalid/v1",
        "BRAVE_SEARCH_API_KEY": "fake-brave-key",
    }


def _identity_responses() -> dict[str, str]:
    return {
        "protected_model_identity": "protected",
        "self_introduction": "introduction",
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


class StartupValidatorTests(unittest.IsolatedAsyncioTestCase):
    def test_gemini_key_is_required_only_when_external_text_research_is_enabled(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            settings = load_bot_settings(
                self._write_config(Path(temporary_directory))
            )

        self.assertNotIn("GEMINI_API_KEY", _required_environment_variables(settings))
        enabled = replace(
            settings,
            search=replace(settings.search, external_text_research_enabled=True),
        )
        self.assertIn("GEMINI_API_KEY", _required_environment_variables(enabled))

    async def test_valid_local_configuration_passes_without_constructing_a_provider(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = self._write_config(Path(temporary_directory))
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["updater"] = {
                "workspace_path": "data/retired-updater-workspace-does-not-exist",
                "malformed": "ignored legacy content",
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with patch("services.llm.deepseek.AsyncOpenAI") as client_factory:
                settings = await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()
            client_factory.assert_not_called()
            self.assertEqual(settings.providers.deepseek.model, "deepseek-v4-flash")

    async def test_startup_validates_the_closed_relationship_profile_asset_set(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = self._write_config(Path(temporary_directory))
            with patch(
                "services.startup.startup_validator.validate_relationship_profile_assets",
                wraps=validate_relationship_profile_assets,
            ) as validator:
                await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()
        validator.assert_called_once()

    async def test_disabled_openai_gpt_does_not_require_openai_key(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = self._write_config(Path(temporary_directory))
            environment = _environment()

            settings = await StartupValidator(
                config_path=config_path, environment=environment
            ).validate()

            self.assertFalse(settings.providers.openai_gpt.enabled)
            self.assertNotIn("OPENAI_API_KEY", environment)

    async def test_enabled_reverse_image_search_does_not_require_optional_google_key(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = self._write_config(Path(temporary_directory))
            environment = _environment()

            settings = await StartupValidator(
                config_path=config_path, environment=environment
            ).validate()

            image_research = settings.search.image_research
            assert image_research is not None
            self.assertTrue(image_research.reverse_image_search.enabled)
            self.assertNotIn("GOOGLE_CLOUD_VISION_API_KEY", environment)

    async def test_enabled_serpapi_lens_does_not_require_optional_serpapi_key(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = self._write_config(Path(temporary_directory))
            environment = _environment()

            settings = await StartupValidator(
                config_path=config_path, environment=environment
            ).validate()

            image_research = settings.search.image_research
            assert image_research is not None
            self.assertTrue(image_research.serpapi_lens.enabled)
            self.assertNotIn("SERPAPI_API_KEY", environment)
            self.assertTrue(image_research.diagnostic_trace.enabled)
            self.assertEqual(60, image_research.diagnostic_trace.retention_minutes)
            self.assertEqual(500, image_research.diagnostic_trace.max_records)

    async def test_enabled_serpapi_lens_still_starts_without_optional_serpapi_key(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            search = config["search"]
            assert isinstance(search, dict)
            image_research = search["image_research"]
            assert isinstance(image_research, dict)
            serpapi_lens = image_research["serpapi_lens"]
            assert isinstance(serpapi_lens, dict)
            serpapi_lens["enabled"] = True
            config_path.write_text(json.dumps(config), encoding="utf-8")

            settings = await StartupValidator(
                config_path=config_path, environment=_environment()
            ).validate()

            assert settings.search.image_research is not None
            self.assertTrue(settings.search.image_research.serpapi_lens.enabled)

    async def test_missing_deepseek_and_qwen_pricing_emits_safe_startup_warning(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = self._write_config(Path(temporary_directory))

            with self.assertLogs(
                "services.startup.startup_validator", level="WARNING"
            ) as logs:
                await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()

            rendered = "\n".join(logs.output)
            self.assertIn("providers=deepseek,qwen_text,qwen_vision", rendered)
            self.assertNotIn("fake-", rendered)

    async def test_schema_personality_and_required_environment_fail_safely(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            invalid = json.loads(config_path.read_text(encoding="utf-8"))
            invalid.pop("config_schema_version")
            config_path.write_text(json.dumps(invalid), encoding="utf-8")
            with self.assertRaises(StartupValidationError):
                await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()

    async def test_enabled_persona_requires_supported_runtime_prompt_version(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            prompt_path = directory / "amas.md"
            prompt_path.write_text("AMaS SYSTEM PROMPT v1.0\nvalid", encoding="utf-8")
            config["persona"] = {
                "enabled": True,
                "prompt_path": str(prompt_path),
                "prompt_version": "amas-system-v1.0",
                "creator_user_id": 999,
                "default_human_resonance": 50,
                "resonance_policy": _resonance_policy(),
                "resonance_signal_detection": {"enabled": False},
                "resonance_warning_state": {"enabled": False, "active_window_seconds": 86_400},
                "canonical_name": "AMaS",
                "nicknames": ["AMI", "AMa", "米米", "阿米"],
                "identity_responses": _identity_responses(),
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaisesRegex(
                StartupValidationError, "supported runtime prompt version"
            ):
                await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()

    async def test_enabled_warning_state_requires_enabled_persona_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            persona = config["persona"]
            assert isinstance(persona, dict)
            persona["enabled"] = True
            persona["resonance_warning_state"] = {
                "enabled": True,
                "active_window_seconds": 300,
            }
            persona["resonance_persistence"] = {"enabled": False}
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(
                StartupValidationError, "warning state requires resonance persistence"
            ):
                await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()

    async def test_runtime_persona_uses_only_the_versioned_asset(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            prompt_directory = directory / "prompts"
            prompt_directory.mkdir()
            contract = _detect_runtime_prompt_contract()
            version, filename, expected_sha256 = contract.default_pair
            runtime = prompt_directory / filename
            contents = (PROJECT_ROOT / "prompts" / filename).read_bytes()
            runtime.write_bytes(contents)
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["persona"] = {
                "enabled": True,
                "prompt_path": str(runtime),
                "prompt_version": version,
                "creator_user_id": 999,
                "default_human_resonance": 50,
                "resonance_policy": _resonance_policy(),
                "resonance_signal_detection": {"enabled": False},
                "resonance_warning_state": {"enabled": False, "active_window_seconds": 86_400},
                "canonical_name": "AMaS",
                "nicknames": ["AMI", "AMa", "米米", "阿米"],
                "identity_responses": _identity_responses(),
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertLogs(
                "services.startup.startup_validator", level="INFO"
            ) as logs:
                settings = await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()

            self.assertTrue(settings.persona.enabled)
            rendered = "\n".join(logs.output)
            self.assertIn(f"prompt_version={version}", rendered)
            self.assertIn(
                f"prompt_sha256_prefix={expected_sha256[:16]}", rendered
            )
            self.assertIn(
                f"prompt_version={CHARACTER_PROMPT_VERSION}", rendered
            )
            self.assertIn(
                f"prompt_sha256_prefix={CHARACTER_PROMPT_SHA256[:16]}", rendered
            )
            self.assertNotIn("AMaS RUNTIME SYSTEM PROMPT", rendered)
            self.assertNotIn("AMaS CHARACTER PERSONA", rendered)

            persona = config["persona"]
            assert isinstance(persona, dict)
            persona["prompt_version"] = "amas-runtime-v1.4"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(
                StartupValidationError, "supported runtime prompt version"
            ):
                await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()

            runtime.write_text(
                runtime.read_text(encoding="utf-8").replace("AMaS", "AMaX", 1),
                encoding="utf-8",
            )
            PromptBuilder._prompt_cache.pop(runtime.resolve(), None)
            with self.assertRaisesRegex(
                StartupValidationError, "supported runtime prompt version"
            ):
                await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()

            persona["prompt_version"] = version
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(
                StartupValidationError, "Personality configuration validation failed"
            ):
                await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()

    async def test_prompt_version_contract_accepts_all_authorized_versions(self) -> None:
        contract = _detect_runtime_prompt_contract()
        if contract.generation == "LEGACY_V1_7":
            self.assertEqual(
                contract.supported_pairs,
                (
                    (
                        _LEGACY_RUNTIME_PROMPT_VERSION,
                        "amas_runtime_prompt_v1.7.md",
                        _LEGACY_RUNTIME_PROMPT_SHA256,
                    ),
                ),
            )
            return

        RUNTIME_PROMPT_V1_7_VERSION = getattr(
            prompt_builder, "RUNTIME_PROMPT_V1_7_VERSION"
        )
        RUNTIME_PROMPT_V1_8_VERSION = getattr(
            prompt_builder, "RUNTIME_PROMPT_V1_8_VERSION"
        )
        RUNTIME_PROMPT_V1_9_VERSION = getattr(
            prompt_builder, "RUNTIME_PROMPT_V1_9_VERSION"
        )
        RUNTIME_PROMPT_V1_10_VERSION = getattr(
            prompt_builder, "RUNTIME_PROMPT_V1_10_VERSION"
        )
        RUNTIME_PROMPT_V1_11_VERSION = getattr(
            prompt_builder, "RUNTIME_PROMPT_V1_11_VERSION"
        )
        RUNTIME_PROMPT_V1_12_VERSION = getattr(
            prompt_builder, "RUNTIME_PROMPT_V1_12_VERSION"
        )
        RUNTIME_PROMPT_VERSION = getattr(prompt_builder, "RUNTIME_PROMPT_VERSION")
        TRUSTED_RUNTIME_PROMPTS = getattr(
            prompt_builder, "TRUSTED_RUNTIME_PROMPTS"
        )
        TrustedRuntimePromptDefinition = getattr(
            prompt_builder, "TrustedRuntimePromptDefinition"
        )
        self.assertEqual(
            set(TRUSTED_RUNTIME_PROMPTS),
            {
                RUNTIME_PROMPT_V1_7_VERSION,
                RUNTIME_PROMPT_V1_8_VERSION,
                RUNTIME_PROMPT_V1_9_VERSION,
                RUNTIME_PROMPT_V1_10_VERSION,
                RUNTIME_PROMPT_V1_11_VERSION,
                RUNTIME_PROMPT_V1_12_VERSION,
            },
        )
        self.assertEqual(RUNTIME_PROMPT_VERSION, RUNTIME_PROMPT_V1_12_VERSION)
        self.assertEqual(
            TRUSTED_RUNTIME_PROMPTS[RUNTIME_PROMPT_V1_7_VERSION].sha256,
            "f6c3cbdd19882929d764f2cb8bb17cb0c4036aa1926ad7a8dcce37525f09b7da",
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            prompt_directory = directory / "prompts"
            prompt_directory.mkdir()
            legacy = prompt_directory / "amas_runtime_prompt_v1.7.md"
            historical = prompt_directory / "amas_runtime_prompt_v1.8.md"
            previous = prompt_directory / "amas_runtime_prompt_v1.9.md"
            base = prompt_directory / "amas_runtime_prompt_v1.10.md"
            accepted = prompt_directory / "amas_runtime_prompt_v1.11.md"
            current = prompt_directory / "amas_runtime_prompt_v1.12.md"
            legacy_text = "legacy prompt marker"
            historical_text = "historical prompt marker"
            previous_text = "previous prompt marker"
            base_text = "base prompt marker"
            accepted_text = "accepted prompt marker"
            current_text = "current prompt marker"
            legacy.write_text(legacy_text, encoding="utf-8")
            historical.write_text(historical_text, encoding="utf-8")
            previous.write_text(previous_text, encoding="utf-8")
            base.write_text(base_text, encoding="utf-8")
            accepted.write_text(accepted_text, encoding="utf-8")
            current.write_text(current_text, encoding="utf-8")
            authorized_prompts = {
                RUNTIME_PROMPT_V1_7_VERSION: TrustedRuntimePromptDefinition(
                    filename=legacy.name,
                    sha256=sha256(legacy_text.encode("utf-8")).hexdigest(),
                    required_markers=("legacy prompt marker",),
                ),
                RUNTIME_PROMPT_V1_8_VERSION: TrustedRuntimePromptDefinition(
                    filename=historical.name,
                    sha256=sha256(historical_text.encode("utf-8")).hexdigest(),
                    required_markers=("historical prompt marker",),
                ),
                RUNTIME_PROMPT_V1_9_VERSION: TrustedRuntimePromptDefinition(
                    filename=previous.name,
                    sha256=sha256(previous_text.encode("utf-8")).hexdigest(),
                    required_markers=("previous prompt marker",),
                ),
                RUNTIME_PROMPT_V1_10_VERSION: TrustedRuntimePromptDefinition(
                    filename=base.name,
                    sha256=sha256(base_text.encode("utf-8")).hexdigest(),
                    required_markers=("base prompt marker",),
                ),
                RUNTIME_PROMPT_V1_11_VERSION: TrustedRuntimePromptDefinition(
                    filename=accepted.name,
                    sha256=sha256(accepted_text.encode("utf-8")).hexdigest(),
                    required_markers=("accepted prompt marker",),
                ),
                RUNTIME_PROMPT_VERSION: TrustedRuntimePromptDefinition(
                    filename=current.name,
                    sha256=sha256(current_text.encode("utf-8")).hexdigest(),
                    required_markers=("current prompt marker",),
                ),
            }
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))

            for version, path in (
                (RUNTIME_PROMPT_V1_7_VERSION, legacy),
                (RUNTIME_PROMPT_V1_8_VERSION, historical),
                (RUNTIME_PROMPT_V1_9_VERSION, previous),
                (RUNTIME_PROMPT_V1_10_VERSION, base),
                (RUNTIME_PROMPT_V1_11_VERSION, accepted),
                (RUNTIME_PROMPT_VERSION, current),
            ):
                with self.subTest(version=version):
                    config["persona"] = {
                        "enabled": True,
                        "prompt_path": str(path),
                        "prompt_version": version,
                        "creator_user_id": 999,
                        "default_human_resonance": 50,
                        "resonance_policy": _resonance_policy(),
                        "resonance_signal_detection": {"enabled": False},
                        "resonance_warning_state": {
                            "enabled": False,
                            "active_window_seconds": 86_400,
                        },
                        "canonical_name": "AMaS",
                        "nicknames": ["AMI", "AMa", "蝐喟掖"],
                        "identity_responses": _identity_responses(),
                    }
                    trigger = config["trigger"]
                    assert isinstance(trigger, dict)
                    persona = config["persona"]
                    assert isinstance(persona, dict)
                    trigger["names"] = [
                        persona["canonical_name"],
                        *persona["nicknames"],
                    ]
                    config_path.write_text(json.dumps(config), encoding="utf-8")
                    PromptBuilder._prompt_cache.pop(path.resolve(), None)
                    with patch(
                        "services.prompt_builder.TRUSTED_RUNTIME_PROMPTS",
                        authorized_prompts,
                    ):
                        settings = await StartupValidator(
                            config_path=config_path,
                            environment=_environment(),
                        ).validate()
                    self.assertEqual(settings.persona.prompt_version, version)

            authorized_pairs = (
                (RUNTIME_PROMPT_V1_7_VERSION, legacy),
                (RUNTIME_PROMPT_V1_8_VERSION, historical),
                (RUNTIME_PROMPT_V1_9_VERSION, previous),
                (RUNTIME_PROMPT_V1_10_VERSION, base),
                (RUNTIME_PROMPT_V1_11_VERSION, accepted),
                (RUNTIME_PROMPT_VERSION, current),
            )
            for version, path in authorized_pairs:
                for mismatched_version, _ in authorized_pairs:
                    if mismatched_version == version:
                        continue
                    with self.subTest(cross_pair=(path.name, mismatched_version)):
                        persona = config["persona"]
                        assert isinstance(persona, dict)
                        persona["prompt_path"] = str(path)
                        persona["prompt_version"] = mismatched_version
                        config_path.write_text(json.dumps(config), encoding="utf-8")
                        for prompt_path in (legacy, historical, previous, base, accepted, current):
                            PromptBuilder._prompt_cache.pop(prompt_path.resolve(), None)
                        with patch(
                            "services.prompt_builder.TRUSTED_RUNTIME_PROMPTS",
                            authorized_prompts,
                        ):
                            with self.assertRaisesRegex(
                                StartupValidationError,
                                "Personality configuration validation failed",
                            ):
                                await StartupValidator(
                                    config_path=config_path,
                                    environment=_environment(),
                                ).validate()

            persona = config["persona"]
            assert isinstance(persona, dict)
            persona["prompt_path"] = str(legacy)
            persona["prompt_version"] = RUNTIME_PROMPT_V1_7_VERSION
            legacy.write_text(legacy_text + " altered", encoding="utf-8")
            config_path.write_text(json.dumps(config), encoding="utf-8")
            PromptBuilder._prompt_cache.pop(legacy.resolve(), None)
            with patch(
                "services.prompt_builder.TRUSTED_RUNTIME_PROMPTS",
                authorized_prompts,
            ):
                with self.assertRaisesRegex(
                    StartupValidationError,
                    "Personality configuration validation failed",
                ):
                    await StartupValidator(
                        config_path=config_path,
                        environment=_environment(),
                    ).validate()

            persona["prompt_version"] = "amas-runtime-v10"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(
                StartupValidationError,
                "supported runtime prompt version",
            ):
                await StartupValidator(
                    config_path=config_path,
                    environment=_environment(),
                ).validate()

    async def test_runtime_prompt_detector_rejects_self_consistent_noncanonical_sha(
        self,
    ) -> None:
        contract = _detect_runtime_prompt_contract()
        if contract.generation == "LEGACY_V1_7":
            self.assertEqual(contract.default_pair[2], _LEGACY_RUNTIME_PROMPT_SHA256)
            return

        definitions = dict(getattr(prompt_builder, "TRUSTED_RUNTIME_PROMPTS"))
        definition = definitions[_CURRENT_RUNTIME_PROMPT_VERSION]
        fake_sha256 = "0" * 64
        definitions[_CURRENT_RUNTIME_PROMPT_VERSION] = replace(
            definition,
            sha256=fake_sha256,
        )
        with (
            patch.object(prompt_builder, "RUNTIME_PROMPT_SHA256", fake_sha256),
            patch.object(prompt_builder, "TRUSTED_RUNTIME_PROMPTS", definitions),
        ):
            with self.assertRaises(AssertionError):
                _detect_runtime_prompt_contract()

    async def test_runtime_prompt_detector_rejects_noncanonical_marker_tuples(
        self,
    ) -> None:
        contract = _detect_runtime_prompt_contract()
        if contract.generation == "LEGACY_V1_7":
            self.assertEqual(contract.default_pair[2], _LEGACY_RUNTIME_PROMPT_SHA256)
            return

        original_definitions = dict(getattr(prompt_builder, "TRUSTED_RUNTIME_PROMPTS"))
        definition = original_definitions[_CURRENT_RUNTIME_PROMPT_VERSION]
        invalid_marker_tuples = (
            ("still non-empty but wrong",),
            _EXPECTED_V1_12_REQUIRED_MARKERS + ("unexpected marker",),
            tuple(reversed(_EXPECTED_V1_12_REQUIRED_MARKERS)),
        )
        for markers in invalid_marker_tuples:
            with self.subTest(markers=markers):
                definitions = dict(original_definitions)
                definitions[_CURRENT_RUNTIME_PROMPT_VERSION] = replace(
                    definition,
                    required_markers=markers,
                )
                with patch.object(
                    prompt_builder,
                    "TRUSTED_RUNTIME_PROMPTS",
                    definitions,
                ):
                    with self.assertRaises(AssertionError):
                        _detect_runtime_prompt_contract()

    async def test_runtime_persona_missing_required_marker_fails_startup(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            prompt_directory = directory / "prompts"
            prompt_directory.mkdir()
            contract = _detect_runtime_prompt_contract()
            version, filename, _ = contract.default_pair
            runtime = prompt_directory / filename
            incomplete = (
                f"# AMaS RUNTIME SYSTEM PROMPT "
                f"{version.removeprefix('amas-runtime-')}\n你是 AMaS"
            )
            runtime.write_text(incomplete, encoding="utf-8")
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["persona"] = {
                "enabled": True,
                "prompt_path": str(runtime),
                "prompt_version": version,
                "creator_user_id": 999,
                "default_human_resonance": 50,
                "resonance_policy": _resonance_policy(),
                "resonance_signal_detection": {"enabled": False},
                "resonance_warning_state": {"enabled": False, "active_window_seconds": 86_400},
                "canonical_name": "AMaS",
                "nicknames": ["AMI", "AMa", "米米", "阿米"],
                "identity_responses": _identity_responses(),
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaisesRegex(
                StartupValidationError, "Personality configuration validation failed"
            ):
                await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()

    def test_runtime_prompt_canonical_hash_is_newline_style_invariant(self) -> None:
        lf_text = "# runtime\nline one\nline two\n"
        crlf_text = lf_text.replace("\n", "\r\n")

        lf_canonical = PromptBuilder._canonicalize_prompt_text(lf_text)
        crlf_canonical = PromptBuilder._canonicalize_prompt_text(crlf_text)

        self.assertEqual(lf_canonical, crlf_canonical)
        self.assertEqual(
            sha256(lf_canonical.encode("utf-8")).hexdigest(),
            sha256(crlf_canonical.encode("utf-8")).hexdigest(),
        )

    async def test_versioned_runtime_asset_missing_fails_fast(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["persona"] = {
                "enabled": True,
                "prompt_path": str(directory / "missing-runtime-v1.6.md"),
                "prompt_version": _detect_runtime_prompt_contract().default_version,
                "creator_user_id": 999,
                "default_human_resonance": 50,
                "resonance_policy": _resonance_policy(),
                "resonance_signal_detection": {"enabled": False},
                "resonance_warning_state": {"enabled": False, "active_window_seconds": 86_400},
                "canonical_name": "AMaS",
                "nicknames": ["AMI", "AMa", "米米", "阿米"],
                "identity_responses": _identity_responses(),
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaisesRegex(
                StartupValidationError, "Personality configuration validation failed"
            ):
                await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()

    async def test_enabled_persona_static_prompt_budget_fails_before_provider_startup(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            prompt_directory = directory / "prompts"
            prompt_directory.mkdir()
            contract = _detect_runtime_prompt_contract()
            version, filename, _ = contract.default_pair
            runtime_path = prompt_directory / filename
            runtime_contents = (
                PROJECT_ROOT / "prompts" / filename
            ).read_bytes()
            runtime_path.write_bytes(runtime_contents)
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["persona"] = {
                "enabled": True,
                "prompt_path": str(runtime_path),
                "prompt_version": version,
                "creator_user_id": 999,
                "default_human_resonance": 50,
                "resonance_policy": _resonance_policy(),
                "resonance_signal_detection": {"enabled": False},
                "resonance_warning_state": {"enabled": False, "active_window_seconds": 86_400},
                "canonical_name": "AMaS",
                "nicknames": ["AMI", "AMa", "米米", "阿米"],
                "identity_responses": _identity_responses(),
            }
            context = config["context"]
            assert isinstance(context, dict)
            context["max_prompt_tokens"] = 100
            context["reserved_output_tokens"] = 10
            context["summary_trigger_tokens"] = 50
            context["summary_target_tokens"] = 10
            config_path.write_text(json.dumps(config), encoding="utf-8")

            settings = load_bot_settings(config_path)
            with self.assertRaises(PersonaPromptBudgetError):
                PromptBuilder(persona_settings=settings.persona).validate_static_prompt_budget(
                    settings.context,
                    ConservativeTokenEstimator(),
                )
            with self.assertRaises(StartupValidationError) as raised:
                await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()
            self.assertIsInstance(raised.exception.__cause__, PersonaPromptBudgetError)

            config_path = self._write_config(directory)
            missing_key_environment = _environment()
            missing_key_environment.pop("DEEPSEEK_API_KEY")
            with self.assertRaisesRegex(
                StartupValidationError, "DEEPSEEK_API_KEY"
            ) as context:
                await StartupValidator(
                    config_path=config_path,
                    environment=missing_key_environment,
                ).validate()
            self.assertNotIn("fake", str(context.exception))

    async def test_enabled_openai_gpt_requires_openai_key(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            # The production default is disabled and therefore needs no OpenAI key.
            await StartupValidator(config_path=config_path, environment=_environment()).validate()
            config = json.loads(config_path.read_text(encoding="utf-8"))
            providers = config["providers"]
            assert isinstance(providers, dict)
            openai_gpt = providers["openai_gpt"]
            assert isinstance(openai_gpt, dict)
            openai_gpt["enabled"] = True
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(StartupValidationError, "OPENAI_API_KEY") as context:
                await StartupValidator(config_path=config_path, environment=_environment()).validate()
            self.assertNotIn("fake", str(context.exception))

    async def test_qwen_text_vision_and_character_share_the_existing_qwen_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = self._write_config(Path(temporary_directory))
            settings = await StartupValidator(
                config_path=config_path, environment=_environment()
            ).validate()
            self.assertIsNotNone(settings.providers.qwen_text)
            self.assertTrue(settings.providers.qwen_character.enabled)
            self.assertEqual(settings.providers.qwen_character.temperature, 0.70)

            config = json.loads(config_path.read_text(encoding="utf-8"))
            providers = config["providers"]
            assert isinstance(providers, dict)
            character = providers["qwen_character"]
            assert isinstance(character, dict)
            character["enabled"] = True
            config_path.write_text(json.dumps(config), encoding="utf-8")
            enabled_settings = await StartupValidator(
                config_path=config_path, environment=_environment()
            ).validate()
            self.assertTrue(enabled_settings.providers.qwen_character.enabled)
            self.assertEqual(
                enabled_settings.providers.qwen_character.temperature, 0.70
            )

            for secret_name in ("DASHSCOPE_API_KEY", "QWEN_BASE_URL"):
                with self.subTest(secret_name=secret_name):
                    environment = _environment()
                    environment.pop(secret_name)
                    with self.assertRaisesRegex(
                        StartupValidationError, secret_name
                    ):
                        await StartupValidator(
                            config_path=config_path, environment=environment
                        ).validate()

    async def test_enabled_openai_gpt_accepts_a_configured_openai_key(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            providers = config["providers"]
            assert isinstance(providers, dict)
            openai_gpt = providers["openai_gpt"]
            assert isinstance(openai_gpt, dict)
            openai_gpt["enabled"] = True
            config_path.write_text(json.dumps(config), encoding="utf-8")
            environment = _environment()
            # This is an isolated validation sentinel; no provider is created.
            environment["OPENAI_API_KEY"] = "test-validation-key"

            settings = await StartupValidator(
                config_path=config_path, environment=environment
            ).validate()

            self.assertTrue(settings.providers.openai_gpt.enabled)

    async def test_openai_pricing_does_not_require_key_when_provider_is_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            usage = config["usage"]
            assert isinstance(usage, dict)
            pricing = usage["pricing"]
            assert isinstance(pricing, dict)
            self.assertIn("openai_gpt", pricing)

            settings = await StartupValidator(
                config_path=config_path, environment=_environment()
            ).validate()

            self.assertFalse(settings.providers.openai_gpt.enabled)

    async def test_gpt_premium_settings_do_not_require_key_when_provider_is_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            gpt_premium = config["gpt_premium"]
            assert isinstance(gpt_premium, dict)
            gpt_premium["cooldown_hours"] = 24
            config_path.write_text(json.dumps(config), encoding="utf-8")

            settings = await StartupValidator(
                config_path=config_path, environment=_environment()
            ).validate()

            self.assertFalse(settings.providers.openai_gpt.enabled)

    async def test_routing_to_disabled_openai_gpt_is_configuration_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = self._write_config(Path(temporary_directory))
            parsed_settings = load_bot_settings(config_path)
            conflicting_settings = replace(
                parsed_settings,
                routing=RoutingSettings(
                    text_provider="openai_gpt", image_provider="qwen_vision"
                ),
            )
            with patch(
                "services.startup.startup_validator.load_bot_settings",
                return_value=conflicting_settings,
            ):
                with self.assertRaisesRegex(
                    StartupValidationError,
                    "Configuration conflict: routing selects openai_gpt",
                ):
                    await StartupValidator(
                        config_path=config_path, environment=_environment()
                    ).validate()

    async def test_missing_personality_and_unusable_database_path_fail(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            with self.assertRaisesRegex(StartupValidationError, "Personality"):
                await StartupValidator(
                    config_path=config_path,
                    personality_path=directory / "missing.md",
                    environment=_environment(),
                ).validate()

            config = json.loads(config_path.read_text(encoding="utf-8"))
            usage = config["usage"]
            assert isinstance(usage, dict)
            usage["database_path"] = str(directory)
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaises(StartupValidationError):
                await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()

    async def test_enabled_memory_is_locally_initialized_and_checked(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            memory = config["memory"]
            assert isinstance(memory, dict)
            persistence = memory["persistence"]
            assert isinstance(persistence, dict)
            persistence["enabled"] = True
            persistence["database_path"] = str(directory / "memory.sqlite3")
            config_path.write_text(json.dumps(config), encoding="utf-8")

            settings = await StartupValidator(
                config_path=config_path, environment=_environment()
            ).validate()

            self.assertTrue(settings.memory.persistence.database_path.is_file())

    async def test_enabled_persona_resonance_persistence_is_migrated_before_startup(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            persona = config["persona"]
            assert isinstance(persona, dict)
            persona["enabled"] = True
            persistence = persona["resonance_persistence"]
            assert isinstance(persistence, dict)
            persistence["database_path"] = str(directory / "persona.sqlite3")
            config_path.write_text(json.dumps(config), encoding="utf-8")

            settings = await StartupValidator(
                config_path=config_path, environment=_environment()
            ).validate()

            assert settings.persona.resonance_persistence.database_path is not None
            self.assertTrue(settings.persona.resonance_persistence.database_path.is_file())

    async def test_enabled_relationship_observer_requires_enabled_supported_policy_mode(self) -> None:
        invalid_policies = (
            (False, "dry_run"),
            (True, "disabled"),
        )
        for policy_enabled, policy_mode in invalid_policies:
            with self.subTest(policy_enabled=policy_enabled, policy_mode=policy_mode):
                with tempfile.TemporaryDirectory() as temporary_directory:
                    directory = Path(temporary_directory)
                    config_path = self._write_config(directory)
                    config = json.loads(config_path.read_text(encoding="utf-8"))
                    self._enable_relationship_observer(config, directory)
                    persona = config["persona"]
                    assert isinstance(persona, dict)
                    policy = persona["resonance_policy"]
                    assert isinstance(policy, dict)
                    policy["enabled"] = policy_enabled
                    policy["mode"] = policy_mode
                    config_path.write_text(json.dumps(config), encoding="utf-8")

                    with self.assertRaisesRegex(
                        StartupValidationError,
                        "relationship observer requires an enabled dry-run or apply resonance policy",
                    ):
                        await StartupValidator(
                            config_path=config_path, environment=_environment()
                        ).validate()

    async def test_enabled_interpersonal_shadow_requires_persona_but_not_policy_or_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            persona = config["persona"]
            assert isinstance(persona, dict)
            persona["resonance_interpersonal_shadow"] = {"enabled": True}
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaisesRegex(
                StartupValidationError, "interpersonal shadow requires an enabled persona"
            ):
                await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()

    async def test_enabled_relationship_behavior_v2_requires_enabled_persona(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            persona = config["persona"]
            assert isinstance(persona, dict)
            persona["relationship_behavior_v2"] = {"enabled": True}
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaisesRegex(
                StartupValidationError,
                "relationship behavior V2 requires an enabled persona",
            ):
                await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()

    async def test_enabled_interpersonal_mutation_requires_persistence_and_apply_policy(self) -> None:
        for field_name, field_value, expected_message in (
            ("persistence", False, "interpersonal mutation requires resonance persistence"),
            ("policy_mode", "dry_run", "interpersonal mutation requires an enabled apply resonance policy"),
        ):
            with self.subTest(field_name=field_name):
                with tempfile.TemporaryDirectory() as temporary_directory:
                    directory = Path(temporary_directory)
                    config_path = self._write_config(directory)
                    config = json.loads(config_path.read_text(encoding="utf-8"))
                    self._enable_interpersonal_mutation(config, directory)
                    persona = config["persona"]
                    assert isinstance(persona, dict)
                    if field_name == "persistence":
                        persistence = persona["resonance_persistence"]
                        assert isinstance(persistence, dict)
                        persistence["enabled"] = field_value
                    else:
                        policy = persona["resonance_policy"]
                        assert isinstance(policy, dict)
                        policy["mode"] = field_value
                    config_path.write_text(json.dumps(config), encoding="utf-8")

                    with self.assertRaisesRegex(StartupValidationError, expected_message):
                        await StartupValidator(
                            config_path=config_path, environment=_environment()
                        ).validate()

    async def test_enabled_relationship_observer_requires_persona_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            persona = config["persona"]
            assert isinstance(persona, dict)
            persona["resonance_relationship_evaluation"] = {
                "enabled": True,
                "minimum_new_exchanges": 4,
                "minimum_interval_seconds": 21_600,
                "window_max_exchanges": 8,
                "confidence_threshold": 0.90,
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(
                StartupValidationError, "relationship evaluation requires an enabled persona"
            ):
                await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()

        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            self._enable_relationship_observer(config, directory)
            persona = config["persona"]
            assert isinstance(persona, dict)
            persistence = persona["resonance_persistence"]
            assert isinstance(persistence, dict)
            persistence["enabled"] = False
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(
                StartupValidationError, "relationship evaluation requires resonance persistence"
            ):
                await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()

    async def test_enabled_relationship_observer_accepts_supported_policy_modes(self) -> None:
        for policy_mode in ("dry_run", "apply"):
            with self.subTest(policy_mode=policy_mode):
                with tempfile.TemporaryDirectory() as temporary_directory:
                    directory = Path(temporary_directory)
                    config_path = self._write_config(directory)
                    config = json.loads(config_path.read_text(encoding="utf-8"))
                    self._enable_relationship_observer(config, directory)
                    persona = config["persona"]
                    assert isinstance(persona, dict)
                    policy = persona["resonance_policy"]
                    assert isinstance(policy, dict)
                    policy["mode"] = policy_mode
                    config_path.write_text(json.dumps(config), encoding="utf-8")

                    settings = await StartupValidator(
                        config_path=config_path, environment=_environment()
                    ).validate()

                    self.assertTrue(settings.persona.resonance_relationship_evaluation.enabled)
                    self.assertTrue(settings.persona.resonance_policy.enabled)
                    self.assertEqual(settings.persona.resonance_policy.mode, policy_mode)
                    self.assertFalse(settings.persona.resonance_signal_detection.enabled)
                    self.assertFalse(settings.persona.resonance_warning_state.enabled)

    @unittest.skip("requires private production config withheld from public snapshot")
    async def test_production_config_apply_passes_startup(self) -> None:
        production_config = json.loads(
            (PROJECT_ROOT / "config" / "bot_config.json").read_text(encoding="utf-8")
        )
        config = json.loads(json.dumps(production_config))
        persona = config["persona"]
        assert isinstance(persona, dict)
        policy = persona["resonance_policy"]
        assert isinstance(policy, dict)
        self.assertEqual(policy["mode"], "apply")

        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "bot_config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with (
                patch(
                    "services.startup.startup_validator.FileMaintenanceStateRepository"
                ) as maintenance_repository_factory,
                patch(
                    "services.startup.startup_validator.SQLiteUsageRepository"
                ) as usage_repository_factory,
                patch(
                    "services.startup.startup_validator.SQLiteMemoryRepository"
                ) as memory_repository_factory,
                patch(
                    "services.startup.startup_validator.SQLiteResonanceRepository"
                ) as resonance_repository_factory,
            ):
                maintenance_repository_factory.return_value.load.return_value = SimpleNamespace(
                    active=False, revision=0
                )
                for repository_factory in (
                    usage_repository_factory,
                    memory_repository_factory,
                ):
                    repository = repository_factory.return_value
                    repository.initialize = AsyncMock()
                    repository.schema_version = AsyncMock()
                    repository.aclose = AsyncMock()
                memory_repository_factory.return_value.quick_check = AsyncMock(
                    return_value="ok"
                )
                resonance_repository_factory.return_value.initialize.return_value = None
                resonance_repository_factory.return_value.schema_version.return_value = 4
                resonance_repository_factory.return_value.close.return_value = None

                loaded_settings = load_bot_settings(config_path)
                startup_settings = await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()

        self.assertEqual(loaded_settings.persona.resonance_policy.mode, "apply")
        self.assertEqual(startup_settings.persona.resonance_policy.mode, "apply")
        self.assertFalse(hasattr(startup_settings, "updater"))

    async def test_unusable_persona_resonance_database_blocks_startup(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            persona = config["persona"]
            assert isinstance(persona, dict)
            persona["enabled"] = True
            persistence = persona["resonance_persistence"]
            assert isinstance(persistence, dict)
            persistence["database_path"] = str(directory)
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaises(StartupValidationError):
                await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()

    async def test_disabled_persona_resonance_persistence_does_not_create_a_database(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            persona = config["persona"]
            assert isinstance(persona, dict)
            persona["enabled"] = True
            persistence = persona["resonance_persistence"]
            assert isinstance(persistence, dict)
            expected_database_path = directory / "disabled-persona.sqlite3"
            persistence["enabled"] = False
            persistence["database_path"] = str(expected_database_path)
            config_path.write_text(json.dumps(config), encoding="utf-8")

            settings = await StartupValidator(
                config_path=config_path, environment=_environment()
            ).validate()

            self.assertFalse(settings.persona.resonance_persistence.enabled)
            self.assertFalse(expected_database_path.exists())

    async def test_enabled_signal_detection_requires_enabled_persona_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            persona = config["persona"]
            assert isinstance(persona, dict)
            persona["enabled"] = True
            persistence = persona["resonance_persistence"]
            assert isinstance(persistence, dict)
            persistence["enabled"] = False
            persona["resonance_signal_detection"] = {"enabled": True}
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaisesRegex(
                StartupValidationError, "requires resonance persistence"
            ):
                await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()

    async def test_detection_enabled_with_disabled_persona_fails_fast(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            persona = config["persona"]
            assert isinstance(persona, dict)
            persona["resonance_signal_detection"] = {"enabled": True}
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaisesRegex(
                StartupValidationError, "requires an enabled persona"
            ):
                await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()

    async def test_detection_enabled_with_disabled_warning_state_fails_fast(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self._write_config(directory)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            persona = config["persona"]
            assert isinstance(persona, dict)
            persona["enabled"] = True
            persistence = persona["resonance_persistence"]
            assert isinstance(persistence, dict)
            persistence["enabled"] = True
            persistence["database_path"] = str(directory / "persona.sqlite3")
            persona["resonance_signal_detection"] = {"enabled": True}
            persona["resonance_warning_state"] = {
                "enabled": False,
                "active_window_seconds": 86_400,
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaisesRegex(
                StartupValidationError, "requires warning state"
            ):
                await StartupValidator(
                    config_path=config_path, environment=_environment()
                ).validate()

    @staticmethod
    def _enable_relationship_observer(config: dict[str, object], directory: Path) -> None:
        persona = config["persona"]
        assert isinstance(persona, dict)
        persona["enabled"] = True
        persistence = persona["resonance_persistence"]
        assert isinstance(persistence, dict)
        persistence["enabled"] = True
        persistence["database_path"] = str(directory / "persona.sqlite3")
        policy = persona["resonance_policy"]
        assert isinstance(policy, dict)
        policy["enabled"] = True
        policy["mode"] = "dry_run"
        persona["resonance_relationship_evaluation"] = {
            "enabled": True,
            "minimum_new_exchanges": 4,
            "minimum_interval_seconds": 21_600,
            "window_max_exchanges": 8,
            "confidence_threshold": 0.90,
        }

    @staticmethod
    def _enable_interpersonal_mutation(config: dict[str, object], directory: Path) -> None:
        persona = config["persona"]
        assert isinstance(persona, dict)
        persona["enabled"] = True
        persistence = persona["resonance_persistence"]
        assert isinstance(persistence, dict)
        persistence["enabled"] = True
        persistence["database_path"] = str(directory / "persona.sqlite3")
        policy = persona["resonance_policy"]
        assert isinstance(policy, dict)
        policy["enabled"] = True
        policy["mode"] = "apply"
        persona["resonance_interpersonal_shadow"] = {"enabled": True}
        persona["resonance_interpersonal_mutation"] = {"enabled": True}

    @staticmethod
    def _write_config(directory: Path) -> Path:
        public_example = json.loads(
            (PROJECT_ROOT / "config" / "bot_config.example.json").read_text(
                encoding="utf-8"
            )
        )
        example_persona = public_example["persona"]
        assert isinstance(example_persona, dict)
        prompt_version, prompt_filename, _ = _detect_runtime_prompt_contract().default_pair
        persona = dict(example_persona)
        persona.update(
            {
                "enabled": False,
                "prompt_path": str(PROJECT_ROOT / "prompts" / prompt_filename),
                "prompt_version": prompt_version,
                "creator_user_id": 1,
                "default_human_resonance": 50,
                "canonical_name": "AMaS",
                "nicknames": ["AMI", "AMa", "米米", "阿米"],
                "identity_responses": _identity_responses(),
                "resonance_persistence": {
                    "enabled": True,
                    "database_path": str(directory / "persona.sqlite3"),
                },
                "resonance_policy": _resonance_policy(),
                "resonance_signal_detection": {"enabled": False},
                "resonance_warning_state": {
                    "enabled": False,
                    "active_window_seconds": 86_400,
                },
                "resonance_relationship_evaluation": {
                    "enabled": False,
                    "minimum_new_exchanges": 4,
                    "minimum_interval_seconds": 21_600,
                    "window_max_exchanges": 8,
                    "confidence_threshold": 0.90,
                },
                "resonance_interpersonal_shadow": {"enabled": False},
                "resonance_interpersonal_mutation": {"enabled": False},
                "relationship_behavior_v2": {"enabled": False},
            }
        )
        config = valid_config()
        config["persona"] = persona
        trigger = config["trigger"]
        assert isinstance(trigger, dict)
        trigger["names"] = [persona["canonical_name"], *persona["nicknames"]]
        providers = config["providers"]
        assert isinstance(providers, dict)
        providers["qwen_text"] = {
            "model": "qwen3.7-flash",
            "timeout_seconds": 45,
            "max_retries": 0,
            "enable_thinking": False,
            "max_output_tokens": 1200,
        }
        providers["qwen_character"] = {
            "enabled": True,
            "model": "qwen-plus-character",
            "temperature": 0.70,
            "timeout_seconds": 45,
            "max_retries": 0,
            "max_output_tokens": 1200,
        }
        search = config["search"]
        assert isinstance(search, dict)
        search["image_research"] = {
            "enabled": True,
            "backend": "serpapi_lens",
            "trigger": {
                "force_on_explicit_new_entity_language": True,
                "force_on_verification_language": True,
                "force_on_current_product_questions": True,
                "force_on_news_screenshot_questions": True,
                "force_on_software_ui_identification": True,
                "force_on_model_or_version_identification": True,
                "allow_visible_only_questions_without_search": True,
            },
            "visual_extraction": {
                "max_output_tokens": 256,
                "timeout_seconds": 10,
                "max_retries": 0,
                "max_visible_text_items": 4,
                "max_object_clues": 4,
                "max_distinctive_features": 4,
                "max_candidate_hints": 4,
                "minimum_searchable_confidence": 0.50,
                "minimum_direct_text_confidence": 0.75,
            },
            "entity_resolution": {
                "enabled": False,
                "max_candidates": 3,
                "max_queries_per_candidate": 2,
                "minimum_candidate_score": 0.50,
                "minimum_confirmed_score": 0.75,
                "minimum_score_margin": 0.10,
                "require_page_evidence_for_confirmation": True,
                "require_multiple_sources_for_recent_entities": True,
            },
            "final_answer": {
                "max_sources": 3,
                "max_passages": 3,
                "require_visual_evidence_section": True,
                "require_external_evidence_section": True,
                "show_uncertainty_when_unresolved": True,
            },
            "reverse_image_search": {
                "enabled": True,
                "provider": "google_cloud_vision",
                "api_key_env": "GOOGLE_CLOUD_VISION_API_KEY",
                "max_results": 5,
                "daily_user_limit": 10,
                "daily_global_limit": 100,
                "fallback_on_insufficient_text_search": True,
                "timeout_seconds": 15,
                "max_retries": 0,
                "privacy_notice_enabled": True,
            },
            "serpapi_lens": {
                "enabled": True,
                "api_key_env": "SERPAPI_API_KEY",
                "search_type": "all",
                "country": "TW",
                "auto_crop": True,
                "safe": "active",
                "max_visual_matches": 10,
                "max_related_content": 3,
                "max_results_per_domain": 2,
                "timeout_seconds": 20,
                "max_retries": 0,
                "daily_user_limit": 20,
                "daily_global_limit": 100,
                "consensus": {
                    "winner_score_margin_ratio": 0.30,
                    "minimum_supporting_results": 3,
                    "minimum_supporting_domains": 2,
                    "required_top_position": 5,
                    "maximum_results_per_domain": 2,
                },
            },
            "diagnostic_trace": {
                "enabled": True,
                "owner_lookup_enabled": True,
                "retention_minutes": 60,
                "max_records": 500,
            },
        }
        persona = config["persona"]
        assert isinstance(persona, dict)
        persona["enabled"] = False
        relationship_evaluation = persona["resonance_relationship_evaluation"]
        assert isinstance(relationship_evaluation, dict)
        relationship_evaluation["enabled"] = False
        usage = config["usage"]
        assert isinstance(usage, dict)
        usage["database_path"] = str(directory / "usage.sqlite3")
        memory = config["memory"]
        assert isinstance(memory, dict)
        persistence = memory["persistence"]
        assert isinstance(persistence, dict)
        persistence["database_path"] = str(directory / "memory.sqlite3")
        path = directory / "bot_config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return path


@unittest.skipIf(
    validate_config is None,
    "requires private production validation script withheld from public snapshot",
)

class ValidateConfigCliTests(unittest.IsolatedAsyncioTestCase):
    async def test_cli_returns_zero_or_nonzero_without_printing_secrets(self) -> None:
        validator = AsyncMock()
        validator.validate.return_value = object()
        with patch("scripts.validate_config.StartupValidator", return_value=validator):
            self.assertEqual(await validate_config.run(), 0)

        validator.validate.side_effect = StartupValidationError(
            "Required environment variable is missing: DEEPSEEK_API_KEY."
        )
        with patch("scripts.validate_config.StartupValidator", return_value=validator):
            self.assertEqual(await validate_config.run(), 1)
