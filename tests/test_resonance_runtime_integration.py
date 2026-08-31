"""Trusted runtime-context integration tests for guild-scoped resonance."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
import sqlite3
import tempfile
import unittest

from services.config_loader import (
    AdminSettings,
    PersonaSettings,
    ResonancePersistenceSettings,
    ResonanceWarningStateSettings,
)
from services.context_manager import ConversationKey
from services.context_scope import ContextScope
from services.persona.resonance_models import ResonanceProfile
from services.persona.resonance_models import ResonanceAdminReasonCode
from services.persona.resonance_admin_service import ResonanceAdminService
from services.persona.resonance_lifecycle import (
    create_resonance_repository,
    create_resonance_warning_state_service,
)
from services.persona.runtime_context import (
    IdentityResponseMode,
    IdentityType,
    ResonanceTier,
    ResonanceUnavailableError,
    TrustedRuntimeContextResolver,
    serialize_trusted_runtime_context,
)
from services.persona.sqlite_resonance_repository import SQLiteResonanceRepository
from services.persona.sqlite_resonance_repository import ResonanceRepositoryError


@dataclass
class _CountingRepository:
    value: int = 50
    calls: int = 0
    fail: bool = False

    def get_or_create_human_profile(
        self, guild_id: str, user_id: str, default_value: int
    ) -> ResonanceProfile:
        self.calls += 1
        if self.fail:
            raise RuntimeError("simulated repository failure")
        now = datetime(2026, 8, 5, tzinfo=UTC)
        return ResonanceProfile(
            guild_id=guild_id,
            user_id=user_id,
            identity_type=IdentityType.HUMAN,
            resonance_value=self.value,
            revision=1,
            created_at_utc=now,
            updated_at_utc=now,
        )


class ResonanceRuntimeIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self._temporary_directory.name) / "persona.sqlite3"
        self.repository = SQLiteResonanceRepository(self.database_path)
        self.repository.initialize()
        self.admin = AdminSettings(frozenset(), frozenset())

    def tearDown(self) -> None:
        self.repository.close()
        self._temporary_directory.cleanup()

    def _persona(self, *, persistence_enabled: bool = True) -> PersonaSettings:
        return PersonaSettings(
            enabled=True,
            prompt_path=Path("unused-runtime-prompt.md"),
            prompt_version="amas-runtime-test",
            creator_user_id=999,
            default_human_resonance=50,
            resonance_persistence=ResonancePersistenceSettings(
                enabled=persistence_enabled,
                database_path=self.database_path if persistence_enabled else None,
            ),
        )

    @staticmethod
    def _guild_key(guild_id: int = 1) -> ConversationKey:
        return ConversationKey(guild_id, 2, None, ContextScope.CHANNEL)

    def test_creator_bypasses_repository_and_is_always_origin(self) -> None:
        failing = _CountingRepository(fail=True)
        resolver = TrustedRuntimeContextResolver(
            persona=self._persona(), admin=self.admin, resonance_repository=failing
        )
        context = resolver.resolve(user_id=999, conversation_key=self._guild_key())
        self.assertEqual(
            (context.identity, context.resonance, context.resonance_tier),
            (IdentityType.CREATOR, 100, ResonanceTier.ORIGIN),
        )
        self.assertEqual(failing.calls, 0)
        self.assertEqual(self.repository.get_profile("1", "999"), None)

    def test_guild_human_initializes_default_and_uses_existing_values(self) -> None:
        resolver = TrustedRuntimeContextResolver(
            persona=self._persona(), admin=self.admin, resonance_repository=self.repository
        )
        initial = resolver.resolve(user_id=10, conversation_key=self._guild_key())
        self.assertEqual((initial.resonance, initial.resonance_tier), (50, ResonanceTier.OBSERVATION))

        self.repository.get_or_create_human_profile("2", "10", 68)
        dawn = resolver.resolve(user_id=10, conversation_key=self._guild_key(2))
        self.assertEqual((dawn.resonance, dawn.resonance_tier), (68, ResonanceTier.DAWN))

        self.repository.get_or_create_human_profile("3", "10", 80)
        full = resolver.resolve(user_id=10, conversation_key=self._guild_key(3))
        self.assertEqual((full.resonance, full.resonance_tier), (80, ResonanceTier.FULL_RESONANCE))

    def test_profiles_are_not_shared_between_guilds(self) -> None:
        self.repository.get_or_create_human_profile("1", "10", 68)
        resolver = TrustedRuntimeContextResolver(
            persona=self._persona(), admin=self.admin, resonance_repository=self.repository
        )
        first = resolver.resolve(user_id=10, conversation_key=self._guild_key(1))
        second = resolver.resolve(user_id=10, conversation_key=self._guild_key(2))
        self.assertEqual(first.resonance, 68)
        self.assertEqual(second.resonance, 50)

    def test_disabled_persistence_and_dm_do_not_call_repository(self) -> None:
        counting = _CountingRepository(value=68)
        disabled = TrustedRuntimeContextResolver(
            persona=self._persona(persistence_enabled=False),
            admin=self.admin,
            resonance_repository=counting,
        )
        self.assertEqual(disabled.resolve(user_id=10, conversation_key=self._guild_key()).resonance, 50)
        self.assertEqual(counting.calls, 0)

        enabled = TrustedRuntimeContextResolver(
            persona=self._persona(), admin=self.admin, resonance_repository=counting
        )
        dm_key = ConversationKey(None, 2, None, ContextScope.CHANNEL)
        self.assertEqual(enabled.resolve(user_id=10, conversation_key=dm_key).resonance, 50)
        self.assertEqual(counting.calls, 0)

    def test_repository_failure_fails_closed_without_default_fallback(self) -> None:
        resolver = TrustedRuntimeContextResolver(
            persona=self._persona(),
            admin=self.admin,
            resonance_repository=_CountingRepository(fail=True),
        )
        with self.assertRaises(ResonanceUnavailableError):
            resolver.resolve(user_id=10, conversation_key=self._guild_key())

    def test_untrusted_inputs_cannot_override_persisted_resonance(self) -> None:
        self.repository.get_or_create_human_profile("1", "10", 68)
        resolver = TrustedRuntimeContextResolver(
            persona=self._persona(), admin=self.admin, resonance_repository=self.repository
        )
        context = resolver.resolve(
            user_id=10,
            conversation_key=self._guild_key(),
            identity_response_mode=IdentityResponseMode.SELF_INTRODUCTION,
        )
        self.assertEqual((context.resonance, context.resonance_tier), (68, ResonanceTier.DAWN))
        self.assertIn("resonance: 68", serialize_trusted_runtime_context(context))

    def test_display_name_or_fake_creator_id_never_bypasses_human_repository(self) -> None:
        resolver = TrustedRuntimeContextResolver(
            persona=self._persona(), admin=self.admin, resonance_repository=self.repository
        )
        human = resolver.resolve(user_id=1000, conversation_key=self._guild_key())
        self.assertEqual((human.identity, human.resonance), (IdentityType.HUMAN, 50))
        self.assertIsNotNone(self.repository.get_profile("1", "1000"))

    def test_each_resolution_reads_trusted_resonance_once(self) -> None:
        counting = _CountingRepository(value=68)
        resolver = TrustedRuntimeContextResolver(
            persona=self._persona(), admin=self.admin, resonance_repository=counting
        )
        context = resolver.resolve(user_id=10, conversation_key=self._guild_key())
        self.assertEqual(context.resonance, 68)
        self.assertEqual(counting.calls, 1)

    def test_composition_creates_one_long_lived_repository_and_injects_it(self) -> None:
        database_path = Path(self._temporary_directory.name) / "composition.sqlite3"
        persona = replace(
            self._persona(),
            resonance_persistence=ResonancePersistenceSettings(True, database_path),
        )
        repository = create_resonance_repository(persona)
        assert repository is not None
        resolver = TrustedRuntimeContextResolver(
            persona=persona,
            admin=self.admin,
            resonance_repository=repository,
        )

        self.assertIs(resolver._resonance_repository, repository)  # type: ignore[attr-defined]
        resolver.resolve(user_id=10, conversation_key=self._guild_key())
        resolver.resolve(user_id=10, conversation_key=self._guild_key())
        connection = sqlite3.connect(database_path)
        try:
            profile_count = len(
                connection.execute("SELECT * FROM resonance_profiles").fetchall()
            )
        finally:
            connection.close()
        self.assertEqual(1, profile_count)
        repository.close()
        repository.close()
        with self.assertRaises(ResonanceRepositoryError):
            repository.get_profile("1", "10")

    def test_disabled_composition_creates_no_repository_or_database(self) -> None:
        database_path = Path(self._temporary_directory.name) / "disabled-composition.sqlite3"
        persona = replace(
            self._persona(persistence_enabled=False),
            resonance_persistence=ResonancePersistenceSettings(False, database_path),
        )
        self.assertIsNone(create_resonance_repository(persona))
        self.assertFalse(database_path.exists())

    def test_warning_service_reuses_the_same_long_lived_persona_repository(self) -> None:
        persona = replace(
            self._persona(),
            resonance_warning_state=ResonanceWarningStateSettings(enabled=True),
        )
        resolver = TrustedRuntimeContextResolver(
            persona=persona,
            admin=self.admin,
            resonance_repository=self.repository,
        )
        service = create_resonance_warning_state_service(persona, self.repository)

        assert service is not None
        self.assertIs(resolver._resonance_repository, self.repository)  # type: ignore[attr-defined]
        self.assertIs(service._repository, self.repository)  # type: ignore[attr-defined]
        self.assertIsNone(create_resonance_warning_state_service(
            replace(persona, resonance_warning_state=ResonanceWarningStateSettings(enabled=False)),
            self.repository,
        ))

    def test_creator_admin_set_is_visible_to_the_same_runtime_resolver(self) -> None:
        persona = self._persona()
        service = ResonanceAdminService(persona=persona, repository=self.repository)
        resolver = TrustedRuntimeContextResolver(
            persona=persona,
            admin=self.admin,
            resonance_repository=self.repository,
        )

        service.set_target_resonance(
            actor_user_id="999",
            guild_id="1",
            target_user_id="10",
            target_is_bot=False,
            new_value=68,
            expected_revision=0,
            reason_code=ResonanceAdminReasonCode.CREATOR_REVIEW,
        )
        dawn = resolver.resolve(user_id=10, conversation_key=self._guild_key())
        self.assertEqual(
            (dawn.identity, dawn.resonance, dawn.resonance_tier),
            (IdentityType.HUMAN, 68, ResonanceTier.DAWN),
        )

        service.set_target_resonance(
            actor_user_id="999",
            guild_id="1",
            target_user_id="10",
            target_is_bot=False,
            new_value=80,
            expected_revision=1,
            reason_code=ResonanceAdminReasonCode.DATA_CORRECTION,
        )
        full = resolver.resolve(user_id=10, conversation_key=self._guild_key())
        creator = resolver.resolve(user_id=999, conversation_key=self._guild_key())
        self.assertEqual((full.resonance, full.resonance_tier), (80, ResonanceTier.FULL_RESONANCE))
        self.assertEqual((creator.resonance, creator.resonance_tier), (100, ResonanceTier.ORIGIN))
        self.assertIsNone(self.repository.get_profile("1", "999"))
