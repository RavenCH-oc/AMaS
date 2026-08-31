"""Creator-only service contract tests for resonance administration."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
import tempfile
import unittest

from services.config_loader import (
    PersonaSettings,
    ResonancePersistenceSettings,
    ResonancePolicySettings,
)
from services.persona.resonance_admin_service import (
    ResonanceAdminAuthorizationError,
    ResonanceAdminScopeError,
    ResonanceAdminService,
    ResonanceAdminTargetError,
    ResonanceImmutableIdentityError,
)
from services.persona.resonance_models import ResonanceAdminReasonCode
from services.persona.resonance_policy_application import ResonancePolicyApplicationService
from services.persona.resonance_policy_engine import ResonancePolicyEngine
from services.persona.resonance_policy_models import (
    ResonancePolicySignal,
    ResonancePolicySignalSource,
    ResonancePolicySignalType,
)
from services.persona.runtime_context import IdentityType, ResonanceTier
from services.persona.sqlite_resonance_repository import (
    ResonanceNoChangeError,
    ResonanceRevisionConflictError,
    SQLiteResonanceRepository,
)


class ResonanceAdminServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        database_path = Path(self._temporary_directory.name) / "persona.sqlite3"
        self.repository = SQLiteResonanceRepository(database_path)
        self.repository.initialize()
        self.persona = PersonaSettings(
            enabled=True,
            prompt_path=Path("unused.md"),
            prompt_version="amas-runtime-test",
            creator_user_id=999,
            default_human_resonance=50,
            resonance_persistence=ResonancePersistenceSettings(True, database_path),
        )
        self.service = ResonanceAdminService(persona=self.persona, repository=self.repository)

    def tearDown(self) -> None:
        self.repository.close()
        self._temporary_directory.cleanup()

    def _inspect(self, target_user_id: str = "1000"):
        return self.service.inspect_target(
            actor_user_id="999",
            guild_id="100",
            target_user_id=target_user_id,
            target_is_bot=False,
        )

    def _set(
        self,
        *,
        target_user_id: str = "1000",
        new_value: int = 68,
        expected_revision: int = 0,
        reason: ResonanceAdminReasonCode = ResonanceAdminReasonCode.CREATOR_REVIEW,
    ):
        return self.service.set_target_resonance(
            actor_user_id="999",
            guild_id="100",
            target_user_id=target_user_id,
            target_is_bot=False,
            new_value=new_value,
            expected_revision=expected_revision,
            reason_code=reason,
        )

    def test_missing_human_inspection_is_read_only_default_observation(self) -> None:
        inspection = self._inspect()

        self.assertEqual(inspection.identity_type, IdentityType.HUMAN)
        self.assertEqual(
            (inspection.stored, inspection.mutable, inspection.resonance_value,
             inspection.resonance_tier, inspection.revision),
            (False, True, 50, ResonanceTier.OBSERVATION, 0),
        )
        self.assertIsNone(self.repository.get_profile("100", "1000"))
        self.assertEqual(self.repository.list_events(guild_id="100", user_id="1000", limit=20), ())
        self.assertIsNone(inspection.most_recent_policy_event)
        self.assertIsNone(inspection.last_relationship_evaluated_at_utc)
        self.assertIsNone(inspection.last_relationship_evaluated_exchange_id)

    def test_inspection_exposes_existing_cadence_and_latest_policy_event_without_new_state(self) -> None:
        evaluated_at_utc = datetime(2026, 8, 25, 12, tzinfo=UTC)
        settings = ResonancePolicySettings(enabled=True, mode="apply")
        application = ResonancePolicyApplicationService(
            creator_user_id="999",
            default_human_resonance=50,
            settings=settings,
            policy_engine=ResonancePolicyEngine(settings),
            repository=self.repository,
        )
        application.process_signal(
            signal=ResonancePolicySignal(
                signal_id="00000000-0000-4000-8000-000000000001",
                guild_id="100",
                user_id="1000",
                signal_type=ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED,
                source=ResonancePolicySignalSource.SYSTEM_DETERMINISTIC,
                occurred_at_utc=evaluated_at_utc,
            ),
            evaluated_at_utc=evaluated_at_utc,
        )
        self.assertTrue(
            self.repository.claim_relationship_evaluation(
                guild_id="100",
                user_id="1000",
                exchange_id="123456789",
                evaluated_at_utc=evaluated_at_utc,
            )
        )

        inspection = self._inspect()

        self.assertTrue(inspection.stored)
        self.assertEqual((inspection.resonance_value, inspection.revision), (51, 1))
        self.assertEqual(inspection.last_relationship_evaluated_at_utc, evaluated_at_utc)
        self.assertEqual(inspection.last_relationship_evaluated_exchange_id, "123456789")
        assert inspection.most_recent_policy_event is not None
        self.assertEqual(inspection.most_recent_policy_event.operation, "POLICY_ADJUSTMENT")
        self.assertEqual(inspection.most_recent_policy_event.revision, 1)

    def test_creator_inspection_is_fixed_origin_and_does_not_touch_repository(self) -> None:
        inspection = self._inspect("999")

        self.assertEqual(inspection.identity_type, IdentityType.CREATOR)
        self.assertEqual(
            (inspection.resonance_value, inspection.resonance_tier, inspection.revision,
             inspection.stored, inspection.mutable),
            (100, ResonanceTier.ORIGIN, None, False, False),
        )
        self.assertIsNone(self.repository.get_profile("100", "999"))
        history = self.service.list_target_events(
            actor_user_id="999", guild_id="100", target_user_id="999",
            target_is_bot=False, limit=10,
        )
        self.assertTrue(history.immutable_identity)
        self.assertEqual(history.entries, ())

    def test_creator_set_creates_revisioned_human_profile_and_tier(self) -> None:
        result = self._set(new_value=68)

        self.assertEqual(
            (result.previous_value, result.new_value, result.new_tier, result.revision),
            (None, 68, ResonanceTier.DAWN, 1),
        )
        inspection = self._inspect()
        self.assertTrue(inspection.stored)
        self.assertEqual((inspection.resonance_value, inspection.revision), (68, 1))

    def test_existing_human_set_advances_revision_and_audit_masks_creator_actor(self) -> None:
        self._set(new_value=68)
        result = self._set(
            new_value=80,
            expected_revision=1,
            reason=ResonanceAdminReasonCode.DATA_CORRECTION,
        )
        history = self.service.list_target_events(
            actor_user_id="999", guild_id="100", target_user_id="1000",
            target_is_bot=False, limit=10,
        )

        self.assertEqual((result.previous_value, result.previous_tier, result.new_tier, result.revision),
                         (68, ResonanceTier.DAWN, ResonanceTier.FULL_RESONANCE, 2))
        self.assertFalse(history.immutable_identity)
        self.assertEqual(tuple(entry.revision for entry in history.entries), (2, 1))
        self.assertTrue(all(entry.actor == "CREATOR" for entry in history.entries))
        self.assertNotIn("999", "\n".join(entry.actor for entry in history.entries))

    def test_creator_target_is_immutable(self) -> None:
        with self.assertRaises(ResonanceImmutableIdentityError):
            self._set(target_user_id="999", new_value=50)
        self.assertIsNone(self.repository.get_profile("100", "999"))

    def test_non_creator_never_reaches_repository(self) -> None:
        with self.assertRaises(ResonanceAdminAuthorizationError):
            self.service.inspect_target(
                actor_user_id="1001", guild_id="100", target_user_id="1000", target_is_bot=False
            )
        self.assertIsNone(self.repository.get_profile("100", "1000"))

    def test_guild_scope_bot_target_and_reason_are_fail_closed(self) -> None:
        with self.assertRaises(ResonanceAdminScopeError):
            self.service.inspect_target(
                actor_user_id="999", guild_id=None, target_user_id="1000", target_is_bot=False
            )
        with self.assertRaises(ResonanceAdminTargetError):
            self.service.inspect_target(
                actor_user_id="999", guild_id="100", target_user_id="1000", target_is_bot=True
            )
        with self.assertRaises(ValueError):
            self.service.set_target_resonance(
                actor_user_id="999", guild_id="100", target_user_id="1000", target_is_bot=False,
                new_value=50, expected_revision=0, reason_code="FREE_TEXT",
            )

    def test_stale_and_no_change_requests_leave_data_unchanged(self) -> None:
        self._set(new_value=68)
        with self.assertRaises(ResonanceRevisionConflictError):
            self._set(new_value=80, expected_revision=0)
        with self.assertRaises(ResonanceNoChangeError):
            self._set(new_value=68, expected_revision=1)
        inspection = self._inspect()
        self.assertEqual((inspection.resonance_value, inspection.revision), (68, 1))
        self.assertEqual(len(self.repository.list_events(guild_id="100", user_id="1000", limit=20)), 1)

    def test_history_is_scoped_and_bounded(self) -> None:
        self._set(target_user_id="1000", new_value=68)
        self._set(target_user_id="1001", new_value=80)
        history = self.service.list_target_events(
            actor_user_id="999", guild_id="100", target_user_id="1000",
            target_is_bot=False, limit=1,
        )
        self.assertEqual(len(history.entries), 1)
        self.assertEqual(history.entries[0].new_value, 68)
        with self.assertRaises(ValueError):
            self.service.list_target_events(
                actor_user_id="999", guild_id="100", target_user_id="1000",
                target_is_bot=False, limit=21,
            )


if __name__ == "__main__":
    unittest.main()
