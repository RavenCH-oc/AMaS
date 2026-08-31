"""Unit tests for immutable, content-free resonance persistence models."""

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
import unittest
from uuid import uuid4

from services.persona.resonance_models import (
    ResonanceAdminReasonCode,
    ResonanceActorType,
    ResonanceEvent,
    ResonanceMutationResult,
    ResonanceOperation,
    ResonanceProfile,
)
from services.persona.runtime_context import IdentityType
from services.persona.resonance_policy_models import (
    ResonancePolicySignalSource,
    ResonancePolicySignalType,
)
from services.persona.resonance_policy_reason_codec import encode_policy_reason_code


NOW = datetime(2026, 8, 5, 12, 0, tzinfo=UTC)


def _profile(identity: IdentityType, value: int) -> ResonanceProfile:
    return ResonanceProfile("100", "200", identity, value, 1, NOW, NOW)


class ResonanceModelTests(unittest.TestCase):
    def test_human_boundary_values_are_valid(self) -> None:
        for value in (15, 50, 80):
            with self.subTest(value=value):
                self.assertEqual(_profile(IdentityType.HUMAN, value).resonance_value, value)

    def test_human_values_outside_the_approved_range_are_rejected(self) -> None:
        for value in (14, 81):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    _profile(IdentityType.HUMAN, value)

    def test_ai_bot_boundary_values_are_valid(self) -> None:
        for value in (0, 14):
            with self.subTest(value=value):
                self.assertEqual(_profile(IdentityType.AI_BOT, value).resonance_value, value)

    def test_ai_bot_values_outside_the_reserved_range_are_rejected(self) -> None:
        for value in (-1, 15):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    _profile(IdentityType.AI_BOT, value)

    def test_creator_profile_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _profile(IdentityType.CREATOR, 100)

    def test_revision_zero_and_non_utc_time_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ResonanceProfile("100", "200", IdentityType.HUMAN, 50, 0, NOW, NOW)
        with self.assertRaises(ValueError):
            ResonanceProfile(
                "100",
                "200",
                IdentityType.HUMAN,
                50,
                1,
                datetime(2026, 8, 5, 12, 0),
                NOW,
            )

    def test_non_canonical_discord_ids_are_rejected(self) -> None:
        for guild_id in ("0", "001", "-1", "abc", "１２３"):
            with self.subTest(guild_id=guild_id):
                with self.assertRaises(ValueError):
                    ResonanceProfile(guild_id, "200", IdentityType.HUMAN, 50, 1, NOW, NOW)

    def test_models_are_immutable(self) -> None:
        profile = _profile(IdentityType.HUMAN, 50)
        with self.assertRaises(FrozenInstanceError):
            profile.resonance_value = 68  # type: ignore[misc]

    def test_initialized_event_is_content_free_and_valid(self) -> None:
        event = ResonanceEvent(
            event_id="event-1",
            guild_id="100",
            user_id="200",
            identity_type=IdentityType.HUMAN,
            operation=ResonanceOperation.INITIALIZED,
            previous_value=None,
            new_value=50,
            revision=1,
            actor_type=ResonanceActorType.SYSTEM,
            actor_user_id=None,
            reason_code="DEFAULT_HUMAN_PROFILE",
            created_at_utc=NOW,
        )
        self.assertEqual(event.new_value, 50)

    def test_initialized_event_rejects_each_invalid_semantic_field(self) -> None:
        valid = {
            "event_id": "event-1",
            "guild_id": "100",
            "user_id": "200",
            "identity_type": IdentityType.HUMAN,
            "operation": ResonanceOperation.INITIALIZED,
            "previous_value": None,
            "new_value": 50,
            "revision": 1,
            "actor_type": ResonanceActorType.SYSTEM,
            "actor_user_id": None,
            "reason_code": "DEFAULT_HUMAN_PROFILE",
            "created_at_utc": NOW,
        }
        invalid_overrides = (
            {"previous_value": 50},
            {"revision": 2},
            {"actor_type": ResonanceActorType.ADMIN},
            {"actor_user_id": "300"},
            {"reason_code": "OTHER"},
        )
        for override in invalid_overrides:
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    ResonanceEvent(**(valid | override))

    def test_initialized_event_rejects_ai_bot_even_with_otherwise_valid_fields(self) -> None:
        with self.assertRaises(ValueError):
            ResonanceEvent(
                event_id="event-ai-bot",
                guild_id="100",
                user_id="200",
                identity_type=IdentityType.AI_BOT,
                operation=ResonanceOperation.INITIALIZED,
                previous_value=None,
                new_value=7,
                revision=1,
                actor_type=ResonanceActorType.SYSTEM,
                actor_user_id=None,
                reason_code="DEFAULT_HUMAN_PROFILE",
                created_at_utc=NOW,
            )

    def test_policy_adjustment_event_requires_canonical_trusted_policy_fields(self) -> None:
        valid = {
            "event_id": str(uuid4()),
            "guild_id": "100",
            "user_id": "200",
            "identity_type": IdentityType.HUMAN,
            "operation": ResonanceOperation.POLICY_ADJUSTMENT,
            "previous_value": 50,
            "new_value": 51,
            "revision": 1,
            "actor_type": ResonanceActorType.POLICY,
            "actor_user_id": None,
            "reason_code": encode_policy_reason_code(
                ResonancePolicySignalSource.SYSTEM_DETERMINISTIC,
                ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED,
            ),
            "created_at_utc": NOW,
        }
        self.assertEqual(ResonanceEvent(**valid).new_value, 51)
        for override in (
            {"identity_type": IdentityType.AI_BOT, "previous_value": 7, "new_value": 8},
            {"actor_type": ResonanceActorType.SYSTEM},
            {"actor_user_id": "300"},
            {"previous_value": None},
            {"previous_value": 50, "new_value": 50},
            {"event_id": "not-a-uuid"},
            {"reason_code": "POLICY:FREE_TEXT"},
        ):
            with self.subTest(override=override), self.assertRaises((TypeError, ValueError)):
                ResonanceEvent(**(valid | override))

    def test_mutation_result_requires_matching_human_admin_set_revision(self) -> None:
        profile = _profile(IdentityType.HUMAN, 68)
        event = ResonanceEvent(
            event_id="event-admin-set",
            guild_id="100",
            user_id="200",
            identity_type=IdentityType.HUMAN,
            operation=ResonanceOperation.ADMIN_SET,
            previous_value=None,
            new_value=68,
            revision=1,
            actor_type=ResonanceActorType.ADMIN,
            actor_user_id="300",
            reason_code=ResonanceAdminReasonCode.CREATOR_REVIEW,
            created_at_utc=NOW,
        )
        self.assertEqual(ResonanceMutationResult(profile, event).event, event)

        with self.assertRaises(ValueError):
            ResonanceMutationResult(
                profile,
                ResonanceEvent(
                    event_id="event-not-admin-set",
                    guild_id="100",
                    user_id="200",
                    identity_type=IdentityType.HUMAN,
                    operation=ResonanceOperation.POLICY_ADJUSTMENT,
                    previous_value=50,
                    new_value=68,
                    revision=1,
                    actor_type=ResonanceActorType.POLICY,
                    actor_user_id=None,
                    reason_code="POLICY",
                    created_at_utc=NOW,
                ),
            )

    def test_admin_set_event_requires_human_admin_actor_reason_and_revision_chain(self) -> None:
        valid = {
            "event_id": "admin-set-1",
            "guild_id": "100",
            "user_id": "200",
            "identity_type": IdentityType.HUMAN,
            "operation": ResonanceOperation.ADMIN_SET,
            "previous_value": None,
            "new_value": 68,
            "revision": 1,
            "actor_type": ResonanceActorType.ADMIN,
            "actor_user_id": "300",
            "reason_code": ResonanceAdminReasonCode.CREATOR_REVIEW,
            "created_at_utc": NOW,
        }
        self.assertEqual(ResonanceEvent(**valid).new_value, 68)
        second = valid | {
            "event_id": "admin-set-2",
            "previous_value": 68,
            "new_value": 80,
            "revision": 2,
        }
        self.assertEqual(ResonanceEvent(**second).revision, 2)

        invalid_overrides = (
            {"identity_type": IdentityType.AI_BOT, "previous_value": 7, "new_value": 8},
            {"actor_type": ResonanceActorType.SYSTEM},
            {"actor_user_id": None},
            {"actor_user_id": "00300"},
            {"reason_code": "CREATOR_REVIEW"},
            {"previous_value": 50},
            {"revision": 2},
            {"previous_value": 68, "new_value": 68, "revision": 2},
        )
        for override in invalid_overrides:
            with self.subTest(override=override), self.assertRaises((TypeError, ValueError)):
                ResonanceEvent(**(valid | override))

    def test_admin_set_event_rejects_later_revision_without_previous_value(self) -> None:
        with self.assertRaises(ValueError):
            ResonanceEvent(
                event_id="admin-set-2",
                guild_id="100",
                user_id="200",
                identity_type=IdentityType.HUMAN,
                operation=ResonanceOperation.ADMIN_SET,
                previous_value=None,
                new_value=80,
                revision=2,
                actor_type=ResonanceActorType.ADMIN,
                actor_user_id="300",
                reason_code=ResonanceAdminReasonCode.DATA_CORRECTION,
                created_at_utc=NOW,
            )
