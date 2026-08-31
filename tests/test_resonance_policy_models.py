"""Contract tests for immutable, content-free resonance policy data."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import datetime, timezone
import unittest
from uuid import uuid4

from services.persona.resonance_policy_models import (
    ResonancePolicyDecision,
    ResonancePolicyDecisionReason,
    ResonancePolicyHistory,
    ResonancePolicyProposal,
    ResonancePolicySignal,
    ResonancePolicySignalSource,
    ResonancePolicySignalType,
)


UTC_NOW = datetime(2026, 8, 6, 4, 0, tzinfo=timezone.utc)


def _signal(*, guild_id: str | None = "1") -> ResonancePolicySignal:
    return ResonancePolicySignal(
        signal_id=str(uuid4()),
        guild_id=guild_id,
        user_id="2",
        signal_type=ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED,
        source=ResonancePolicySignalSource.SYSTEM_DETERMINISTIC,
        occurred_at_utc=UTC_NOW,
    )


def _proposal_values(**overrides: object) -> dict[str, object]:
    signal = _signal()
    values: dict[str, object] = {
        "signal_id": signal.signal_id,
        "guild_id": signal.guild_id,
        "user_id": signal.user_id,
        "current_value": 50,
        "current_revision": 0,
        "requested_delta": 1,
        "effective_delta": 1,
        "proposed_value": 51,
        "decision": ResonancePolicyDecision.PROPOSE,
        "reason": ResonancePolicyDecisionReason.ELIGIBLE,
        "evaluated_at_utc": UTC_NOW,
    }
    values.update(overrides)
    return values


class ResonancePolicyModelTests(unittest.TestCase):
    def test_signal_is_immutable_content_free_and_uses_only_approved_enums(self) -> None:
        signal = _signal()

        with self.assertRaises((FrozenInstanceError, AttributeError)):
            signal.user_id = "3"  # type: ignore[misc]
        self.assertEqual(
            set(ResonancePolicySignal.__dataclass_fields__),
            {
                "signal_id",
                "guild_id",
                "user_id",
                "signal_type",
                "source",
                "occurred_at_utc",
            },
        )
        self.assertEqual(
            set(ResonancePolicySignalSource),
            {
                ResonancePolicySignalSource.SYSTEM_DETERMINISTIC,
                ResonancePolicySignalSource.ADMIN_CONFIRMED,
            },
        )

    def test_signal_rejects_invalid_ids_types_and_non_utc_time(self) -> None:
        for field_name, value in (
            ("signal_id", "not-a-uuid"),
            ("guild_id", "01"),
            ("user_id", "0"),
            ("occurred_at_utc", datetime(2026, 8, 6, 4, 0)),
        ):
            with self.subTest(field_name=field_name):
                values: dict[str, object] = {
                    "signal_id": str(uuid4()),
                    "guild_id": "1",
                    "user_id": "2",
                    "signal_type": ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED,
                    "source": ResonancePolicySignalSource.SYSTEM_DETERMINISTIC,
                    "occurred_at_utc": UTC_NOW,
                }
                values[field_name] = value
                with self.assertRaises((TypeError, ValueError)):
                    ResonancePolicySignal(**values)  # type: ignore[arg-type]

    def test_history_requires_non_negative_counts_and_utc_timestamps(self) -> None:
        for values in (
            (-1, 0, None, None),
            (0, -1, None, None),
            (0, 0, datetime(2026, 8, 6, 4, 0), None),
            (0, 0, None, datetime(2026, 8, 6, 4, 0)),
        ):
            with self.subTest(values=values):
                with self.assertRaises((TypeError, ValueError)):
                    ResonancePolicyHistory(*values)

    def test_proposal_enforces_decision_and_delta_invariants(self) -> None:
        signal = _signal()
        proposal = ResonancePolicyProposal(
            signal_id=signal.signal_id,
            guild_id=signal.guild_id,
            user_id=signal.user_id,
            current_value=50,
            current_revision=0,
            requested_delta=1,
            effective_delta=1,
            proposed_value=51,
            decision=ResonancePolicyDecision.PROPOSE,
            reason=ResonancePolicyDecisionReason.ELIGIBLE,
            evaluated_at_utc=UTC_NOW,
        )
        self.assertEqual(proposal.effective_delta, proposal.proposed_value - proposal.current_value)
        with self.assertRaises((FrozenInstanceError, AttributeError)):
            proposal.proposed_value = 80  # type: ignore[misc]

        invalid = dict(
            signal_id=signal.signal_id,
            guild_id=signal.guild_id,
            user_id=signal.user_id,
            current_value=50,
            current_revision=0,
            requested_delta=1,
            effective_delta=1,
            proposed_value=51,
            decision=ResonancePolicyDecision.NO_CHANGE,
            reason=ResonancePolicyDecisionReason.POLICY_DISABLED,
            evaluated_at_utc=UTC_NOW,
        )
        with self.assertRaises(ValueError):
            ResonancePolicyProposal(**invalid)

    def test_no_change_and_reject_require_zero_effective_delta(self) -> None:
        signal = _signal(guild_id=None)
        for decision in (
            ResonancePolicyDecision.NO_CHANGE,
            ResonancePolicyDecision.REJECT,
        ):
            with self.subTest(decision=decision):
                with self.assertRaises(ValueError):
                    ResonancePolicyProposal(
                        signal_id=signal.signal_id,
                        guild_id=None,
                        user_id=signal.user_id,
                        current_value=50,
                        current_revision=0,
                        requested_delta=-2,
                        effective_delta=-1,
                        proposed_value=49,
                        decision=decision,
                        reason=ResonancePolicyDecisionReason.GUILD_REQUIRED,
                        evaluated_at_utc=UTC_NOW,
                    )

    def test_proposal_accepts_only_fixed_delta_and_decision_reason_contracts(self) -> None:
        permitted_partial_negative = ResonancePolicyProposal(
            **_proposal_values(
                requested_delta=-4,
                effective_delta=-1,
                proposed_value=49,
            )
        )
        self.assertEqual(permitted_partial_negative.effective_delta, -1)
        permitted_targeted_disrespect = ResonancePolicyProposal(
            **_proposal_values(
                requested_delta=-1,
                effective_delta=-1,
                proposed_value=49,
            )
        )
        self.assertEqual(permitted_targeted_disrespect.effective_delta, -1)

        for overrides in (
            {"requested_delta": 30, "effective_delta": 1, "proposed_value": 51},
            {"requested_delta": -30, "effective_delta": -1, "proposed_value": 49},
            {"requested_delta": 2, "effective_delta": 1, "proposed_value": 51},
            {"requested_delta": 0, "effective_delta": 1, "proposed_value": 51},
            {"requested_delta": -3, "effective_delta": -1, "proposed_value": 49},
            {"requested_delta": -4, "effective_delta": 1, "proposed_value": 51},
            {"requested_delta": 1, "effective_delta": 2, "proposed_value": 52},
            {"reason": ResonancePolicyDecisionReason.POLICY_DISABLED},
            {"guild_id": None},
            {"current_value": 14, "proposed_value": 15},
            {"current_value": 80, "proposed_value": 81},
            {
                "effective_delta": 0,
                "proposed_value": 50,
                "decision": ResonancePolicyDecision.REJECT,
                "reason": ResonancePolicyDecisionReason.POSITIVE_COOLDOWN,
            },
            {
                "effective_delta": 0,
                "proposed_value": 50,
                "decision": ResonancePolicyDecision.NO_CHANGE,
                "reason": ResonancePolicyDecisionReason.ELIGIBLE,
            },
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    ResonancePolicyProposal(**_proposal_values(**overrides))

        creator_reject = ResonancePolicyProposal(
            **_proposal_values(
                current_value=100,
                requested_delta=-4,
                effective_delta=0,
                proposed_value=100,
                decision=ResonancePolicyDecision.REJECT,
                reason=ResonancePolicyDecisionReason.UNSUPPORTED_IDENTITY,
            )
        )
        self.assertEqual(creator_reject.proposed_value, 100)
