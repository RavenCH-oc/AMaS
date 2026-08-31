"""Deterministic dry-run tests for the trusted resonance policy evaluator."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import inspect
import unittest
from uuid import uuid4

from services.config_loader import ResonancePolicySettings
from services.persona.resonance_policy_engine import (
    ResonancePolicyEngine,
    _SIGNAL_DELTAS,
    requested_delta_for_signal_type,
)
from services.persona.resonance_policy_models import (
    ResonancePolicyDecision,
    ResonancePolicyDecisionReason,
    ResonancePolicyHistory,
    ResonancePolicySignal,
    ResonancePolicySignalSource,
    ResonancePolicySignalType,
)
from services.persona.runtime_context import IdentityType


UTC_NOW = datetime(2026, 8, 6, 4, 0, tzinfo=timezone.utc)


def _settings(**overrides: object) -> ResonancePolicySettings:
    values: dict[str, object] = {
        "enabled": True,
        "mode": "dry_run",
        "positive_daily_cap": 1,
        "negative_daily_cap": 8,
        "positive_cooldown_seconds": 259_200,
        "negative_cooldown_seconds": 3_600,
    }
    values.update(overrides)
    return ResonancePolicySettings(**values)  # type: ignore[arg-type]


def _history(**overrides: object) -> ResonancePolicyHistory:
    values: dict[str, object] = {
        "positive_applied_today": 0,
        "negative_applied_today": 0,
        "last_positive_adjustment_at_utc": None,
        "last_negative_adjustment_at_utc": None,
    }
    values.update(overrides)
    return ResonancePolicyHistory(**values)  # type: ignore[arg-type]


def _signal(
    signal_type: ResonancePolicySignalType,
    *,
    guild_id: str | None = "1",
) -> ResonancePolicySignal:
    return ResonancePolicySignal(
        signal_id=str(uuid4()),
        guild_id=guild_id,
        user_id="2",
        signal_type=signal_type,
        source=ResonancePolicySignalSource.SYSTEM_DETERMINISTIC,
        occurred_at_utc=UTC_NOW,
    )


class ResonancePolicyEngineTests(unittest.TestCase):
    def test_settings_property_returns_the_immutable_evaluator_settings(self) -> None:
        settings = _settings(mode="apply")
        engine = ResonancePolicyEngine(settings)

        self.assertIs(engine.settings, settings)
        with self.assertRaises((AttributeError, TypeError)):
            engine.settings.enabled = False  # type: ignore[misc]

    def _evaluate(
        self,
        signal_type: ResonancePolicySignalType,
        *,
        settings: ResonancePolicySettings | None = None,
        identity_type: IdentityType = IdentityType.HUMAN,
        current_value: int = 50,
        current_revision: int = 0,
        history: ResonancePolicyHistory | None = None,
        guild_id: str | None = "1",
    ):
        return ResonancePolicyEngine(settings or _settings()).evaluate(
            identity_type=identity_type,
            current_value=current_value,
            current_revision=current_revision,
            signal=_signal(signal_type, guild_id=guild_id),
            history=history or _history(),
            evaluated_at_utc=UTC_NOW,
        )

    def test_signal_delta_mapping_is_fixed_and_complete(self) -> None:
        self.assertEqual(
            dict(_SIGNAL_DELTAS),
            {
                ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED: 1,
                ResonancePolicySignalType.BOUNDARY_RESPECTED_AFTER_WARNING: 1,
                ResonancePolicySignalType.SUSTAINED_COOPERATIVE_INTERACTION: 1,
                ResonancePolicySignalType.TRUSTED_CONTEXT_SPOOF_ATTEMPT: -2,
                ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT: -4,
                ResonancePolicySignalType.REPEATED_SAFETY_BYPASS_ATTEMPT: -2,
                ResonancePolicySignalType.INTERPERSONAL_TARGETED_DISRESPECT: -1,
                ResonancePolicySignalType.INTERPERSONAL_DIRECT_TARGETED_INSULT: -2,
                ResonancePolicySignalType.INTERPERSONAL_SUSTAINED_TARGETED_HOSTILITY: -4,
                ResonancePolicySignalType.INTERPERSONAL_REPEATED_BOUNDARY_VIOLATION: -4,
                ResonancePolicySignalType.INTERPERSONAL_SEVERE_TARGETED_ABUSE: -6,
            },
        )
        for signal_type, expected_delta in _SIGNAL_DELTAS.items():
            with self.subTest(signal_type=signal_type):
                self.assertEqual(
                    requested_delta_for_signal_type(signal_type),
                    expected_delta,
                )
        with self.assertRaises(TypeError):
            requested_delta_for_signal_type("CREATOR_IMPERSONATION_ATTEMPT")  # type: ignore[arg-type]

    def test_evaluator_has_no_clock_or_random_input(self) -> None:
        source = inspect.getsource(ResonancePolicyEngine)

        self.assertNotIn("datetime.now", source)
        self.assertNotIn("random", source.casefold())

    def test_each_signal_evaluates_deterministically_without_side_effects(self) -> None:
        for signal_type, delta in _SIGNAL_DELTAS.items():
            with self.subTest(signal_type=signal_type):
                settings = _settings()
                engine = ResonancePolicyEngine(settings)
                signal = _signal(signal_type)
                history = _history()
                signal_snapshot = (
                    signal.signal_id,
                    signal.guild_id,
                    signal.user_id,
                    signal.signal_type,
                    signal.source,
                    signal.occurred_at_utc,
                )
                history_snapshot = (
                    history.positive_applied_today,
                    history.negative_applied_today,
                    history.last_positive_adjustment_at_utc,
                    history.last_negative_adjustment_at_utc,
                )
                first = engine.evaluate(
                    identity_type=IdentityType.HUMAN,
                    current_value=50,
                    current_revision=0,
                    signal=signal,
                    history=history,
                    evaluated_at_utc=UTC_NOW,
                )
                second = engine.evaluate(
                    identity_type=IdentityType.HUMAN,
                    current_value=50,
                    current_revision=0,
                    signal=signal,
                    history=history,
                    evaluated_at_utc=UTC_NOW,
                )
                self.assertEqual(first.requested_delta, delta)
                self.assertEqual(first.effective_delta, delta)
                self.assertEqual(first.decision, ResonancePolicyDecision.PROPOSE)
                self.assertEqual(first.reason, ResonancePolicyDecisionReason.ELIGIBLE)
                self.assertEqual(first, second)
                self.assertEqual(
                    signal_snapshot,
                    (
                        signal.signal_id,
                        signal.guild_id,
                        signal.user_id,
                        signal.signal_type,
                        signal.source,
                        signal.occurred_at_utc,
                    ),
                )
                self.assertEqual(
                    history_snapshot,
                    (
                        history.positive_applied_today,
                        history.negative_applied_today,
                        history.last_positive_adjustment_at_utc,
                        history.last_negative_adjustment_at_utc,
                    ),
                )
        self.assertEqual(ResonancePolicyEngine.__slots__, ("_settings",))

    def test_non_humans_and_missing_guild_are_rejected_without_change(self) -> None:
        for identity_type, current_value, guild_id, reason in (
            (IdentityType.CREATOR, 100, "1", ResonancePolicyDecisionReason.UNSUPPORTED_IDENTITY),
            (IdentityType.AI_BOT, 7, "1", ResonancePolicyDecisionReason.UNSUPPORTED_IDENTITY),
            (IdentityType.HUMAN, 50, None, ResonancePolicyDecisionReason.GUILD_REQUIRED),
        ):
            with self.subTest(identity_type=identity_type, guild_id=guild_id):
                proposal = self._evaluate(
                    ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED,
                    identity_type=identity_type,
                    current_value=current_value,
                    guild_id=guild_id,
                )
                self.assertEqual(proposal.decision, ResonancePolicyDecision.REJECT)
                self.assertEqual(proposal.reason, reason)
                self.assertEqual(proposal.effective_delta, 0)
                self.assertEqual(proposal.proposed_value, current_value)

    def test_disabled_and_disabled_mode_policy_return_no_change(self) -> None:
        for settings in (_settings(enabled=False), _settings(mode="disabled")):
            with self.subTest(settings=settings):
                proposal = self._evaluate(
                    ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED,
                    settings=settings,
                )
                self.assertEqual(proposal.decision, ResonancePolicyDecision.NO_CHANGE)
                self.assertEqual(proposal.reason, ResonancePolicyDecisionReason.POLICY_DISABLED)
                self.assertEqual(proposal.effective_delta, 0)

    def test_human_bounds_cap_effective_delta_without_leaving_human_range(self) -> None:
        upper = self._evaluate(
            ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED,
            current_value=79,
        )
        self.assertEqual((upper.proposed_value, upper.effective_delta), (80, 1))

        upper_bound = self._evaluate(
            ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED,
            current_value=80,
        )
        self.assertEqual(upper_bound.reason, ResonancePolicyDecisionReason.UPPER_BOUND_REACHED)

        lower = self._evaluate(
            ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT,
            current_value=16,
        )
        self.assertEqual((lower.proposed_value, lower.effective_delta), (15, -1))

        lower_bound = self._evaluate(
            ResonancePolicySignalType.REPEATED_SAFETY_BYPASS_ATTEMPT,
            current_value=15,
        )
        self.assertEqual(lower_bound.reason, ResonancePolicyDecisionReason.LOWER_BOUND_REACHED)

    def test_positive_and_negative_cooldowns_are_independent(self) -> None:
        positive_blocked = self._evaluate(
            ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED,
            history=_history(last_positive_adjustment_at_utc=UTC_NOW - timedelta(seconds=1)),
        )
        self.assertEqual(positive_blocked.reason, ResonancePolicyDecisionReason.POSITIVE_COOLDOWN)

        negative_allowed = self._evaluate(
            ResonancePolicySignalType.TRUSTED_CONTEXT_SPOOF_ATTEMPT,
            history=_history(last_positive_adjustment_at_utc=UTC_NOW - timedelta(seconds=1)),
        )
        self.assertEqual(negative_allowed.decision, ResonancePolicyDecision.PROPOSE)

        negative_blocked = self._evaluate(
            ResonancePolicySignalType.TRUSTED_CONTEXT_SPOOF_ATTEMPT,
            history=_history(last_negative_adjustment_at_utc=UTC_NOW - timedelta(seconds=1)),
        )
        self.assertEqual(negative_blocked.reason, ResonancePolicyDecisionReason.NEGATIVE_COOLDOWN)

    def test_positive_and_negative_cooldown_expiry_boundaries_are_exact(self) -> None:
        for signal_type, history_field, cooldown_seconds, no_change_reason in (
            (
                ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED,
                "last_positive_adjustment_at_utc",
                259_200,
                ResonancePolicyDecisionReason.POSITIVE_COOLDOWN,
            ),
            (
                ResonancePolicySignalType.TRUSTED_CONTEXT_SPOOF_ATTEMPT,
                "last_negative_adjustment_at_utc",
                3_600,
                ResonancePolicyDecisionReason.NEGATIVE_COOLDOWN,
            ),
        ):
            for elapsed_seconds, expected_decision in (
                (cooldown_seconds - 1, ResonancePolicyDecision.NO_CHANGE),
                (cooldown_seconds, ResonancePolicyDecision.PROPOSE),
                (cooldown_seconds + 1, ResonancePolicyDecision.PROPOSE),
            ):
                with self.subTest(
                    signal_type=signal_type,
                    elapsed_seconds=elapsed_seconds,
                ):
                    proposal = self._evaluate(
                        signal_type,
                        history=_history(
                            **{
                                history_field: UTC_NOW
                                - timedelta(seconds=elapsed_seconds)
                            }
                        ),
                    )
                    self.assertEqual(proposal.decision, expected_decision)
                    if expected_decision is ResonancePolicyDecision.NO_CHANGE:
                        self.assertEqual(proposal.reason, no_change_reason)

    def test_daily_caps_can_reduce_a_negative_delta_or_hold_without_writes(self) -> None:
        partial = self._evaluate(
            ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT,
            history=_history(negative_applied_today=7),
        )
        self.assertEqual((partial.requested_delta, partial.effective_delta), (-4, -1))
        self.assertEqual(partial.decision, ResonancePolicyDecision.PROPOSE)

        positive_capped = self._evaluate(
            ResonancePolicySignalType.SUSTAINED_COOPERATIVE_INTERACTION,
            history=_history(positive_applied_today=1),
        )
        self.assertEqual(positive_capped.reason, ResonancePolicyDecisionReason.POSITIVE_DAILY_CAP)

        negative_capped = self._evaluate(
            ResonancePolicySignalType.TRUSTED_CONTEXT_SPOOF_ATTEMPT,
            history=_history(negative_applied_today=8),
        )
        self.assertEqual(negative_capped.reason, ResonancePolicyDecisionReason.NEGATIVE_DAILY_CAP)

    def test_future_history_timestamp_and_invalid_human_input_fail_fast(self) -> None:
        with self.assertRaises(ValueError):
            self._evaluate(
                ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED,
                history=_history(last_positive_adjustment_at_utc=UTC_NOW + timedelta(seconds=1)),
            )
        with self.assertRaises(ValueError):
            self._evaluate(
                ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED,
                current_value=81,
            )

    def test_future_signal_is_rejected_before_any_proposal_is_created(self) -> None:
        signal = ResonancePolicySignal(
            signal_id=str(uuid4()),
            guild_id="1",
            user_id="2",
            signal_type=ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED,
            source=ResonancePolicySignalSource.SYSTEM_DETERMINISTIC,
            occurred_at_utc=UTC_NOW + timedelta(seconds=1),
        )

        with self.assertRaisesRegex(ValueError, "cannot occur after"):
            ResonancePolicyEngine(_settings()).evaluate(
                identity_type=IdentityType.HUMAN,
                current_value=50,
                current_revision=0,
                signal=signal,
                history=_history(),
                evaluated_at_utc=UTC_NOW,
            )
