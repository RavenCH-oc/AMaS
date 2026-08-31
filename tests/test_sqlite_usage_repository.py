"""Tests for the content-free SQLite ledger and atomic image reservations."""

import asyncio
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from services.usage.models import UsageEvent
from services.usage.sqlite_usage_repository import (
    SCHEMA_VERSION,
    SQLiteUsageRepository,
    UsageRepositoryError,
)


NOW = datetime(2026, 7, 31, 12, tzinfo=timezone.utc)
TODAY = date(2026, 7, 31)


def event(
    *,
    request_id: str | None = None,
    local_date: date = TODAY,
    user_id: int = 1,
    guild_id: int | None = 10,
    modality: str = "text",
    image_count: int = 0,
    outcome: str = "success",
    cost: Decimal | None = Decimal("0.00000001"),
    provider_name: str | None = None,
    model_name: str = "model",
    channel_id: int | None = 20,
    input_tokens: int | None = 3,
    output_tokens: int | None = 4,
    total_tokens: int | None = 7,
    cached_input_tokens: int | None = None,
    currency: str = "USD",
    error_category: str | None = None,
    duration_ms: int | None = 8,
    usage_is_estimated: bool = False,
    is_owner: bool = False,
    limit_bypassed: bool = False,
    bypass_reason: str | None = None,
) -> UsageEvent:
    return UsageEvent(
        request_id=request_id or str(uuid4()),
        occurred_at_utc=NOW,
        local_usage_date=local_date,
        guild_id=guild_id,
        channel_id=channel_id,
        user_id=user_id,
        provider_name=provider_name or ("qwen_vision" if modality == "image" else "deepseek"),
        model_name=model_name,
        modality=modality,
        image_count=image_count,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        cached_input_tokens=cached_input_tokens,
        estimated_cost=cost,
        currency=currency,
        outcome=outcome,
        error_category=error_category,
        duration_ms=duration_ms,
        usage_is_estimated=usage_is_estimated,
        is_owner=is_owner,
        limit_bypassed=limit_bypassed,
        bypass_reason=bypass_reason,
    )


class SQLiteUsageRepositoryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.path = Path(self._temporary_directory.name) / "nested" / "usage.sqlite3"
        self.repository = SQLiteUsageRepository(self.path)
        await self.repository.initialize()

    async def asyncTearDown(self) -> None:
        await self.repository.aclose()
        self._temporary_directory.cleanup()

    async def test_initializes_version_wal_and_idempotent_events_across_reopen(self) -> None:
        self.assertTrue(self.path.exists())
        await self.repository.initialize()
        self.assertEqual(await self.repository.schema_version(), SCHEMA_VERSION)
        self.assertEqual(await self.repository.journal_mode(), "wal")
        item = event()
        self.assertTrue(await self.repository.insert_event(item))
        self.assertFalse(await self.repository.insert_event(item))
        reopened = SQLiteUsageRepository(self.path)
        self.assertEqual(len(await reopened.get_events_for_day(TODAY)), 1)
        await reopened.aclose()

    async def test_parameterized_day_user_guild_queries_and_decimal_text_round_trip(self) -> None:
        first = event(user_id=1, guild_id=10, cost=Decimal("0.123456789"))
        second = event(user_id=2, guild_id=11, cost=Decimal("0.000000011"))
        await self.repository.insert_event(first)
        await self.repository.insert_event(second)
        self.assertEqual(len(await self.repository.get_events_for_day(TODAY, guild_id=10)), 1)
        loaded = await self.repository.get_events_for_user(1, TODAY, TODAY)
        self.assertEqual(loaded[0].estimated_cost, Decimal("0.123456789"))

    async def test_reservations_prevent_concurrent_image_quota_oversell_and_release_on_failure(self) -> None:
        async def reserve(request_id: str):
            return await self.repository.reserve_image_quota(
                request_id=request_id,
                now_utc=NOW,
                local_usage_date=TODAY,
                guild_id=10,
                user_id=1,
                image_count=1,
                reservation_ttl_seconds=60,
                user_limit=1,
                guild_limit=2,
            )

        first, second = await asyncio.gather(reserve(str(uuid4())), reserve(str(uuid4())))
        self.assertEqual(sum(decision.allowed for decision in (first, second)), 1)
        reservation = next(
            decision.reservation for decision in (first, second) if decision.reservation is not None
        )
        assert reservation is not None
        self.assertTrue(await self.repository.release_reservation(reservation))
        third = await reserve(str(uuid4()))
        self.assertTrue(third.allowed)

    async def test_commit_counts_success_and_expired_reservations_stop_holding_quota(self) -> None:
        decision = await self.repository.reserve_image_quota(
            request_id=str(uuid4()),
            now_utc=NOW,
            local_usage_date=TODAY,
            guild_id=10,
            user_id=1,
            image_count=1,
            reservation_ttl_seconds=1,
            user_limit=2,
            guild_limit=2,
        )
        assert decision.reservation is not None
        self.assertTrue(
            await self.repository.commit_reservation(
                decision.reservation,
                event(
                    request_id=decision.reservation.request_id,
                    modality="image",
                    image_count=1,
                ),
            )
        )
        denied = await self.repository.reserve_image_quota(
            request_id=str(uuid4()),
            now_utc=NOW,
            local_usage_date=TODAY,
            guild_id=10,
            user_id=1,
            image_count=2,
            reservation_ttl_seconds=1,
            user_limit=2,
            guild_limit=3,
        )
        self.assertFalse(denied.allowed)
        expired = await self.repository.reserve_image_quota(
            request_id=str(uuid4()),
            now_utc=NOW + timedelta(minutes=2),
            local_usage_date=TODAY,
            guild_id=10,
            user_id=2,
            image_count=1,
            reservation_ttl_seconds=1,
            user_limit=2,
            guild_limit=3,
        )
        self.assertTrue(expired.allowed)

    async def test_cleanup_never_deletes_protected_current_day(self) -> None:
        old = event(local_date=date(2025, 1, 1))
        current = event(local_date=TODAY)
        await self.repository.insert_event(old)
        await self.repository.insert_event(current)
        deleted = await self.repository.cleanup_before(TODAY, protected_date=TODAY)
        self.assertEqual(deleted, 1)
        self.assertEqual(len(await self.repository.get_events_for_day(TODAY)), 1)

    async def _reserve_chat(
        self,
        request_id: str,
        *,
        user_id: int = 1,
        provider_name: str = "deepseek",
        estimated_input_tokens: int = 3,
        reserved_output_tokens: int = 4,
        is_owner: bool = False,
        bypass_user_daily_limit: bool = False,
        bypass_user_token_limit: bool = False,
        bypass_reason: str | None = None,
    ):
        decision = await self.repository.reserve_chat_usage(
            request_id=request_id,
            now_utc=NOW,
            local_usage_date=TODAY,
            guild_id=10,
            user_id=user_id,
            provider_name=provider_name,
            estimated_input_tokens=estimated_input_tokens,
            reserved_output_tokens=reserved_output_tokens,
            reservation_ttl_seconds=60,
            user_request_limit=20,
            user_input_token_limit=200,
            user_output_token_limit=200,
            global_chat_request_limit=None,
            global_deepseek_input_limit=None,
            global_deepseek_output_limit=None,
            global_qwen_request_limit=None,
            is_owner=is_owner,
            bypass_user_daily_limit=bypass_user_daily_limit,
            bypass_user_token_limit=bypass_user_token_limit,
            bypass_reason=bypass_reason,
        )
        self.assertTrue(decision.allowed)
        assert decision.reservation is not None
        return decision.reservation

    async def _reserve_image(self, request_id: str, *, user_id: int = 1):
        decision = await self.repository.reserve_image_quota(
            request_id=request_id,
            now_utc=NOW,
            local_usage_date=TODAY,
            guild_id=10,
            user_id=user_id,
            image_count=1,
            reservation_ttl_seconds=60,
            user_limit=20,
            guild_limit=20,
        )
        self.assertTrue(decision.allowed)
        assert decision.reservation is not None
        return decision.reservation

    async def _reserve_request_admission(self, request_id: str, *, user_id: int = 1):
        decision = await self.repository.reserve_chat_request_admission(
            request_id=request_id,
            now_utc=NOW,
            local_usage_date=TODAY,
            guild_id=10,
            user_id=user_id,
            reservation_ttl_seconds=60,
            user_request_limit=20,
            global_chat_request_limit=None,
            is_owner=False,
            bypass_user_daily_limit=False,
            bypass_reason=None,
        )
        self.assertTrue(decision.allowed)
        assert decision.reservation is not None
        return decision.reservation

    async def _upgrade_admission(
        self,
        reservation,
        *,
        provider_name: str,
        estimated_input_tokens: int = 3,
        reserved_output_tokens: int = 4,
    ):
        decision = await self.repository.upgrade_chat_usage_reservation(
            reservation,
            now_utc=NOW,
            provider_name=provider_name,
            estimated_input_tokens=estimated_input_tokens,
            reserved_output_tokens=reserved_output_tokens,
            user_input_token_limit=200,
            user_output_token_limit=200,
            global_deepseek_input_limit=None,
            global_deepseek_output_limit=None,
            global_qwen_request_limit=None,
            bypass_user_token_limit=False,
        )
        self.assertTrue(decision.allowed)
        assert decision.reservation is not None
        return decision.reservation

    async def _reserve_premium(self, request_id: str, *, user_id: int = 1):
        decision = await self.repository.reserve_premium_gpt(
            request_id=request_id,
            now_utc=NOW,
            local_usage_date=TODAY,
            guild_id=10,
            user_id=user_id,
            reservation_ttl_seconds=60,
            cooldown_hours=1,
            user_limit=20,
            guild_limit=20,
        )
        self.assertTrue(decision.allowed)
        assert decision.reservation is not None
        return decision.reservation

    def _reservation_states(self, chat_reservation_id: str, feature_reservation_id: str):
        connection = sqlite3.connect(self.repository.database_path)
        try:
            chat_state = connection.execute(
                "SELECT state FROM chat_usage_reservations WHERE reservation_id = ?",
                (chat_reservation_id,),
            ).fetchone()[0]
            feature_state = connection.execute(
                "SELECT state FROM usage_reservations WHERE reservation_id = ?",
                (feature_reservation_id,),
            ).fetchone()[0]
            event_count = connection.execute("SELECT COUNT(*) FROM usage_events").fetchone()[0]
            return chat_state, feature_state, event_count
        finally:
            connection.close()

    def _chat_reservation_state(self, reservation_id: str, request_id: str) -> tuple[str, int]:
        connection = sqlite3.connect(self.repository.database_path)
        try:
            state = connection.execute(
                "SELECT state FROM chat_usage_reservations WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()[0]
            event_count = connection.execute(
                "SELECT COUNT(*) FROM usage_events WHERE request_id = ?",
                (request_id,),
            ).fetchone()[0]
            return state, event_count
        finally:
            connection.close()

    async def test_commit_chat_and_image_reservations_is_atomic_and_idempotent(self) -> None:
        chat = await self._reserve_chat("chat-image", provider_name="qwen_vision")
        image = await self._reserve_image("chat-image")
        usage_event = event(request_id="chat-image", modality="image", image_count=1)
        settled = await self.repository.commit_chat_and_image_reservations(
            chat, image, usage_event
        )
        self.assertTrue(settled.committed)
        self.assertFalse(settled.idempotent)
        self.assertEqual(
            self._reservation_states(chat.reservation_id, image.reservation_id),
            ("committed", "committed", 1),
        )
        repeated = await self.repository.commit_chat_and_image_reservations(
            chat, image, usage_event
        )
        self.assertTrue(repeated.committed)
        self.assertTrue(repeated.idempotent)
        self.assertEqual(
            self._reservation_states(chat.reservation_id, image.reservation_id),
            ("committed", "committed", 1),
        )

    async def test_commit_chat_and_premium_reservations_is_atomic(self) -> None:
        chat = await self._reserve_chat("chat-premium", provider_name="openai_gpt")
        premium = await self._reserve_premium("chat-premium")
        usage_event = event(request_id="chat-premium", provider_name="openai_gpt")
        settled = await self.repository.commit_chat_and_premium_reservations(
            chat, premium, usage_event
        )
        self.assertTrue(settled.committed)
        self.assertEqual(
            self._reservation_states(chat.reservation_id, premium.reservation_id),
            ("committed", "committed", 1),
        )
        repeated = await self.repository.commit_chat_and_premium_reservations(
            chat, premium, usage_event
        )
        self.assertTrue(repeated.committed)
        self.assertTrue(repeated.idempotent)
        self.assertEqual(
            self._reservation_states(chat.reservation_id, premium.reservation_id),
            ("committed", "committed", 1),
        )

    async def test_commit_upgraded_chat_usage_reservation_enforces_invariants(self) -> None:
        unupgraded = await self._reserve_request_admission("single-unupgraded")
        admission_rejected = await self.repository.commit_upgraded_chat_usage_reservation(
            unupgraded,
            event(request_id="single-unupgraded", provider_name="deepseek"),
        )
        self.assertFalse(admission_rejected.committed)
        self.assertEqual(admission_rejected.reason, "chat_reservation_not_upgraded")

        for request_id, provider_name, input_tokens, output_tokens in (
            ("single-deepseek", "deepseek", 3, 4),
            ("single-template", "text_search_template", 0, 0),
        ):
            with self.subTest(provider=provider_name):
                admission = await self._reserve_request_admission(request_id)
                upgraded = await self._upgrade_admission(
                    admission,
                    provider_name=provider_name,
                    estimated_input_tokens=input_tokens,
                    reserved_output_tokens=output_tokens,
                )
                usage_event = event(
                    request_id=request_id,
                    provider_name=provider_name,
                    model_name=provider_name,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=input_tokens + output_tokens,
                    cost=None if provider_name.endswith("_template") else Decimal("0.00000001"),
                )
                settled = await self.repository.commit_upgraded_chat_usage_reservation(
                    upgraded, usage_event
                )
                self.assertTrue(settled.committed)
                replay = await self.repository.commit_upgraded_chat_usage_reservation(
                    upgraded, usage_event
                )
                self.assertTrue(replay.committed)
                self.assertTrue(replay.idempotent)
                mismatch = await self.repository.commit_upgraded_chat_usage_reservation(
                    upgraded, replace(usage_event, model_name="different-model")
                )
                self.assertFalse(mismatch.committed)
                self.assertEqual(mismatch.reason, "event_identity_mismatch")

        provider_admission = await self._reserve_request_admission("single-provider")
        provider_chat = await self._upgrade_admission(
            provider_admission, provider_name="deepseek"
        )
        provider_rejected = await self.repository.commit_upgraded_chat_usage_reservation(
            provider_chat,
            event(request_id="single-provider", provider_name="qwen_vision"),
        )
        self.assertEqual(provider_rejected.reason, "provider_identity_mismatch")

        for label, changed in (
            ("user", {"user_id": 2}),
            ("guild", {"guild_id": 20}),
            ("date", {"local_date": TODAY + timedelta(days=1)}),
        ):
            with self.subTest(identity=label):
                request_id = f"single-identity-{label}"
                admission = await self._reserve_request_admission(request_id)
                upgraded = await self._upgrade_admission(
                    admission, provider_name="deepseek"
                )
                rejected = await self.repository.commit_upgraded_chat_usage_reservation(
                    upgraded,
                    event(request_id=request_id, provider_name="deepseek", **changed),
                )
                self.assertFalse(rejected.committed)
                self.assertEqual(rejected.reason, "reservation_identity_mismatch")

        failed_admission = await self._reserve_request_admission("single-failure")
        failed_chat = await self._upgrade_admission(
            failed_admission, provider_name="deepseek"
        )
        failed = await self.repository.commit_upgraded_chat_usage_reservation(
            failed_chat,
            event(
                request_id="single-failure",
                provider_name="deepseek",
                outcome="provider_error",
            ),
        )
        self.assertFalse(failed.committed)
        self.assertEqual(failed.reason, "event_outcome_mismatch")

        trace_admission = await self._reserve_request_admission("single-owner-trace")
        trace_chat = await self._upgrade_admission(
            trace_admission, provider_name="deepseek"
        )
        trace_rejected = await self.repository.commit_upgraded_chat_usage_reservation(
            trace_chat,
            event(
                request_id="single-owner-trace",
                provider_name="deepseek",
                is_owner=True,
            ),
        )
        self.assertFalse(trace_rejected.committed)
        self.assertEqual(trace_rejected.reason, "owner_trace_mismatch")

    async def test_character_provider_is_an_ordinary_text_settlement_route(self) -> None:
        admission = await self._reserve_request_admission("character-text")
        upgraded = await self._upgrade_admission(
            admission,
            provider_name="qwen_character",
        )

        settled = await self.repository.commit_upgraded_chat_usage_reservation(
            upgraded,
            event(
                request_id="character-text",
                provider_name="qwen_character",
                model_name="qwen-plus-character",
            ),
        )

        self.assertTrue(settled.committed)

    async def test_single_chat_settlement_rolls_back_event_and_chat_update_failures(self) -> None:
        for label, trigger_name, trigger_sql in (
            (
                "event",
                "fail_single_event_insert",
                """CREATE TRIGGER fail_single_event_insert BEFORE INSERT ON usage_events
                BEGIN SELECT RAISE(ABORT, 'forced event failure'); END""",
            ),
            (
                "chat",
                "fail_single_chat_commit",
                """CREATE TRIGGER fail_single_chat_commit BEFORE UPDATE OF state
                ON chat_usage_reservations WHEN NEW.state = 'committed'
                BEGIN SELECT RAISE(ABORT, 'forced chat failure'); END""",
            ),
        ):
            with self.subTest(step=label):
                request_id = f"single-rollback-{label}"
                admission = await self._reserve_request_admission(request_id)
                chat = await self._upgrade_admission(admission, provider_name="deepseek")
                connection = sqlite3.connect(self.repository.database_path)
                try:
                    connection.execute(trigger_sql)
                    connection.commit()
                finally:
                    connection.close()
                with self.assertRaises(UsageRepositoryError):
                    await self.repository.commit_upgraded_chat_usage_reservation(
                        chat, event(request_id=request_id, provider_name="deepseek")
                    )
                connection = sqlite3.connect(self.repository.database_path)
                try:
                    state = connection.execute(
                        "SELECT state FROM chat_usage_reservations WHERE reservation_id = ?",
                        (chat.reservation_id,),
                    ).fetchone()[0]
                    event_count = connection.execute(
                        "SELECT COUNT(*) FROM usage_events WHERE request_id = ?",
                        (request_id,),
                    ).fetchone()[0]
                finally:
                    connection.close()
                self.assertEqual(state, "reserved")
                self.assertEqual(event_count, 0)
                connection = sqlite3.connect(self.repository.database_path)
                try:
                    connection.execute("DROP TRIGGER " + trigger_name)
                    connection.commit()
                finally:
                    connection.close()

    async def test_settlement_route_matrix_requires_the_matching_feature_hold(self) -> None:
        async def upgraded_chat(
            request_id: str, provider_name: str, *, user_id: int = 1
        ):
            admission = await self._reserve_request_admission(request_id, user_id=user_id)
            return await self._upgrade_admission(
                admission,
                provider_name=provider_name,
                estimated_input_tokens=0 if provider_name.endswith("_template") else 3,
                reserved_output_tokens=0 if provider_name.endswith("_template") else 4,
            )

        for request_id, provider_name, usage_event, expected_reason in (
            (
                "single-qwen-image",
                "qwen_vision",
                event(
                    request_id="single-qwen-image",
                    provider_name="qwen_vision",
                    modality="image",
                    image_count=1,
                ),
                "image_reservation_required",
            ),
            (
                "single-image-template",
                "image_research_template",
                event(
                    request_id="single-image-template",
                    provider_name="image_research_template",
                    model_name="image_research_template",
                    modality="image",
                    image_count=1,
                    input_tokens=0,
                    output_tokens=0,
                    total_tokens=0,
                    cost=None,
                ),
                "image_reservation_required",
            ),
            (
                "single-openai",
                "openai_gpt",
                event(request_id="single-openai", provider_name="openai_gpt"),
                "premium_reservation_required",
            ),
        ):
            with self.subTest(single_provider=provider_name):
                chat = await upgraded_chat(request_id, provider_name)
                rejected = await self.repository.commit_upgraded_chat_usage_reservation(
                    chat, usage_event
                )
                self.assertFalse(rejected.committed)
                self.assertEqual(rejected.reason, expected_reason)
                self.assertEqual(
                    self._chat_reservation_state(chat.reservation_id, request_id),
                    ("reserved", 0),
                )

        gpt_image_chat = await upgraded_chat("image-without-premium", "openai_gpt")
        gpt_image = await self._reserve_image("image-without-premium")
        gpt_image_rejected = await self.repository.commit_chat_and_image_reservations(
            gpt_image_chat,
            gpt_image,
            event(
                request_id="image-without-premium",
                provider_name="openai_gpt",
                modality="image",
                image_count=1,
            ),
        )
        self.assertFalse(gpt_image_rejected.committed)
        self.assertEqual(gpt_image_rejected.reason, "premium_reservation_required")
        self.assertEqual(
            self._reservation_states(gpt_image_chat.reservation_id, gpt_image.reservation_id),
            ("reserved", "reserved", 0),
        )

        gpt_premium_chat = await upgraded_chat("premium-without-image", "openai_gpt")
        gpt_premium = await self._reserve_premium("premium-without-image")
        gpt_premium_rejected = await self.repository.commit_chat_and_premium_reservations(
            gpt_premium_chat,
            gpt_premium,
            event(
                request_id="premium-without-image",
                provider_name="openai_gpt",
                modality="image",
                image_count=1,
            ),
        )
        self.assertFalse(gpt_premium_rejected.committed)
        self.assertEqual(gpt_premium_rejected.reason, "image_reservation_required")
        self.assertEqual(
            self._reservation_states(
                gpt_premium_chat.reservation_id, gpt_premium.reservation_id
            ),
            ("reserved", "reserved", 0),
        )

        replay_chat = await upgraded_chat("existing-single-qwen", "qwen_vision")
        replay_event = event(
            request_id="existing-single-qwen",
            provider_name="qwen_vision",
            modality="image",
            image_count=1,
        )
        self.assertTrue(await self.repository.insert_event(replay_event))
        replay_rejected = await self.repository.commit_upgraded_chat_usage_reservation(
            replay_chat, replay_event
        )
        self.assertFalse(replay_rejected.committed)
        self.assertEqual(replay_rejected.reason, "image_reservation_required")
        self.assertEqual(
            self._chat_reservation_state(replay_chat.reservation_id, "existing-single-qwen"),
            ("reserved", 1),
        )

        feature_replay_chat = await upgraded_chat("existing-image-openai", "openai_gpt")
        feature_replay_image = await self._reserve_image("existing-image-openai")
        feature_replay_event = event(
            request_id="existing-image-openai",
            provider_name="openai_gpt",
            modality="image",
            image_count=1,
        )
        self.assertTrue(await self.repository.insert_event(feature_replay_event))
        feature_replay_rejected = await self.repository.commit_chat_and_image_reservations(
            feature_replay_chat, feature_replay_image, feature_replay_event
        )
        self.assertFalse(feature_replay_rejected.committed)
        self.assertEqual(feature_replay_rejected.reason, "premium_reservation_required")
        self.assertEqual(
            self._reservation_states(
                feature_replay_chat.reservation_id,
                feature_replay_image.reservation_id,
            ),
            ("reserved", "reserved", 2),
        )

        premium_replay_chat = await upgraded_chat(
            "existing-premium-image", "openai_gpt", user_id=2
        )
        premium_replay = await self._reserve_premium(
            "existing-premium-image", user_id=2
        )
        premium_replay_event = event(
            request_id="existing-premium-image",
            provider_name="openai_gpt",
            modality="image",
            image_count=1,
            user_id=2,
        )
        self.assertTrue(await self.repository.insert_event(premium_replay_event))
        premium_replay_rejected = await self.repository.commit_chat_and_premium_reservations(
            premium_replay_chat, premium_replay, premium_replay_event
        )
        self.assertFalse(premium_replay_rejected.committed)
        self.assertEqual(premium_replay_rejected.reason, "image_reservation_required")
        self.assertEqual(
            self._reservation_states(
                premium_replay_chat.reservation_id, premium_replay.reservation_id
            ),
            ("reserved", "reserved", 3),
        )

    async def test_image_settlement_requires_stored_final_provider_and_accepts_matching_providers(self) -> None:
        mismatched_chat = await self._reserve_chat("deepseek-qwen-reject")
        mismatched_image = await self._reserve_image("deepseek-qwen-reject")
        mismatch = await self.repository.commit_chat_and_image_reservations(
            mismatched_chat,
            mismatched_image,
            event(
                request_id="deepseek-qwen-reject",
                modality="image",
                image_count=1,
                provider_name="qwen_vision",
            ),
        )
        self.assertFalse(mismatch.committed)
        self.assertEqual(mismatch.reason, "provider_identity_mismatch")
        self.assertEqual(
            self._reservation_states(
                mismatched_chat.reservation_id, mismatched_image.reservation_id
            ),
            ("reserved", "reserved", 0),
        )

        for request_id, provider_name, input_tokens, output_tokens in (
            ("qwen-image", "qwen_vision", 3, 4),
            ("deepseek-image", "deepseek", 3, 4),
        ):
            with self.subTest(provider=provider_name):
                chat = await self._reserve_chat(request_id, provider_name=provider_name)
                image = await self._reserve_image(request_id)
                settled = await self.repository.commit_chat_and_image_reservations(
                    chat,
                    image,
                    event(
                        request_id=request_id,
                        modality="image",
                        image_count=1,
                        provider_name=provider_name,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        total_tokens=input_tokens + output_tokens,
                    ),
                )
                self.assertTrue(settled.committed)

        template_admission = await self._reserve_request_admission("image-template")
        template_chat = await self._upgrade_admission(
            template_admission,
            provider_name="image_research_template",
            estimated_input_tokens=0,
            reserved_output_tokens=0,
        )
        template_image = await self._reserve_image("image-template")
        template_settled = await self.repository.commit_chat_and_image_reservations(
            template_chat,
            template_image,
            event(
                request_id="image-template",
                modality="image",
                image_count=1,
                provider_name="image_research_template",
                model_name="image_research_template",
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
                cost=None,
            ),
        )
        self.assertTrue(template_settled.committed)

        request_only_chat = await self._reserve_request_admission("not-upgraded")
        request_only_image = await self._reserve_image("not-upgraded")
        not_upgraded = await self.repository.commit_chat_and_image_reservations(
            request_only_chat,
            request_only_image,
            event(request_id="not-upgraded", modality="image", image_count=1),
        )
        self.assertFalse(not_upgraded.committed)
        self.assertEqual(not_upgraded.reason, "chat_reservation_not_upgraded")

    async def test_feature_settlement_rejects_invalid_event_semantics(self) -> None:
        for label, event_kwargs, expected_reason in (
            ("outcome", {"outcome": "provider_error"}, "event_outcome_mismatch"),
            ("modality", {"modality": "text", "image_count": 0}, "event_modality_mismatch"),
            ("image_count", {"image_count": 2}, "image_count_mismatch"),
        ):
            with self.subTest(case=label):
                request_id = f"invalid-image-{label}"
                chat = await self._reserve_chat(request_id, provider_name="qwen_vision")
                image = await self._reserve_image(request_id)
                event_kwargs_with_defaults = {
                    "request_id": request_id,
                    "provider_name": "qwen_vision",
                    "modality": "image",
                    "image_count": 1,
                }
                event_kwargs_with_defaults.update(event_kwargs)
                invalid = await self.repository.commit_chat_and_image_reservations(
                    chat,
                    image,
                    event(**event_kwargs_with_defaults),
                )
                self.assertFalse(invalid.committed)
                self.assertEqual(invalid.reason, expected_reason)

        premium_chat = await self._reserve_chat(
            "invalid-premium-outcome", provider_name="openai_gpt"
        )
        premium = await self._reserve_premium("invalid-premium-outcome")
        invalid_premium = await self.repository.commit_chat_and_premium_reservations(
            premium_chat,
            premium,
            event(
                request_id="invalid-premium-outcome",
                provider_name="openai_gpt",
                outcome="provider_error",
            ),
        )
        self.assertFalse(invalid_premium.committed)
        self.assertEqual(invalid_premium.reason, "event_outcome_mismatch")

    async def test_feature_settlement_requires_matching_owner_trace_in_all_branches(self) -> None:
        ordinary_chat = await self._reserve_chat(
            "ordinary-owner-forgery", provider_name="qwen_vision"
        )
        ordinary_image = await self._reserve_image("ordinary-owner-forgery")
        forged_owner = await self.repository.commit_chat_and_image_reservations(
            ordinary_chat,
            ordinary_image,
            event(
                request_id="ordinary-owner-forgery",
                provider_name="qwen_vision",
                modality="image",
                image_count=1,
                is_owner=True,
            ),
        )
        self.assertFalse(forged_owner.committed)
        self.assertEqual(forged_owner.reason, "owner_trace_mismatch")

        for label, event_overrides in (
            ("limit", {"limit_bypassed": False, "bypass_reason": None}),
            ("reason", {"bypass_reason": "different_reason"}),
        ):
            with self.subTest(trace=label):
                request_id = f"owner-trace-{label}"
                owner_chat = await self._reserve_chat(
                    request_id,
                    provider_name="qwen_vision",
                    is_owner=True,
                    bypass_user_daily_limit=True,
                    bypass_user_token_limit=True,
                    bypass_reason="owner_user_scope",
                )
                owner_image = await self._reserve_image(request_id)
                event_kwargs = {
                    "request_id": request_id,
                    "provider_name": "qwen_vision",
                    "modality": "image",
                    "image_count": 1,
                    "is_owner": True,
                    "limit_bypassed": True,
                    "bypass_reason": "owner_user_scope",
                }
                event_kwargs.update(event_overrides)
                rejected = await self.repository.commit_chat_and_image_reservations(
                    owner_chat, owner_image, event(**event_kwargs)
                )
                self.assertFalse(rejected.committed)
                self.assertEqual(rejected.reason, "owner_trace_mismatch")

        owner_chat = await self._reserve_chat(
            "owner-trace-success",
            provider_name="qwen_vision",
            is_owner=True,
            bypass_user_daily_limit=True,
            bypass_user_token_limit=True,
            bypass_reason="owner_user_scope",
        )
        owner_image = await self._reserve_image("owner-trace-success")
        owner_event = event(
            request_id="owner-trace-success",
            provider_name="qwen_vision",
            modality="image",
            image_count=1,
            is_owner=True,
            limit_bypassed=True,
            bypass_reason="owner_user_scope",
        )
        owner_settled = await self.repository.commit_chat_and_image_reservations(
            owner_chat, owner_image, owner_event
        )
        self.assertTrue(owner_settled.committed)

        replay_chat = await self._reserve_chat(
            "existing-invalid-event", provider_name="qwen_vision"
        )
        replay_image = await self._reserve_image("existing-invalid-event")
        invalid_existing = event(
            request_id="existing-invalid-event",
            provider_name="qwen_vision",
            modality="image",
            image_count=1,
            outcome="provider_error",
        )
        self.assertTrue(await self.repository.insert_event(invalid_existing))
        replay_rejected = await self.repository.commit_chat_and_image_reservations(
            replay_chat, replay_image, invalid_existing
        )
        self.assertFalse(replay_rejected.committed)
        self.assertEqual(replay_rejected.reason, "event_outcome_mismatch")

        trace_replay_chat = await self._reserve_chat(
            "existing-owner-trace", provider_name="qwen_vision"
        )
        trace_replay_image = await self._reserve_image("existing-owner-trace")
        forged_existing = event(
            request_id="existing-owner-trace",
            provider_name="qwen_vision",
            modality="image",
            image_count=1,
            is_owner=True,
        )
        self.assertTrue(await self.repository.insert_event(forged_existing))
        trace_replay_rejected = await self.repository.commit_chat_and_image_reservations(
            trace_replay_chat, trace_replay_image, forged_existing
        )
        self.assertFalse(trace_replay_rejected.committed)
        self.assertEqual(trace_replay_rejected.reason, "owner_trace_mismatch")

    async def test_existing_event_idempotency_requires_full_event_equality(self) -> None:
        chat = await self._reserve_chat("event-replay", provider_name="qwen_vision")
        image = await self._reserve_image("event-replay")
        original = event(
            request_id="event-replay",
            provider_name="qwen_vision",
            modality="image",
            image_count=1,
            is_owner=False,
            limit_bypassed=False,
            bypass_reason=None,
        )
        first = await self.repository.commit_chat_and_image_reservations(chat, image, original)
        self.assertTrue(first.committed)
        exact_replay = await self.repository.commit_chat_and_image_reservations(
            chat, image, original
        )
        self.assertTrue(exact_replay.committed)
        self.assertTrue(exact_replay.idempotent)
        for label, changed in (
            ("occurred_at", replace(original, occurred_at_utc=NOW + timedelta(seconds=1))),
            ("provider", replace(original, provider_name="deepseek")),
            ("model", replace(original, model_name="other-model")),
            ("guild", replace(original, guild_id=11)),
            ("channel", replace(original, channel_id=21)),
            ("modality", replace(original, modality="text", image_count=0)),
            ("input", replace(original, input_tokens=4, total_tokens=8)),
            ("output", replace(original, output_tokens=5, total_tokens=8)),
            ("cached", replace(original, cached_input_tokens=1)),
            ("cost", replace(original, estimated_cost=Decimal("0.1"))),
            ("currency", replace(original, currency="TWD")),
            ("outcome", replace(original, outcome="provider_error")),
            ("error", replace(original, error_category="timeout")),
            ("duration", replace(original, duration_ms=9)),
            ("estimated", replace(original, usage_is_estimated=True)),
            ("owner", replace(original, is_owner=True)),
            (
                "bypass",
                replace(
                    original,
                    limit_bypassed=True,
                    bypass_reason="owner_user_scope",
                ),
            ),
            ("bypass_reason", replace(original, bypass_reason="different")),
        ):
            with self.subTest(field=label):
                rejected = await self.repository.commit_chat_and_image_reservations(
                    chat, image, changed
                )
                self.assertFalse(rejected.committed)
                self.assertFalse(rejected.idempotent)
                self.assertEqual(rejected.reason, "event_identity_mismatch")

    async def test_feature_settlement_rolls_back_when_event_insert_or_last_update_fails(self) -> None:
        for label, trigger_name, trigger_sql in (
            (
                "event",
                "fail_usage_event_insert",
                """CREATE TRIGGER fail_usage_event_insert BEFORE INSERT ON usage_events
                BEGIN SELECT RAISE(ABORT, 'forced event failure'); END""",
            ),
            (
                "feature",
                "fail_feature_commit",
                """CREATE TRIGGER fail_feature_commit BEFORE UPDATE OF state ON usage_reservations
                WHEN NEW.state = 'committed'
                BEGIN SELECT RAISE(ABORT, 'forced feature failure'); END""",
            ),
            (
                "chat",
                "fail_chat_commit",
                """CREATE TRIGGER fail_chat_commit BEFORE UPDATE OF state ON chat_usage_reservations
                WHEN NEW.state = 'committed'
                BEGIN SELECT RAISE(ABORT, 'forced chat failure'); END""",
            ),
        ):
            with self.subTest(step=label):
                request_id = f"rollback-{label}"
                chat = await self._reserve_chat(
                    request_id,
                    user_id=10 if label == "event" else 11,
                    provider_name="qwen_vision",
                )
                image = await self._reserve_image(request_id, user_id=10 if label == "event" else 11)
                connection = sqlite3.connect(self.repository.database_path)
                try:
                    connection.execute(trigger_sql)
                    connection.commit()
                finally:
                    connection.close()
                with self.assertRaises(UsageRepositoryError):
                    await self.repository.commit_chat_and_image_reservations(
                        chat,
                        image,
                        event(request_id=request_id, user_id=10 if label == "event" else 11, modality="image", image_count=1),
                    )
                self.assertEqual(
                    self._reservation_states(chat.reservation_id, image.reservation_id),
                    ("reserved", "reserved", 0),
                )
                connection = sqlite3.connect(self.repository.database_path)
                try:
                    connection.execute("DROP TRIGGER " + trigger_name)
                    connection.commit()
                finally:
                    connection.close()

    async def test_multi_settlement_rejects_unrelated_reservation_without_side_effects(self) -> None:
        chat = await self._reserve_chat("expected-request")
        unrelated_image = await self._reserve_image("other-request")
        settled = await self.repository.commit_chat_and_image_reservations(
            chat,
            unrelated_image,
            event(request_id="expected-request", modality="image", image_count=1),
        )
        self.assertFalse(settled.committed)
        self.assertEqual(settled.reason, "reservation_identity_mismatch")
        self.assertEqual(
            self._reservation_states(chat.reservation_id, unrelated_image.reservation_id),
            ("reserved", "reserved", 0),
        )


if __name__ == "__main__":
    unittest.main()
