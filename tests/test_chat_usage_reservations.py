"""Regression tests for atomic chat/token reservations in the shared usage ledger."""

import asyncio
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from services.usage.models import UsageEvent
from services.usage.sqlite_usage_repository import SQLiteUsageRepository


class ChatUsageReservationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.repository = SQLiteUsageRepository(
            Path(self._temporary_directory.name) / "usage.sqlite3"
        )
        await self.repository.initialize()
        self.now = datetime(2026, 8, 4, 12, tzinfo=timezone.utc)
        self.day = self.now.astimezone(ZoneInfo("Asia/Taipei")).date()

    async def asyncTearDown(self) -> None:
        await self.repository.aclose()
        self._temporary_directory.cleanup()

    async def _reserve(
        self,
        request_id: str,
        *,
        user_id: int = 10,
        owner: bool = False,
        bypass_daily: bool | None = None,
        bypass_tokens: bool | None = None,
    ):
        effective_bypass_daily = owner if bypass_daily is None else bypass_daily
        effective_bypass_tokens = owner if bypass_tokens is None else bypass_tokens
        return await self.repository.reserve_chat_usage(
            request_id=request_id,
            now_utc=self.now,
            local_usage_date=self.day,
            guild_id=20,
            user_id=user_id,
            provider_name="deepseek",
            estimated_input_tokens=25,
            reserved_output_tokens=40,
            reservation_ttl_seconds=60,
            user_request_limit=1,
            user_input_token_limit=50,
            user_output_token_limit=50,
            global_chat_request_limit=None,
            global_deepseek_input_limit=None,
            global_deepseek_output_limit=None,
            global_qwen_request_limit=None,
            is_owner=owner,
            bypass_user_daily_limit=effective_bypass_daily,
            bypass_user_token_limit=effective_bypass_tokens,
            bypass_reason=(
                "owner_user_scope"
                if (effective_bypass_daily or effective_bypass_tokens)
                else None
            ),
        )

    async def _admit(
        self,
        request_id: str,
        *,
        user_id: int = 10,
        owner: bool = False,
        user_limit: int = 10,
        global_limit: int | None = None,
        ttl_seconds: float = 60,
        bypass_daily: bool | None = None,
    ):
        effective_bypass_daily = owner if bypass_daily is None else bypass_daily
        return await self.repository.reserve_chat_request_admission(
            request_id=request_id,
            now_utc=self.now,
            local_usage_date=self.day,
            guild_id=20,
            user_id=user_id,
            reservation_ttl_seconds=ttl_seconds,
            user_request_limit=user_limit,
            global_chat_request_limit=global_limit,
            is_owner=owner,
            bypass_user_daily_limit=effective_bypass_daily,
            bypass_reason="owner_user_scope" if effective_bypass_daily else None,
        )

    async def _upgrade(
        self,
        reservation,
        *,
        provider_name: str = "deepseek",
        input_tokens: int = 25,
        output_tokens: int = 40,
        user_input_limit: int = 100,
        user_output_limit: int = 100,
        global_deepseek_input_limit: int | None = None,
        global_deepseek_output_limit: int | None = None,
        global_qwen_request_limit: int | None = None,
        owner: bool = False,
        now_utc: datetime | None = None,
    ):
        return await self.repository.upgrade_chat_usage_reservation(
            reservation,
            now_utc=now_utc or self.now,
            provider_name=provider_name,
            estimated_input_tokens=input_tokens,
            reserved_output_tokens=output_tokens,
            user_input_token_limit=user_input_limit,
            user_output_token_limit=user_output_limit,
            global_deepseek_input_limit=global_deepseek_input_limit,
            global_deepseek_output_limit=global_deepseek_output_limit,
            global_qwen_request_limit=global_qwen_request_limit,
            bypass_user_token_limit=owner,
        )

    def _chat_row(self, reservation_id: str) -> sqlite3.Row:
        connection = sqlite3.connect(self.repository.database_path)
        connection.row_factory = sqlite3.Row
        try:
            row = connection.execute(
                "SELECT * FROM chat_usage_reservations WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
            assert row is not None
            return row
        finally:
            connection.close()

    async def test_reservation_blocks_second_user_request_before_settlement(self) -> None:
        first = await self._reserve("first")
        second = await self._reserve("second")
        self.assertTrue(first.allowed)
        self.assertFalse(second.allowed)
        self.assertEqual(second.reason, "user_daily_chat_quota")

    async def test_concurrent_reservations_cannot_oversell_daily_tokens(self) -> None:
        decisions = await asyncio.gather(*(
            self._reserve(f"concurrent-{index}") for index in range(4)
        ))
        self.assertEqual(sum(decision.allowed for decision in decisions), 1)

    async def test_daily_input_and_output_token_limits_are_independently_enforced(self) -> None:
        input_denied = await self.repository.reserve_chat_usage(
            request_id="input-limit", now_utc=self.now, local_usage_date=self.day,
            guild_id=20, user_id=10, provider_name="deepseek",
            estimated_input_tokens=25, reserved_output_tokens=1,
            reservation_ttl_seconds=60, user_request_limit=10,
            user_input_token_limit=24, user_output_token_limit=100,
            global_chat_request_limit=None, global_deepseek_input_limit=None,
            global_deepseek_output_limit=None, global_qwen_request_limit=None,
            is_owner=False, bypass_user_daily_limit=False,
            bypass_user_token_limit=False, bypass_reason=None,
        )
        output_denied = await self.repository.reserve_chat_usage(
            request_id="output-limit", now_utc=self.now, local_usage_date=self.day,
            guild_id=20, user_id=11, provider_name="deepseek",
            estimated_input_tokens=1, reserved_output_tokens=40,
            reservation_ttl_seconds=60, user_request_limit=10,
            user_input_token_limit=100, user_output_token_limit=39,
            global_chat_request_limit=None, global_deepseek_input_limit=None,
            global_deepseek_output_limit=None, global_qwen_request_limit=None,
            is_owner=False, bypass_user_daily_limit=False,
            bypass_user_token_limit=False, bypass_reason=None,
        )
        self.assertEqual(input_denied.reason, "user_daily_input_token_quota")
        self.assertEqual(output_denied.reason, "user_daily_output_token_quota")

    async def test_failure_release_makes_capacity_available_again(self) -> None:
        first = await self._reserve("failed")
        assert first.reservation is not None
        await self.repository.release_chat_usage_reservation(first.reservation)
        retried = await self._reserve("retried")
        self.assertTrue(retried.allowed)

    async def test_owner_bypasses_only_user_scope_and_is_traceable(self) -> None:
        first = await self._reserve("owner-first", owner=True)
        second = await self._reserve("owner-second", owner=True)
        self.assertTrue(first.allowed)
        self.assertTrue(second.allowed)
        assert first.reservation is not None
        self.assertTrue(first.reservation.is_owner)
        self.assertTrue(first.reservation.limit_bypassed)
        self.assertEqual(first.reservation.bypass_reason, "owner_user_scope")

    async def test_legacy_chat_reservation_owner_bypass_is_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            await self._reserve("non-owner-legacy-daily", bypass_daily=True)
        with self.assertRaises(ValueError):
            await self._reserve("non-owner-legacy-token", bypass_tokens=True)
        owner = await self._reserve("owner-legacy-bypass", owner=True)
        self.assertTrue(owner.allowed)
        assert owner.reservation is not None
        self.assertTrue(owner.reservation.limit_bypassed)

    async def test_owner_settlement_keeps_usage_trace_fields(self) -> None:
        decision = await self._reserve("owner-settlement", owner=True)
        assert decision.reservation is not None
        event = UsageEvent(
            request_id="owner-settlement", occurred_at_utc=self.now,
            local_usage_date=self.day, guild_id=20, channel_id=30, user_id=10,
            provider_name="deepseek", model_name="test", modality="text", image_count=0,
            input_tokens=25, output_tokens=40, total_tokens=65, cached_input_tokens=None,
            estimated_cost=None, currency="USD", outcome="success", error_category=None,
            duration_ms=1, is_owner=True, limit_bypassed=True,
            bypass_reason="owner_user_scope",
        )
        self.assertTrue(await self.repository.commit_chat_usage_reservation(decision.reservation, event))
        events = await self.repository.get_events_for_day(self.day)
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0].is_owner)
        self.assertTrue(events[0].limit_bypassed)
        self.assertEqual(events[0].bypass_reason, "owner_user_scope")

    async def test_global_emergency_limit_still_rejects_owner(self) -> None:
        existing = await self.repository.reserve_chat_usage(
            request_id="ordinary-global", now_utc=self.now, local_usage_date=self.day,
            guild_id=20, user_id=11, provider_name="deepseek",
            estimated_input_tokens=25, reserved_output_tokens=40,
            reservation_ttl_seconds=60, user_request_limit=5,
            user_input_token_limit=100, user_output_token_limit=100,
            global_chat_request_limit=1, global_deepseek_input_limit=None,
            global_deepseek_output_limit=None, global_qwen_request_limit=None,
            is_owner=False, bypass_user_daily_limit=False,
            bypass_user_token_limit=False, bypass_reason=None,
        )
        self.assertTrue(existing.allowed)
        denied = await self.repository.reserve_chat_usage(
            request_id="owner-global",
            now_utc=self.now,
            local_usage_date=self.day,
            guild_id=20,
            user_id=10,
            provider_name="deepseek",
            estimated_input_tokens=25,
            reserved_output_tokens=40,
            reservation_ttl_seconds=60,
            user_request_limit=1,
            user_input_token_limit=50,
            user_output_token_limit=50,
            global_chat_request_limit=1,
            global_deepseek_input_limit=None,
            global_deepseek_output_limit=None,
            global_qwen_request_limit=None,
            is_owner=True,
            bypass_user_daily_limit=True,
            bypass_user_token_limit=True,
            bypass_reason="owner_user_scope",
        )
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.reason, "global_daily_chat_quota")

    async def test_request_admission_reserves_only_one_request_without_tokens(self) -> None:
        admitted = await self._admit("request-only", user_limit=1)
        self.assertTrue(admitted.allowed)
        assert admitted.reservation is not None
        self.assertEqual(admitted.reservation.provider_name, "request_admission")
        self.assertEqual(admitted.reservation.estimated_input_tokens, 0)
        self.assertEqual(admitted.reservation.reserved_output_tokens, 0)
        blocked = await self._reserve("after-request-only")
        self.assertFalse(blocked.allowed)
        self.assertEqual(blocked.reason, "user_daily_chat_quota")

    async def test_request_admission_owner_bypass_and_global_limit(self) -> None:
        first = await self._admit("owner-one", owner=True, user_limit=1)
        second = await self._admit("owner-two", owner=True, user_limit=1)
        self.assertTrue(first.allowed)
        self.assertTrue(second.allowed)
        regular = await self._admit("global-one", user_id=11, global_limit=3)
        self.assertTrue(regular.allowed)
        owner_global = await self._admit(
            "owner-global", owner=True, user_limit=1, global_limit=3
        )
        self.assertFalse(owner_global.allowed)
        self.assertEqual(owner_global.reason, "global_daily_chat_quota")

    async def test_owner_bypasses_are_fail_closed_and_persisted_from_token_upgrade(self) -> None:
        with self.assertRaises(ValueError):
            await self.repository.reserve_chat_request_admission(
                request_id="non-owner-daily-bypass",
                now_utc=self.now,
                local_usage_date=self.day,
                guild_id=20,
                user_id=10,
                reservation_ttl_seconds=60,
                user_request_limit=1,
                global_chat_request_limit=None,
                is_owner=False,
                bypass_user_daily_limit=True,
                bypass_reason="owner_user_scope",
            )
        ordinary = await self._admit("non-owner-token-bypass")
        assert ordinary.reservation is not None
        token_denied = await self._upgrade(
            ordinary.reservation,
            input_tokens=25,
            output_tokens=25,
            user_input_limit=1,
            user_output_limit=1,
            owner=True,
        )
        self.assertFalse(token_denied.allowed)
        self.assertEqual(token_denied.reason, "owner_bypass_not_allowed")
        owner = await self._admit(
            "owner-token-trace", owner=True, bypass_daily=False
        )
        assert owner.reservation is not None
        owner_upgrade = await self._upgrade(
            owner.reservation,
            input_tokens=25,
            output_tokens=25,
            user_input_limit=1,
            user_output_limit=1,
            owner=True,
        )
        self.assertTrue(owner_upgrade.allowed)
        assert owner_upgrade.reservation is not None
        self.assertTrue(owner_upgrade.reservation.limit_bypassed)
        self.assertEqual(owner_upgrade.reservation.bypass_reason, "owner_user_scope")
        row = self._chat_row(owner.reservation.reservation_id)
        self.assertEqual(row["limit_bypassed"], 1)
        self.assertEqual(row["bypass_reason"], "owner_user_scope")

    async def test_request_admission_is_duplicate_safe_and_concurrent(self) -> None:
        duplicate_first = await self._admit("same-request", user_limit=5)
        duplicate_second = await self._admit("same-request", user_limit=5)
        self.assertTrue(duplicate_first.allowed)
        self.assertFalse(duplicate_second.allowed)
        self.assertEqual(duplicate_second.reason, "duplicate_request")
        decisions = await asyncio.gather(*(
            self._admit(f"concurrent-admission-{index}", user_id=99, user_limit=1)
            for index in range(4)
        ))
        self.assertEqual(sum(decision.allowed for decision in decisions), 1)

    async def test_request_admission_upgrades_each_supported_provider_in_place(self) -> None:
        cases = (
            ("deepseek", 25, 40),
            ("qwen_vision", 25, 40),
            ("openai_gpt", 25, 40),
            ("text_search_template", 0, 0),
            ("image_research_template", 0, 0),
        )
        for index, (provider, input_tokens, output_tokens) in enumerate(cases):
            with self.subTest(provider=provider):
                admitted = await self._admit(f"upgrade-{index}", user_id=100 + index)
                assert admitted.reservation is not None
                upgraded = await self._upgrade(
                    admitted.reservation,
                    provider_name=provider,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )
                self.assertTrue(upgraded.allowed)
                self.assertFalse(upgraded.idempotent)
                assert upgraded.reservation is not None
                self.assertEqual(upgraded.reservation.reservation_id, admitted.reservation.reservation_id)
                row = self._chat_row(admitted.reservation.reservation_id)
                self.assertEqual(row["provider_name"], provider)
                self.assertEqual(row["estimated_input_tokens"], input_tokens)
                self.assertEqual(row["reserved_output_tokens"], output_tokens)
                connection = sqlite3.connect(self.repository.database_path)
                try:
                    count = connection.execute(
                        "SELECT COUNT(*) FROM chat_usage_reservations WHERE request_id = ?",
                        (admitted.reservation.request_id,),
                    ).fetchone()[0]
                finally:
                    connection.close()
                self.assertEqual(count, 1)

    async def test_upgrade_quota_rejections_leave_request_only_row_unchanged(self) -> None:
        input_admission = await self._admit("input-reject")
        assert input_admission.reservation is not None
        input_rejected = await self._upgrade(
            input_admission.reservation, input_tokens=51, output_tokens=1,
            user_input_limit=50,
        )
        self.assertFalse(input_rejected.allowed)
        self.assertEqual(input_rejected.reason, "user_daily_input_token_quota")
        output_admission = await self._admit("output-reject", user_id=11)
        assert output_admission.reservation is not None
        output_rejected = await self._upgrade(
            output_admission.reservation, input_tokens=1, output_tokens=51,
            user_output_limit=50,
        )
        self.assertFalse(output_rejected.allowed)
        self.assertEqual(output_rejected.reason, "user_daily_output_token_quota")
        for reservation in (input_admission.reservation, output_admission.reservation):
            row = self._chat_row(reservation.reservation_id)
            self.assertEqual(row["provider_name"], "request_admission")
            self.assertEqual(row["estimated_input_tokens"], 0)
            self.assertEqual(row["reserved_output_tokens"], 0)
            self.assertEqual(row["state"], "reserved")

    async def test_upgrade_global_limits_are_not_bypassed_by_owner(self) -> None:
        deepseek = await self._admit("deepseek-global", user_id=11)
        assert deepseek.reservation is not None
        self.assertTrue((await self._upgrade(
            deepseek.reservation, input_tokens=10, output_tokens=10,
            global_deepseek_input_limit=10, global_deepseek_output_limit=10,
        )).allowed)
        owner_input = await self._admit("owner-global-input", owner=True)
        assert owner_input.reservation is not None
        denied_input = await self._upgrade(
            owner_input.reservation, input_tokens=1, output_tokens=1,
            user_input_limit=1, user_output_limit=1,
            global_deepseek_input_limit=10, global_deepseek_output_limit=100,
            owner=True,
        )
        self.assertEqual(denied_input.reason, "global_daily_deepseek_input_tokens")
        qwen = await self._admit("qwen-global", user_id=12)
        assert qwen.reservation is not None
        self.assertTrue((await self._upgrade(
            qwen.reservation, provider_name="qwen_vision", input_tokens=1,
            output_tokens=1, global_qwen_request_limit=1,
        )).allowed)
        owner_qwen = await self._admit("owner-global-qwen", owner=True)
        assert owner_qwen.reservation is not None
        denied_qwen = await self._upgrade(
            owner_qwen.reservation, provider_name="qwen_vision", input_tokens=1,
            output_tokens=1, user_input_limit=1, user_output_limit=1,
            global_qwen_request_limit=1, owner=True,
        )
        self.assertEqual(denied_qwen.reason, "global_daily_qwen_quota")

    async def test_upgrade_enforces_deepseek_output_limit_and_allows_owner_user_token_bypass(self) -> None:
        first = await self._admit("deepseek-output", user_id=11)
        assert first.reservation is not None
        self.assertTrue((await self._upgrade(
            first.reservation, input_tokens=1, output_tokens=10,
            global_deepseek_input_limit=100, global_deepseek_output_limit=10,
        )).allowed)
        second = await self._admit("deepseek-output-reject", user_id=12)
        assert second.reservation is not None
        rejected = await self._upgrade(
            second.reservation, input_tokens=1, output_tokens=1,
            global_deepseek_input_limit=100, global_deepseek_output_limit=10,
        )
        self.assertEqual(rejected.reason, "global_daily_deepseek_output_tokens")
        owner = await self._admit("owner-user-tokens", owner=True)
        assert owner.reservation is not None
        owner_upgrade = await self._upgrade(
            owner.reservation,
            input_tokens=25,
            output_tokens=25,
            user_input_limit=1,
            user_output_limit=1,
            global_deepseek_input_limit=100,
            global_deepseek_output_limit=100,
            owner=True,
        )
        self.assertTrue(owner_upgrade.allowed)

    async def test_concurrent_upgrades_cannot_oversell_global_token_capacity(self) -> None:
        admissions = await asyncio.gather(
            self._admit("upgrade-concurrent-one", user_id=20),
            self._admit("upgrade-concurrent-two", user_id=21),
        )
        reservations = [decision.reservation for decision in admissions]
        assert all(reservation is not None for reservation in reservations)
        decisions = await asyncio.gather(*(
            self._upgrade(
                reservation,
                input_tokens=40,
                output_tokens=1,
                global_deepseek_input_limit=50,
            )
            for reservation in reservations
        ))
        self.assertEqual(sum(decision.allowed for decision in decisions), 1)
        self.assertEqual(
            sorted(decision.reason for decision in decisions if not decision.allowed),
            ["global_daily_deepseek_input_tokens"],
        )

    async def test_upgrade_is_idempotent_but_rejects_different_or_mismatched_input(self) -> None:
        admitted = await self._admit("upgrade-idempotent")
        assert admitted.reservation is not None
        first = await self._upgrade(admitted.reservation)
        self.assertTrue(first.allowed)
        repeated = await self._upgrade(admitted.reservation)
        self.assertTrue(repeated.allowed)
        self.assertTrue(repeated.idempotent)
        different = await self._upgrade(
            admitted.reservation, provider_name="qwen_vision", input_tokens=25,
            output_tokens=40,
        )
        self.assertFalse(different.allowed)
        self.assertEqual(different.reason, "reservation_already_upgraded")
        identity_mismatch = await self._upgrade(
            replace(admitted.reservation, user_id=99)
        )
        self.assertFalse(identity_mismatch.allowed)
        self.assertEqual(identity_mismatch.reason, "reservation_identity_mismatch")
        request_mismatch = await self._upgrade(
            replace(admitted.reservation, request_id="other-request")
        )
        self.assertFalse(request_mismatch.allowed)
        self.assertEqual(request_mismatch.reason, "reservation_identity_mismatch")

    async def test_committed_released_and_expired_admissions_cannot_upgrade(self) -> None:
        committed = await self._admit("committed-admission")
        assert committed.reservation is not None
        upgraded = await self._upgrade(
            committed.reservation,
            provider_name="text_search_template",
            input_tokens=0,
            output_tokens=0,
        )
        self.assertTrue(upgraded.allowed)
        assert upgraded.reservation is not None
        event = UsageEvent(
            request_id="committed-admission", occurred_at_utc=self.now,
            local_usage_date=self.day, guild_id=20, channel_id=30, user_id=10,
            provider_name="text_search_template", model_name="template", modality="text",
            image_count=0, input_tokens=0, output_tokens=0, total_tokens=0,
            cached_input_tokens=None, estimated_cost=None, currency="USD", outcome="success",
            error_category=None, duration_ms=1,
        )
        settled = await self.repository.commit_upgraded_chat_usage_reservation(
            upgraded.reservation, event
        )
        self.assertTrue(settled.committed)
        committed_rejected = await self._upgrade(committed.reservation)
        self.assertEqual(committed_rejected.reason, "reservation_not_reserved")
        released = await self._admit("released-admission", user_id=11)
        assert released.reservation is not None
        self.assertTrue(await self.repository.release_chat_usage_reservation(released.reservation))
        released_rejected = await self._upgrade(released.reservation)
        self.assertEqual(released_rejected.reason, "reservation_not_reserved")
        expired = await self._admit("expired-admission", user_id=12, ttl_seconds=1)
        assert expired.reservation is not None
        expired_rejected = await self._upgrade(
            expired.reservation, now_utc=self.now.replace(second=self.now.second + 2)
        )
        self.assertEqual(expired_rejected.reason, "reservation_not_reserved")


if __name__ == "__main__":
    unittest.main()
