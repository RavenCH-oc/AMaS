"""Tests for the monotonic per-user sliding-window limiter."""

import asyncio
import unittest

from services.usage.rate_limiter import RateLimiter


class MutableClock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value


class RateLimiterTests(unittest.IsolatedAsyncioTestCase):
    async def test_total_and_image_windows_are_independent_and_deterministic(self) -> None:
        clock = MutableClock()
        limiter = RateLimiter(
            enabled=True,
            user_requests_per_minute=3,
            user_images_per_minute=1,
            clock=clock,
        )
        self.assertTrue((await limiter.check_and_record(1, is_image=False)).allowed)
        self.assertTrue((await limiter.check_and_record(1, is_image=True)).allowed)
        image_denied = await limiter.check_and_record(1, is_image=True)
        self.assertFalse(image_denied.allowed)
        self.assertEqual(image_denied.reason, "user_images_per_minute")
        self.assertGreater(image_denied.retry_after_seconds or 0, 0)
        self.assertTrue((await limiter.check_and_record(2, is_image=True)).allowed)

    async def test_total_limit_counts_text_and_images_then_prunes_with_monotonic_time(self) -> None:
        clock = MutableClock()
        limiter = RateLimiter(
            enabled=True,
            user_requests_per_minute=2,
            user_images_per_minute=2,
            clock=clock,
        )
        await limiter.check_and_record(1, is_image=False)
        await limiter.check_and_record(1, is_image=True)
        denied = await limiter.check_and_record(1, is_image=False)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.reason, "user_requests_per_minute")
        clock.value = 60.0
        self.assertTrue((await limiter.check_and_record(1, is_image=False)).allowed)

    async def test_concurrent_same_user_records_no_more_than_limit(self) -> None:
        limiter = RateLimiter(
            enabled=True, user_requests_per_minute=2, user_images_per_minute=2
        )
        decisions = await asyncio.gather(
            *(limiter.check_and_record(1, is_image=False) for _ in range(5))
        )
        self.assertEqual(sum(decision.allowed for decision in decisions), 2)

    async def test_owner_bypass_does_not_consume_user_window(self) -> None:
        limiter = RateLimiter(
            enabled=True, user_requests_per_minute=1, user_images_per_minute=1
        )
        bypassed = await limiter.check_and_record(
            1, is_image=False, bypass_user_limit=True
        )
        self.assertTrue(bypassed.allowed)
        self.assertEqual(bypassed.reason, "owner_bypass")
        self.assertTrue((await limiter.check_and_record(1, is_image=False)).allowed)


if __name__ == "__main__":
    unittest.main()
