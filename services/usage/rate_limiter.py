"""In-memory, concurrent-safe sliding-window admission checks."""

import asyncio
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass


WINDOW_SECONDS = 60.0


@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    """One request-rate decision without exposing the configured thresholds."""

    allowed: bool
    reason: str | None
    retry_after_seconds: float | None


class RateLimiter:
    """Per-user deterministic sliding windows backed only by monotonic time."""

    def __init__(
        self,
        *,
        enabled: bool,
        user_requests_per_minute: int,
        user_images_per_minute: int,
        user_gpt_requests_per_minute: int = 1,
        user_search_requests_per_minute: int = 3,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if type(enabled) is not bool:
            raise TypeError("enabled must be a boolean.")
        for value in (user_requests_per_minute, user_images_per_minute, user_gpt_requests_per_minute, user_search_requests_per_minute):
            if type(value) is not int or value <= 0:
                raise ValueError("Rate limits must be positive integers.")
        self._enabled = enabled
        self._user_requests_per_minute = user_requests_per_minute
        self._user_images_per_minute = user_images_per_minute
        self._user_gpt_requests_per_minute = user_gpt_requests_per_minute
        self._user_search_requests_per_minute = user_search_requests_per_minute
        self._clock = clock
        self._request_times: dict[int, deque[float]] = {}
        self._image_times: dict[int, deque[float]] = {}
        self._gpt_times: dict[int, deque[float]] = {}
        self._search_times: dict[int, deque[float]] = {}
        self._lock = asyncio.Lock()

    async def check_and_record(
        self, user_id: int, *, is_image: bool, is_gpt: bool = False,
        bypass_user_limit: bool = False,
    ) -> RateLimitDecision:
        """Atomically evaluate and record one eligible request; never waits for quota."""
        if type(user_id) is not int or user_id <= 0:
            raise ValueError("user_id must be a positive integer.")
        if type(is_image) is not bool:
            raise TypeError("is_image must be a boolean.")
        if type(is_gpt) is not bool:
            raise TypeError("is_gpt must be a boolean.")
        if type(bypass_user_limit) is not bool:
            raise TypeError("bypass_user_limit must be a boolean.")
        if bypass_user_limit:
            return RateLimitDecision(True, "owner_bypass", None)
        if not self._enabled:
            return RateLimitDecision(True, None, None)
        now = self._clock()
        async with self._lock:
            self._prune_all(now)
            request_times = self._request_times.setdefault(user_id, deque())
            image_times = self._image_times.setdefault(user_id, deque())
            gpt_times = self._gpt_times.setdefault(user_id, deque())
            if len(request_times) >= self._user_requests_per_minute:
                return RateLimitDecision(
                    False,
                    "user_requests_per_minute",
                    self._retry_after(request_times[0], now),
                )
            if is_image and len(image_times) >= self._user_images_per_minute:
                return RateLimitDecision(
                    False,
                    "user_images_per_minute",
                    self._retry_after(image_times[0], now),
                )
            if is_gpt and len(gpt_times) >= self._user_gpt_requests_per_minute:
                return RateLimitDecision(
                    False,
                    "user_gpt_requests_per_minute",
                    self._retry_after(gpt_times[0], now),
                )
            request_times.append(now)
            if is_image:
                image_times.append(now)
            if is_gpt:
                gpt_times.append(now)
            return RateLimitDecision(True, None, None)

    async def check_and_record_search(
        self, user_id: int, *, bypass_user_limit: bool = False
    ) -> RateLimitDecision:
        """Apply the independent Web Search sliding window before HTTP work."""
        if type(user_id) is not int or user_id <= 0:
            raise ValueError("user_id must be a positive integer.")
        if type(bypass_user_limit) is not bool:
            raise TypeError("bypass_user_limit must be a boolean.")
        if bypass_user_limit:
            return RateLimitDecision(True, "owner_bypass", None)
        if not self._enabled:
            return RateLimitDecision(True, None, None)
        now = self._clock()
        async with self._lock:
            self._prune_all(now)
            values = self._search_times.setdefault(user_id, deque())
            if len(values) >= self._user_search_requests_per_minute:
                return RateLimitDecision(
                    False, "user_search_requests_per_minute",
                    self._retry_after(values[0], now),
                )
            values.append(now)
            return RateLimitDecision(True, None, None)

    def _prune_all(self, now: float) -> None:
        """Lazily reclaim inactive user keys without a background cleanup task."""
        for mapping in (self._request_times, self._image_times, self._gpt_times, self._search_times):
            for user_id, values in tuple(mapping.items()):
                self._prune(values, now)
                if not values:
                    mapping.pop(user_id, None)

    @staticmethod
    def _prune(values: deque[float], now: float) -> None:
        while values and now - values[0] >= WINDOW_SECONDS:
            values.popleft()

    @staticmethod
    def _retry_after(oldest: float, now: float) -> float:
        return max(0.0, WINDOW_SECONDS - (now - oldest))
