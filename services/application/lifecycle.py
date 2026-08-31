"""Deterministic, host-independent lifecycle and active-request coordination."""

import asyncio
import signal
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from enum import Enum


class ApplicationState(str, Enum):
    """The only lifecycle states accepted by the bot process."""

    STARTING = "starting"
    READY = "ready"
    DEGRADED = "degraded"
    DRAINING = "draining"
    STOPPED = "stopped"


class LifecycleTransitionError(RuntimeError):
    """Raised when a caller attempts a non-deterministic state transition."""


class ApplicationDrainingError(RuntimeError):
    """Raised before a new AI request can begin during graceful shutdown."""


class ApplicationLifecycle:
    """Track process readiness and safely drain active AI requests.

    The object owns no host signal or Discord dependency, allowing unit tests and
    Windows execution to exercise exactly the same request-admission behaviour.
    """

    def __init__(self) -> None:
        self._state = ApplicationState.STARTING
        self._started_at_utc = _utc_now()
        self._ready_at_utc: datetime | None = None
        self._lock = asyncio.Lock()
        self._active_request_ids: set[str] = set()
        self._active_tasks: dict[str, asyncio.Task[object]] = {}
        self._drained = asyncio.Event()
        self._drained.set()

    @property
    def started_at_utc(self) -> datetime:
        return self._started_at_utc

    async def state(self) -> ApplicationState:
        async with self._lock:
            return self._state

    async def ready_at_utc(self) -> datetime | None:
        async with self._lock:
            return self._ready_at_utc

    async def active_request_count(self) -> int:
        async with self._lock:
            return len(self._active_request_ids)

    async def mark_ready(self) -> None:
        async with self._lock:
            if self._state is ApplicationState.STARTING:
                self._state = ApplicationState.READY
                self._ready_at_utc = _utc_now()
                return
            if self._state is not ApplicationState.READY:
                raise LifecycleTransitionError(
                    f"Cannot transition {self._state.value} to ready."
                )

    async def mark_degraded(self) -> None:
        async with self._lock:
            if self._state in {ApplicationState.STARTING, ApplicationState.READY}:
                self._state = ApplicationState.DEGRADED
                return
            if self._state is not ApplicationState.DEGRADED:
                raise LifecycleTransitionError(
                    f"Cannot transition {self._state.value} to degraded."
                )

    async def begin_draining(self) -> bool:
        """Reject new requests and return whether this caller initiated draining."""
        async with self._lock:
            if self._state is ApplicationState.STOPPED:
                return False
            if self._state is ApplicationState.DRAINING:
                return False
            self._state = ApplicationState.DRAINING
            return True

    async def mark_stopped(self) -> None:
        async with self._lock:
            if self._state is ApplicationState.STOPPED:
                return
            if self._state is not ApplicationState.DRAINING:
                raise LifecycleTransitionError(
                    f"Cannot transition {self._state.value} to stopped."
                )
            self._state = ApplicationState.STOPPED

    async def can_accept_requests(self) -> bool:
        async with self._lock:
            return self._state in {ApplicationState.READY, ApplicationState.DEGRADED}

    async def reject_if_not_accepting(self) -> None:
        if not await self.can_accept_requests():
            raise ApplicationDrainingError("Application is not accepting AI requests.")

    @asynccontextmanager
    async def track_request(self, request_id: str):
        """Atomically admit and count one AI request until every exit path finishes."""
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a non-blank string.")
        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("An active asyncio task is required for request tracking.")
        async with self._lock:
            if self._state not in {ApplicationState.READY, ApplicationState.DEGRADED}:
                raise ApplicationDrainingError(
                    "Application is not accepting AI requests."
                )
            if request_id in self._active_request_ids:
                raise RuntimeError("The same request_id is already active.")
            self._active_request_ids.add(request_id)
            self._active_tasks[request_id] = task
            self._drained.clear()
        try:
            yield
        finally:
            async with self._lock:
                self._active_request_ids.discard(request_id)
                self._active_tasks.pop(request_id, None)
                if not self._active_request_ids:
                    self._drained.set()

    async def wait_for_active_requests(self, timeout_seconds: float) -> bool:
        """Wait without busy looping; return false when the grace period expires."""
        if type(timeout_seconds) not in (int, float) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        try:
            await asyncio.wait_for(self._drained.wait(), timeout=float(timeout_seconds))
        except asyncio.TimeoutError:
            return False
        return True

    async def cancel_active_requests(self) -> int:
        """Cancel only tracked request tasks after a grace period has expired."""
        async with self._lock:
            tasks = tuple(
                task
                for task in self._active_tasks.values()
                if not task.done() and task is not asyncio.current_task()
            )
        for task in tasks:
            task.cancel()
        return len(tasks)


def install_shutdown_signal_handlers(
    loop: asyncio.AbstractEventLoop,
    request_shutdown: Callable[[], Awaitable[object]],
    *,
    platform_name: str | None = None,
) -> tuple[int, ...]:
    """Register POSIX signal handlers when available, otherwise safely skip them.

    Windows does not support ``loop.add_signal_handler``. Ctrl+C still reaches the
    normal ``asyncio.run`` cancellation/finally path in ``main``.
    """
    if (platform_name or __import__("platform").system()).casefold() == "windows":
        return ()
    installed: list[int] = []
    for signal_value in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(
                signal_value,
                lambda: asyncio.create_task(request_shutdown()),
            )
        except (NotImplementedError, RuntimeError, ValueError):
            continue
        installed.append(int(signal_value))
    return tuple(installed)


def _utc_now() -> datetime:
    return datetime.now(tz=timezone.utc)
