"""Unit tests for deterministic lifecycle and graceful-drain primitives."""

import asyncio
import signal
import unittest

from services.application.lifecycle import (
    ApplicationDrainingError,
    ApplicationLifecycle,
    ApplicationState,
    install_shutdown_signal_handlers,
)


class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_start_ready_draining_and_stopped_transitions_are_deterministic(self) -> None:
        lifecycle = ApplicationLifecycle()
        self.assertEqual(await lifecycle.state(), ApplicationState.STARTING)

        await lifecycle.mark_ready()
        self.assertEqual(await lifecycle.state(), ApplicationState.READY)
        self.assertTrue(await lifecycle.begin_draining())
        self.assertFalse(await lifecycle.begin_draining())
        self.assertEqual(await lifecycle.state(), ApplicationState.DRAINING)

        await lifecycle.mark_stopped()
        await lifecycle.mark_stopped()
        self.assertEqual(await lifecycle.state(), ApplicationState.STOPPED)

    async def test_draining_rejects_new_requests_without_changing_active_count(self) -> None:
        lifecycle = ApplicationLifecycle()
        await lifecycle.mark_ready()
        await lifecycle.begin_draining()

        with self.assertRaises(ApplicationDrainingError):
            async with lifecycle.track_request("request-1"):
                self.fail("DRAINING must not admit a request")

        self.assertEqual(await lifecycle.active_request_count(), 0)

    async def test_request_counter_returns_to_zero_after_exception(self) -> None:
        lifecycle = ApplicationLifecycle()
        await lifecycle.mark_ready()

        with self.assertRaisesRegex(RuntimeError, "expected"):
            async with lifecycle.track_request("request-1"):
                self.assertEqual(await lifecycle.active_request_count(), 1)
                raise RuntimeError("expected")

        self.assertEqual(await lifecycle.active_request_count(), 0)
        self.assertTrue(await lifecycle.wait_for_active_requests(0.1))

    async def test_shutdown_waits_then_cancels_tracked_request_after_grace_timeout(self) -> None:
        lifecycle = ApplicationLifecycle()
        await lifecycle.mark_ready()
        entered = asyncio.Event()
        release = asyncio.Event()

        async def request() -> None:
            async with lifecycle.track_request("request-1"):
                entered.set()
                await release.wait()

        task = asyncio.create_task(request())
        await entered.wait()
        await lifecycle.begin_draining()
        self.assertFalse(await lifecycle.wait_for_active_requests(0.01))
        self.assertEqual(await lifecycle.cancel_active_requests(), 1)
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(await lifecycle.wait_for_active_requests(0.1))
        self.assertEqual(await lifecycle.active_request_count(), 0)

    async def test_degraded_state_remains_serviceable(self) -> None:
        lifecycle = ApplicationLifecycle()
        await lifecycle.mark_ready()
        await lifecycle.mark_degraded()
        self.assertTrue(await lifecycle.can_accept_requests())
        async with lifecycle.track_request("request-1"):
            self.assertEqual(await lifecycle.active_request_count(), 1)


class _FakeLoop:
    def __init__(self) -> None:
        self.signals: list[int] = []

    def add_signal_handler(self, signal_value: signal.Signals, callback: object) -> None:
        self.signals.append(int(signal_value))


class LifecycleSignalTests(unittest.TestCase):
    def test_windows_safely_skips_posix_signal_registration(self) -> None:
        async def shutdown() -> None:
            return None

        loop = _FakeLoop()
        self.assertEqual(
            install_shutdown_signal_handlers(loop, shutdown, platform_name="Windows"),
            (),
        )
        self.assertEqual(loop.signals, [])

    def test_posix_registration_uses_sigint_and_sigterm(self) -> None:
        async def shutdown() -> None:
            return None

        loop = _FakeLoop()
        installed = install_shutdown_signal_handlers(loop, shutdown, platform_name="Linux")
        self.assertEqual(set(installed), {int(signal.SIGINT), int(signal.SIGTERM)})
