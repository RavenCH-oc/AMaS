"""Deterministic tests for process-local context-mutation confirmations."""

import unittest

from services.context_mutation import (
    ContextMutationOperation,
    ContextMutationPrecondition,
)
from services.context_mutation_confirmation import (
    CONTEXT_MUTATION_CONFIRMATION_TTL_SECONDS,
    ContextMutationConfirmationStore,
)


SECRET = "SECRET_REMOVED_CONTEXT_DO_NOT_LOG"


class FakeMonotonicClock:
    def __init__(self, value: float = 1_000.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


def _precondition() -> ContextMutationPrecondition:
    return ContextMutationPrecondition(
        operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
        selected_source="ram",
        ram_generation=4,
        persistent_revision=None,
        persistence_enabled=False,
        persistent_record_existed=None,
        retained_message_count=2,
        summary_revision=None,
    )


class ContextMutationConfirmationStoreTests(unittest.IsolatedAsyncioTestCase):
    async def test_issue_uses_opaque_url_safe_code_and_content_free_repr(self) -> None:
        store = ContextMutationConfirmationStore()
        record = await store.issue(
            requester_user_id=100,
            guild_id=1,
            channel_id=10,
            operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            precondition=_precondition(),
        )

        self.assertTrue(store.is_well_formed_code(record.confirmation_code))
        self.assertEqual(len(record.confirmation_code), 22)
        self.assertEqual(
            record.expires_at_monotonic - record.issued_at_monotonic,
            CONTEXT_MUTATION_CONFIRMATION_TTL_SECONDS,
        )
        self.assertNotIn(record.confirmation_code, repr(record))
        self.assertNotIn(SECRET, repr(record))
        self.assertNotIn(SECRET, repr(store))

    async def test_monotonic_expiration_boundary_is_exact(self) -> None:
        clock = FakeMonotonicClock()
        store = ContextMutationConfirmationStore(clock=clock)
        record = await store.issue(
            requester_user_id=100,
            guild_id=1,
            channel_id=10,
            operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            precondition=_precondition(),
        )

        clock.value += 119
        valid = await store.consume(
            record.confirmation_code,
            requester_user_id=100,
            guild_id=1,
            channel_id=10,
            operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
        )
        self.assertEqual(valid, record)

        expired = await store.issue(
            requester_user_id=100,
            guild_id=1,
            channel_id=10,
            operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            precondition=_precondition(),
        )
        clock.value += 120
        self.assertIsNone(
            await store.consume(
                expired.confirmation_code,
                requester_user_id=100,
                guild_id=1,
                channel_id=10,
                operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            )
        )

    async def test_binding_rejection_does_not_consume_a_valid_other_target_code(self) -> None:
        store = ContextMutationConfirmationStore()
        record = await store.issue(
            requester_user_id=100,
            guild_id=1,
            channel_id=10,
            operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            precondition=_precondition(),
        )

        self.assertIsNone(
            await store.consume(
                record.confirmation_code,
                requester_user_id=100,
                guild_id=1,
                channel_id=20,
                operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            )
        )
        self.assertIsNone(
            await store.consume(
                record.confirmation_code,
                requester_user_id=200,
                guild_id=1,
                channel_id=10,
                operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            )
        )
        self.assertEqual(
            await store.consume(
                record.confirmation_code,
                requester_user_id=100,
                guild_id=1,
                channel_id=10,
                operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            ),
            record,
        )
        self.assertIsNone(
            await store.consume(
                record.confirmation_code,
                requester_user_id=100,
                guild_id=1,
                channel_id=10,
                operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            )
        )

    async def test_new_prepare_supersedes_old_code_for_the_same_binding(self) -> None:
        store = ContextMutationConfirmationStore()
        first = await store.issue(
            requester_user_id=100,
            guild_id=1,
            channel_id=10,
            operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            precondition=_precondition(),
        )
        second = await store.issue(
            requester_user_id=100,
            guild_id=1,
            channel_id=10,
            operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            precondition=_precondition(),
        )

        self.assertNotEqual(first.confirmation_code, second.confirmation_code)
        self.assertIsNone(
            await store.consume(
                first.confirmation_code,
                requester_user_id=100,
                guild_id=1,
                channel_id=10,
                operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            )
        )
        self.assertEqual(
            await store.consume(
                second.confirmation_code,
                requester_user_id=100,
                guild_id=1,
                channel_id=10,
                operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            ),
            second,
        )

    async def test_store_prunes_expired_and_evicts_oldest_when_bounded(self) -> None:
        clock = FakeMonotonicClock()
        store = ContextMutationConfirmationStore(clock=clock, max_outstanding=2)
        first = await store.issue(
            requester_user_id=100,
            guild_id=1,
            channel_id=10,
            operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            precondition=_precondition(),
        )
        second = await store.issue(
            requester_user_id=100,
            guild_id=1,
            channel_id=20,
            operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            precondition=_precondition(),
        )
        third = await store.issue(
            requester_user_id=100,
            guild_id=1,
            channel_id=30,
            operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            precondition=_precondition(),
        )

        self.assertEqual(await store.outstanding_count(), 2)
        self.assertIsNone(
            await store.consume(
                first.confirmation_code,
                requester_user_id=100,
                guild_id=1,
                channel_id=10,
                operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            )
        )
        self.assertEqual(
            await store.consume(
                second.confirmation_code,
                requester_user_id=100,
                guild_id=1,
                channel_id=20,
                operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            ),
            second,
        )
        self.assertEqual(
            await store.consume(
                third.confirmation_code,
                requester_user_id=100,
                guild_id=1,
                channel_id=30,
                operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            ),
            third,
        )


if __name__ == "__main__":
    unittest.main()
