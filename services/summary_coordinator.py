"""Coordinate bounded, per-conversation RAM summary updates."""

import asyncio
import hashlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from services.config_loader import ContextSettings
from services.conversation_formatter import ConversationFormatter
from services.context_manager import ContextManager, ConversationKey
from services.conversation_summary import ConversationSummary
from services.llm.base import ConversationMessage
from services.llm.provider_errors import ProviderCallNotAttemptedError
from services.summary_provider_executor import SummaryProviderCallAttemptedError
from services.summary_service import (
    EmptySummaryError,
    SummaryPostResultError,
    SummaryService,
)
from services.token_estimator import TokenEstimator
from services.usage.models import SummaryExecutionContext
from services.usage.summary_usage import SummaryUsageAccountingService


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SummaryOutcome:
    """The safe, content-free result of one summary eligibility check."""

    attempted: bool
    committed: bool
    summarized_message_count: int = 0


@dataclass(slots=True)
class _SummaryLockEntry:
    """Track a temporary per-conversation summary lock."""

    lock: asyncio.Lock
    users: int = 0


class SummaryCoordinator:
    """Summarize only an old prefix while preserving the latest exchange."""

    def __init__(
        self,
        context_manager: ContextManager,
        summary_service: SummaryService,
        token_estimator: TokenEstimator,
        settings: ContextSettings,
        conversation_formatter: ConversationFormatter | None = None,
        summary_usage_accounting: SummaryUsageAccountingService | None = None,
        reservation_ttl_seconds: float = 120.0,
    ) -> None:
        self._context_manager = context_manager
        self._summary_service = summary_service
        self._token_estimator = token_estimator
        self._settings = settings
        self._conversation_formatter = conversation_formatter or ConversationFormatter()
        self._summary_usage_accounting = summary_usage_accounting
        self._reservation_ttl_seconds = reservation_ttl_seconds
        self._locks: dict[ConversationKey, _SummaryLockEntry] = {}
        self._locks_guard = asyncio.Lock()

    async def maybe_summarize(
        self,
        key: ConversationKey,
        *,
        execution_context: SummaryExecutionContext | None = None,
    ) -> SummaryOutcome:
        """Create and atomically commit one summary only when it is eligible."""
        async with self._summary_scope(key):
            messages = await self._context_manager.get_messages(key)
            previous_summary = await self._context_manager.get_summary(key)
            if not self._should_summarize(messages, previous_summary):
                return SummaryOutcome(attempted=False, committed=False)

            selected_messages = self.select_messages(messages)
            if not selected_messages:
                return SummaryOutcome(attempted=False, committed=False)

            summary, provider_attempted = await self._generate_summary(
                key=key,
                previous_summary=previous_summary,
                selected_messages=selected_messages,
                execution_context=execution_context,
            )
            if summary is None:
                return SummaryOutcome(attempted=provider_attempted, committed=False)

            committed = await self._context_manager.commit_summary(
                key,
                expected_messages=selected_messages,
                summary=summary,
                remove_message_count=len(selected_messages),
            )
            if not committed:
                logger.warning(
                    "Conversation summary commit skipped for key_hash=%s error_type=%s",
                    self._key_hash(key),
                    "compare_and_swap_failed",
                )
                return SummaryOutcome(attempted=True, committed=False)

            committed_summary = await self._context_manager.get_summary(key)
            remaining_messages = await self._context_manager.get_messages(key)
            self._log_commit(
                key=key,
                previous_summary=previous_summary,
                committed_summary=committed_summary,
                summarized_message_count=len(selected_messages),
                remaining_message_count=len(remaining_messages),
                generated_summary=summary,
            )
            return SummaryOutcome(
                attempted=True,
                committed=True,
                summarized_message_count=len(selected_messages),
            )

    async def _generate_summary(
        self,
        *,
        key: ConversationKey,
        previous_summary: ConversationSummary | None,
        selected_messages: tuple[ConversationMessage, ...],
        execution_context: SummaryExecutionContext | None,
    ) -> tuple[ConversationSummary | None, bool]:
        """Run legacy generation or the isolated v4 summary lifecycle safely."""
        if execution_context is None or self._summary_usage_accounting is None:
            try:
                return await self._summary_service.summarize(
                    previous_summary=previous_summary,
                    messages=selected_messages,
                ), True
            except Exception as error:
                logger.exception(
                    "Conversation summary generation failed for key_hash=%s error_type=%s",
                    self._key_hash(key),
                    type(error).__name__,
                )
                return None, True

        try:
            prepared = self._summary_service.prepare(
                previous_summary=previous_summary,
                messages=selected_messages,
            )
        except Exception as error:
            logger.warning(
                "Conversation summary preparation skipped key_hash=%s error_type=%s",
                self._key_hash(key),
                type(error).__name__,
            )
            return None, False
        decision = await self._summary_usage_accounting.reserve(
            context=execution_context,
            estimated_input_tokens=prepared.estimated_input_tokens,
            reserved_output_tokens=prepared.max_output_tokens,
            reservation_ttl_seconds=self._reservation_ttl_seconds,
        )
        if not decision.allowed or decision.reservation is None:
            logger.warning(
                "Conversation summary admission skipped parent_request_id=%s "
                "operation_index=%d reason=%s.",
                execution_context.parent_request_id,
                execution_context.operation_index,
                decision.reason or "unknown",
            )
            return None, False
        reservation = decision.reservation
        if decision.idempotent and reservation.state == "committed":
            # The stable operation identity has already been settled.  A
            # repeated Discord delivery must not make a second DeepSeek call
            # whose cost could not be represented by the one-operation ledger.
            logger.info(
                "Conversation summary replay skipped parent_request_id=%s "
                "operation_index=%d reason=already_committed.",
                execution_context.parent_request_id,
                execution_context.operation_index,
            )
            return None, False
        try:
            generation = await self._summary_service.summarize_prepared(prepared)
        except ProviderCallNotAttemptedError as error:
            await self._summary_usage_accounting.release(reservation)
            logger.warning(
                "Conversation summary provider not attempted parent_request_id=%s "
                "operation_index=%d error_type=%s.",
                execution_context.parent_request_id,
                execution_context.operation_index,
                type(error).__name__,
            )
            return None, False
        except SummaryProviderCallAttemptedError as error:
            await self._summary_usage_accounting.record_failure_and_release(
                context=execution_context,
                reservation=reservation,
                model_name=self._summary_service.provider_model_name,
                summarized_message_count=len(selected_messages),
                outcome=error.outcome,
                error_category=error.error_category,
                duration_ms=error.duration_ms,
            )
            logger.warning(
                "Conversation summary provider attempt failed parent_request_id=%s "
                "operation_index=%d outcome=%s error_category=%s.",
                execution_context.parent_request_id,
                execution_context.operation_index,
                error.outcome,
                error.error_category,
            )
            return None, True
        except EmptySummaryError as error:
            # A provider result already exists.  Its charge is real even though
            # this summary cannot mutate context.
            if error.provider_result is not None:
                settlement = await self._summary_usage_accounting.commit_success(
                    context=execution_context,
                    reservation=reservation,
                    result=error.provider_result,
                    summarized_message_count=len(selected_messages),
                )
                if not settlement.committed:
                    logger.critical(
                        "Conversation summary usage settlement failed "
                        "parent_request_id=%s operation_index=%d reason=%s.",
                        execution_context.parent_request_id,
                        execution_context.operation_index,
                        settlement.reason or "unknown",
                    )
            return None, True
        except SummaryPostResultError as error:
            # A provider result and its actual usage exist, but local summary
            # conversion failed.  Settle once, preserve context, and let the
            # enclosing final-chat request continue normally.
            settlement = await self._summary_usage_accounting.commit_success(
                context=execution_context,
                reservation=reservation,
                result=error.provider_result,
                summarized_message_count=len(selected_messages),
            )
            if not settlement.committed:
                logger.critical(
                    "Conversation summary usage settlement failed "
                    "parent_request_id=%s operation_index=%d reason=%s.",
                    execution_context.parent_request_id,
                    execution_context.operation_index,
                    settlement.reason or "unknown",
                )
            return None, True
        except Exception as error:
            # The executor's explicit exception contract is the sole proof of
            # an outbound call.  Any other error is local/infrastructure work.
            await self._summary_usage_accounting.release(reservation)
            logger.exception(
                "Conversation summary generation failed for key_hash=%s error_type=%s",
                self._key_hash(key),
                type(error).__name__,
            )
            return None, False

        settlement = await self._summary_usage_accounting.commit_success(
            context=execution_context,
            reservation=reservation,
            result=generation.provider_result,
            summarized_message_count=len(selected_messages),
        )
        if not settlement.committed:
            logger.critical(
                "Conversation summary usage settlement failed parent_request_id=%s "
                "operation_index=%d reason=%s.",
                execution_context.parent_request_id,
                execution_context.operation_index,
                settlement.reason or "unknown",
            )
            # A rejected settlement, including a provider identity mismatch,
            # must not allow the derived summary to alter conversation state.
            return None, True
        return generation.summary, True

    def select_messages(
        self, messages: tuple[ConversationMessage, ...]
    ) -> tuple[ConversationMessage, ...]:
        """Choose complete oldest exchanges while retaining the latest exchange."""
        exchanges: list[tuple[ConversationMessage, ConversationMessage]] = []
        index = 0
        while index + 1 < len(messages):
            user_message = messages[index]
            assistant_message = messages[index + 1]
            if user_message.role != "user" or assistant_message.role != "assistant":
                break
            exchanges.append((user_message, assistant_message))
            index += 2

        if len(exchanges) < 2:
            return ()

        return tuple(
            message
            for exchange in exchanges[:-1]
            for message in exchange
        )

    def _should_summarize(
        self,
        messages: tuple[ConversationMessage, ...],
        summary: ConversationSummary | None,
    ) -> bool:
        if len(messages) < self._settings.summary_min_messages:
            return False

        estimated_tokens = self._token_estimator.estimate_messages(
            self._conversation_formatter.format_messages(messages)
        )
        if summary is not None:
            estimated_tokens += self._token_estimator.estimate_text(summary.text)
        return estimated_tokens >= self._settings.summary_trigger_tokens

    @asynccontextmanager
    async def _summary_scope(self, key: ConversationKey) -> AsyncIterator[None]:
        async with self._locks_guard:
            entry = self._locks.get(key)
            if entry is None:
                entry = _SummaryLockEntry(lock=asyncio.Lock())
                self._locks[key] = entry
            entry.users += 1

        try:
            async with entry.lock:
                yield
        finally:
            async with self._locks_guard:
                entry.users -= 1
                if entry.users == 0 and self._locks.get(key) is entry:
                    del self._locks[key]

    def _log_commit(
        self,
        *,
        key: ConversationKey,
        previous_summary: ConversationSummary | None,
        committed_summary: ConversationSummary | None,
        summarized_message_count: int,
        remaining_message_count: int,
        generated_summary: ConversationSummary,
    ) -> None:
        logger.info(
            "Conversation summary committed key_hash=%s old_summary_revision=%d "
            "new_summary_revision=%d summarized_message_count=%d "
            "remaining_message_count=%d estimated_summary_tokens=%d",
            self._key_hash(key),
            previous_summary.revision if previous_summary is not None else 0,
            committed_summary.revision if committed_summary is not None else 0,
            summarized_message_count,
            remaining_message_count,
            self._token_estimator.estimate_text(generated_summary.text),
        )

    @staticmethod
    def _key_hash(key: ConversationKey) -> str:
        raw_key = (
            f"{key.scope.value}:{key.guild_id}:{key.channel_id}:{key.user_id}"
        ).encode("utf-8")
        return hashlib.sha256(raw_key).hexdigest()[:12]
