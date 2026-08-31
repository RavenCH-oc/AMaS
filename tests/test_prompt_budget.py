"""Tests for deterministic prompt-budget fitting."""

import unittest
from collections.abc import Sequence
from datetime import UTC, datetime

from services.ambient_context_formatter import AmbientContextFormatter
from services.config_loader import ContextSettings
from services.context_provenance import ConversationContextSource
from services.llm.base import ConversationMessage
from services.prompt_budget import (
    BudgetAmbientItem,
    BudgetFormalExchangeGroup,
    BudgetPriority,
    BudgetReplyItem,
    BudgetSummaryOption,
    PriorityBudgetContext,
    PromptBudgetManager,
    PromptTooLargeError,
    RequiredContextBudgetError,
    UserInputTooLargeError,
)
from services.transient_context import AmbientMessage


class LengthTokenEstimator:
    def estimate_text(self, text: str) -> int:
        return len(text)

    def estimate_messages(self, messages: Sequence[ConversationMessage]) -> int:
        return sum(1 + len(message.content) for message in messages)


def message(role: str, content: str) -> ConversationMessage:
    return ConversationMessage(role=role, content=content)


def ambient(message_id: int, content: str) -> AmbientMessage:
    return AmbientMessage(
        message_id=message_id,
        author_id=100 + message_id,
        author_display_name=f"User {message_id}",
        content=content,
        created_at=datetime(2026, 7, 31, tzinfo=UTC),
    )


class PromptBudgetManagerTests(unittest.TestCase):
    def test_under_limit_preserves_all_history(self) -> None:
        manager = self._manager(max_prompt_tokens=12, reserved_output_tokens=2)
        history = (message("user", "aa"), message("assistant", "bb"))

        result = manager.fit(
            system_prompt="s", conversation_messages=history, user_message="u"
        )

        self.assertEqual(result.conversation_messages, history)
        self.assertEqual(result.removed_message_count, 0)

    def test_over_limit_removes_oldest_complete_exchange(self) -> None:
        manager = self._manager(max_prompt_tokens=10, reserved_output_tokens=2)
        history = (
            message("user", "aa"),
            message("assistant", "bb"),
            message("user", "cc"),
            message("assistant", "dd"),
        )

        result = manager.fit(
            system_prompt="s", conversation_messages=history, user_message="u"
        )

        self.assertEqual(
            result.conversation_messages,
            (message("user", "cc"), message("assistant", "dd")),
        )
        self.assertEqual(result.removed_message_count, 2)

    def test_fit_does_not_modify_original_history(self) -> None:
        manager = self._manager(max_prompt_tokens=10, reserved_output_tokens=2)
        history = [
            message("user", "aa"),
            message("assistant", "bb"),
            message("user", "cc"),
            message("assistant", "dd"),
        ]
        original = list(history)

        manager.fit(system_prompt="s", conversation_messages=history, user_message="u")

        self.assertEqual(history, original)

    def test_trimmed_history_keeps_order_and_starts_with_user(self) -> None:
        manager = self._manager(max_prompt_tokens=10, reserved_output_tokens=2)
        history = (
            message("assistant", "orphan"),
            message("user", "aa"),
            message("assistant", "bb"),
            message("user", "cc"),
            message("assistant", "dd"),
        )

        result = manager.fit(
            system_prompt="s", conversation_messages=history, user_message="u"
        )

        self.assertTrue(
            not result.conversation_messages
            or result.conversation_messages[0].role == "user"
        )
        self.assertEqual(
            result.conversation_messages,
            (message("user", "cc"), message("assistant", "dd")),
        )

    def test_user_input_above_limit_raises_error(self) -> None:
        manager = self._manager(max_user_input_tokens=2)

        with self.assertRaises(UserInputTooLargeError):
            manager.fit(system_prompt="s", conversation_messages=(), user_message="abc")

    def test_system_and_user_above_total_budget_raises_error(self) -> None:
        manager = self._manager(max_prompt_tokens=4, reserved_output_tokens=1)

        with self.assertRaises(PromptTooLargeError):
            manager.fit(system_prompt="ss", conversation_messages=(), user_message="uu")

    def test_all_history_can_be_removed_while_request_still_fits(self) -> None:
        manager = self._manager(max_prompt_tokens=5, reserved_output_tokens=2)
        history = (message("user", "a"), message("assistant", "b"))

        result = manager.fit(
            system_prompt="s", conversation_messages=history, user_message="u"
        )

        self.assertEqual(result.conversation_messages, ())
        self.assertEqual(result.estimated_total_input_tokens, 2)

    def test_result_reports_available_budget_and_removed_count(self) -> None:
        manager = self._manager(max_prompt_tokens=10, reserved_output_tokens=2)
        history = (message("user", "aa"), message("assistant", "bb"))

        result = manager.fit(
            system_prompt="s", conversation_messages=history, user_message="u"
        )

        self.assertEqual(result.available_input_tokens, 8)
        self.assertEqual(result.removed_message_count, 0)
        self.assertEqual(result.estimated_total_input_tokens, 8)

    def test_large_history_terminates_after_removing_all_messages(self) -> None:
        manager = self._manager(max_prompt_tokens=5, reserved_output_tokens=2)
        history = tuple(message("user", "a") for _ in range(100))

        result = manager.fit(
            system_prompt="s", conversation_messages=history, user_message="u"
        )

        self.assertEqual(result.conversation_messages, ())
        self.assertEqual(result.removed_message_count, 100)

    def test_ambient_messages_are_removed_before_formal_history(self) -> None:
        manager = self._manager(max_prompt_tokens=14, reserved_output_tokens=2)
        history = (message("user", "aa"), message("assistant", "bb"))
        ambient = (message("user", "a"), message("user", "b"))
        reply = message("user", "r")

        result = manager.fit(
            system_prompt="s",
            conversation_messages=history,
            user_message="u",
            ambient_context_messages=ambient,
            reply_context_message=reply,
        )

        self.assertEqual(result.ambient_context_messages, (message("user", "b"),))
        self.assertEqual(result.conversation_messages, history)
        self.assertEqual(result.reply_context_message, reply)
        self.assertEqual(result.removed_ambient_message_count, 1)
        self.assertEqual(result.removed_message_count, 0)

    def test_reply_context_is_omitted_before_formal_history(self) -> None:
        manager = self._manager(max_prompt_tokens=12, reserved_output_tokens=2)
        history = (message("user", "aa"), message("assistant", "bb"))

        result = manager.fit(
            system_prompt="s",
            conversation_messages=history,
            user_message="u",
            reply_context_message=message("user", "rr"),
        )

        self.assertIsNone(result.reply_context_message)
        self.assertTrue(result.reply_context_omitted)
        self.assertEqual(result.conversation_messages, history)
        self.assertEqual(result.removed_message_count, 0)

    def test_group_context_question_preserves_recent_ambient_before_history(self) -> None:
        manager = self._manager(max_prompt_tokens=550, reserved_output_tokens=0)
        history = (message("user", "h" * 120), message("assistant", "r" * 120))
        ambient_messages = tuple(ambient(index, "a" * 100) for index in (1, 2, 3))

        group_result = manager.fit(
            system_prompt="s",
            conversation_messages=history,
            user_message="我們剛剛在討論什麼？",
            ambient_messages=ambient_messages,
            ambient_context_formatter=AmbientContextFormatter(),
            preserve_recent_ambient_count=2,
        )
        general_result = manager.fit(
            system_prompt="s",
            conversation_messages=history,
            user_message="請回答技術問題",
            ambient_messages=ambient_messages,
            ambient_context_formatter=AmbientContextFormatter(),
        )

        self.assertEqual(group_result.ambient_message_count_used, 2)
        self.assertEqual(group_result.removed_ambient_message_count, 1)
        self.assertEqual(group_result.conversation_messages, ())
        self.assertEqual(general_result.ambient_message_count_used, 0)
        self.assertEqual(general_result.removed_ambient_message_count, 3)
        self.assertEqual(general_result.conversation_messages, history)
        self.assertIn(
            "<recent_channel_conversation>",
            group_result.ambient_context_messages[0].content,
        )

    def test_priority_mode_removes_p4_fallback_before_p2_dependency(self) -> None:
        dependency = self._formal_group("dep", 20, BudgetPriority.P2_DEPENDENCY)
        fallback = self._formal_group("fallback", 10, BudgetPriority.P4_FALLBACK)
        result = self._manager(max_prompt_tokens=8, reserved_output_tokens=0).fit(
            system_prompt="s",
            conversation_messages=(*fallback.messages, *dependency.messages),
            user_message="u",
            priority_context=PriorityBudgetContext(
                formal_exchange_groups=(fallback, dependency)
            ),
        )
        self.assertEqual(result.conversation_messages, dependency.messages)
        self.assertEqual(result.removed_message_count, 2)

    def test_priority_mode_removes_p3_support_before_p2_primary(self) -> None:
        primary = self._formal_group("primary", 10, BudgetPriority.P2_DEPENDENCY)
        support = self._formal_group("support", 20, BudgetPriority.P3_SUPPORTING)
        result = self._manager(max_prompt_tokens=8, reserved_output_tokens=0).fit(
            system_prompt="s",
            conversation_messages=(*primary.messages, *support.messages),
            user_message="u",
            priority_context=PriorityBudgetContext(
                formal_exchange_groups=(primary, support)
            ),
        )
        self.assertEqual(result.conversation_messages, primary.messages)
        self.assertEqual(result.removed_message_count, 2)

    def test_priority_mode_removes_p2_when_it_is_the_only_optional_tier(self) -> None:
        dependency = self._formal_group("dep", 10, BudgetPriority.P2_DEPENDENCY)
        result = self._manager(max_prompt_tokens=2, reserved_output_tokens=0).fit(
            system_prompt="s",
            conversation_messages=dependency.messages,
            user_message="u",
            priority_context=PriorityBudgetContext(
                formal_exchange_groups=(dependency,)
            ),
        )
        self.assertEqual(result.conversation_messages, ())
        self.assertEqual(result.removed_message_count, 2)

    def test_priority_mode_removes_p2_summary_and_switches_system_prompt(self) -> None:
        summary = BudgetSummaryOption(
            "summary!", "s", BudgetPriority.P2_DEPENDENCY
        )
        result = self._manager(max_prompt_tokens=2, reserved_output_tokens=0).fit(
            system_prompt="summary!",
            conversation_messages=(),
            user_message="u",
            summary_present=True,
            priority_context=PriorityBudgetContext(summary_option=summary),
        )
        self.assertEqual(result.effective_system_prompt, "s")
        self.assertEqual(result.estimated_system_tokens, 1)
        self.assertIn(
            (ConversationContextSource.SUMMARY, 1),
            result.context_manifest.removed_by_budget,
        )

    def test_priority_mode_removes_p4_summary_before_p3_context(self) -> None:
        support = self._formal_group("support", 10, BudgetPriority.P3_SUPPORTING)
        summary = BudgetSummaryOption(
            "summary!", "s", BudgetPriority.P4_FALLBACK
        )
        result = self._manager(max_prompt_tokens=8, reserved_output_tokens=0).fit(
            system_prompt="summary!",
            conversation_messages=support.messages,
            user_message="u",
            summary_present=True,
            priority_context=PriorityBudgetContext(
                formal_exchange_groups=(support,), summary_option=summary
            ),
        )
        self.assertEqual(result.effective_system_prompt, "s")
        self.assertEqual(result.conversation_messages, support.messages)

    def test_priority_mode_does_not_fail_early_when_summary_free_p0_fits(self) -> None:
        summary = BudgetSummaryOption(
            "x" * 30, "s", BudgetPriority.P4_FALLBACK
        )
        result = self._manager(max_prompt_tokens=2, reserved_output_tokens=0).fit(
            system_prompt="x" * 30,
            conversation_messages=(),
            user_message="u",
            summary_present=True,
            priority_context=PriorityBudgetContext(summary_option=summary),
        )
        self.assertEqual(result.effective_system_prompt, "s")
        self.assertLessEqual(
            result.estimated_total_input_tokens, result.available_input_tokens
        )

    def test_priority_mode_required_reply_survives_optional_pressure(self) -> None:
        fallback = self._formal_group("fallback", 10, BudgetPriority.P4_FALLBACK)
        reply = message("user", "rr")
        result = self._manager(max_prompt_tokens=5, reserved_output_tokens=0).fit(
            system_prompt="s",
            conversation_messages=fallback.messages,
            user_message="u",
            reply_context_message=reply,
            priority_context=PriorityBudgetContext(
                formal_exchange_groups=(fallback,),
                reply_item=self._reply_item(reply),
            ),
        )
        self.assertEqual(result.reply_context_message, reply)
        self.assertFalse(result.reply_context_omitted)
        self.assertEqual(result.conversation_messages, ())

    def test_priority_mode_required_reply_overflow_is_typed(self) -> None:
        reply = message("user", "reply")
        with self.assertRaises(RequiredContextBudgetError) as captured:
            self._manager(max_prompt_tokens=4, reserved_output_tokens=0).fit(
                system_prompt="s",
                conversation_messages=(),
                user_message="u",
                reply_context_message=reply,
                priority_context=PriorityBudgetContext(
                    reply_item=self._reply_item(reply)
                ),
            )
        self.assertEqual(
            captured.exception.failure_code,
            "direct_reply_budget_unsatisfiable",
        )
        self.assertEqual(
            captured.exception.priority, BudgetPriority.P1_DIRECT_REPLY
        )
        self.assertNotIn("reply", str(captured.exception).casefold())

    def test_priority_mode_p0_overflow_is_not_reply_failure(self) -> None:
        reply = message("user", "r")
        with self.assertRaises(PromptTooLargeError) as captured:
            self._manager(max_prompt_tokens=4, reserved_output_tokens=0).fit(
                system_prompt="xxxx",
                conversation_messages=(),
                user_message="u",
                reply_context_message=reply,
                priority_context=PriorityBudgetContext(
                    reply_item=self._reply_item(reply)
                ),
            )
        self.assertNotIsInstance(captured.exception, RequiredContextBudgetError)

    def test_priority_mode_p0_evidence_survives_while_p2_is_removed(self) -> None:
        dependency = self._formal_group("dep", 10, BudgetPriority.P2_DEPENDENCY)
        evidence = ConversationMessage(
            role="user",
            content="ee",
            context_source=ConversationContextSource.SEARCH_EVIDENCE,
        )
        result = self._manager(max_prompt_tokens=5, reserved_output_tokens=0).fit(
            system_prompt="s",
            conversation_messages=dependency.messages,
            user_message="u",
            evidence_context_message=evidence,
            priority_context=PriorityBudgetContext(
                formal_exchange_groups=(dependency,)
            ),
        )
        self.assertEqual(result.conversation_messages, ())
        self.assertEqual(result.evidence_context_message, evidence)

    def test_priority_mode_p0_evidence_overflow_fails_closed(self) -> None:
        evidence = ConversationMessage(
            role="user",
            content="e" * 5,
            context_source=ConversationContextSource.IMAGE_EVIDENCE,
        )
        with self.assertRaises(PromptTooLargeError):
            self._manager(max_prompt_tokens=6, reserved_output_tokens=0).fit(
                system_prompt="s",
                conversation_messages=(),
                user_message="u",
                evidence_context_message=evidence,
                priority_context=PriorityBudgetContext(),
            )

    def test_priority_mode_removes_formal_exchange_atomically(self) -> None:
        dependency = self._formal_group("dep", 10, BudgetPriority.P2_DEPENDENCY)
        result = self._manager(max_prompt_tokens=5, reserved_output_tokens=0).fit(
            system_prompt="s",
            conversation_messages=dependency.messages,
            user_message="u",
            priority_context=PriorityBudgetContext(
                formal_exchange_groups=(dependency,)
            ),
        )
        self.assertEqual(result.conversation_messages, ())
        self.assertEqual(result.removed_message_count, 2)

    def test_priority_mode_reference_unavailable_marker_is_p0(self) -> None:
        marker = message("user", "marker")
        result = self._manager(max_prompt_tokens=10, reserved_output_tokens=0).fit(
            system_prompt="s",
            conversation_messages=(),
            user_message="u",
            reply_context_message=marker,
            priority_context=PriorityBudgetContext(
                reference_unavailable_message=marker
            ),
        )
        self.assertEqual(result.reply_context_message, marker)
        self.assertFalse(result.reply_context_omitted)

    def test_priority_mode_reference_unavailable_overflow_is_general(self) -> None:
        marker = message("user", "marker")
        with self.assertRaises(PromptTooLargeError) as captured:
            self._manager(max_prompt_tokens=4, reserved_output_tokens=0).fit(
                system_prompt="s",
                conversation_messages=(),
                user_message="u",
                reply_context_message=marker,
                priority_context=PriorityBudgetContext(
                    reference_unavailable_message=marker
                ),
            )
        self.assertNotIsInstance(captured.exception, RequiredContextBudgetError)

    def test_priority_mode_ignores_legacy_group_preserve_knob(self) -> None:
        dependency = self._formal_group("dep", 10, BudgetPriority.P2_DEPENDENCY)
        raw = ambient(20, "ambient support")
        support = BudgetAmbientItem(
            "ambient", 20, raw, BudgetPriority.P3_SUPPORTING
        )
        unbounded = self._manager(
            max_prompt_tokens=10_000, reserved_output_tokens=0
        ).fit(
            system_prompt="s",
            conversation_messages=dependency.messages,
            user_message="u",
            ambient_messages=(raw,),
            current_requester_id=100,
            priority_context=PriorityBudgetContext(
                formal_exchange_groups=(dependency,), ambient_items=(support,)
            ),
        )
        dependency_only_tokens = (
            unbounded.estimated_total_input_tokens - unbounded.estimated_ambient_tokens
        )
        result = self._manager(
            max_prompt_tokens=dependency_only_tokens, reserved_output_tokens=0
        ).fit(
            system_prompt="s",
            conversation_messages=dependency.messages,
            user_message="u",
            ambient_messages=(raw,),
            current_requester_id=100,
            preserve_recent_ambient_count=1,
            priority_context=PriorityBudgetContext(
                formal_exchange_groups=(dependency,), ambient_items=(support,)
            ),
        )
        self.assertEqual(result.ambient_message_count_used, 0)
        self.assertEqual(result.conversation_messages, dependency.messages)

    def test_legacy_mode_reports_the_input_system_prompt(self) -> None:
        result = self._manager(max_prompt_tokens=100, reserved_output_tokens=0).fit(
            system_prompt="legacy-system",
            conversation_messages=(),
            user_message="u",
            priority_context=None,
        )
        self.assertEqual(result.effective_system_prompt, "legacy-system")

    @staticmethod
    def _formal_group(
        exchange_id: str, position: int, priority: BudgetPriority
    ) -> BudgetFormalExchangeGroup:
        return BudgetFormalExchangeGroup(
            exchange_id=exchange_id,
            position=position,
            messages=(message("user", "aa"), message("assistant", "bb")),
            priority=priority,
        )

    @staticmethod
    def _reply_item(reply: ConversationMessage) -> BudgetReplyItem:
        return BudgetReplyItem(
            message=reply,
            priority=BudgetPriority.P1_DIRECT_REPLY,
            required=True,
            failure_code="direct_reply_budget_unsatisfiable",
        )

    @staticmethod
    def _manager(
        *,
        max_prompt_tokens: int = 12,
        reserved_output_tokens: int = 2,
        max_user_input_tokens: int = 20,
    ) -> PromptBudgetManager:
        settings = ContextSettings(
            max_messages=20,
            max_prompt_tokens=max_prompt_tokens,
            reserved_output_tokens=reserved_output_tokens,
            max_user_input_tokens=max_user_input_tokens,
            summary_trigger_tokens=2,
            summary_target_tokens=1,
            summary_min_messages=2,
        )
        return PromptBudgetManager(settings, LengthTokenEstimator())


if __name__ == "__main__":
    unittest.main()
