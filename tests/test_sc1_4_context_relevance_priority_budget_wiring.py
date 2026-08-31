"""SC1-4C-D1 priority-budget translation and production-path tests."""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

from services.ambient_context_formatter import AmbientContextFormatter
from services.chat_service import ChatRequest
from services.context_relevance import ContextPriority
from services.conversation_summary import ConversationSummary
from services.prompt_budget import (
    BudgetPriority,
    PriorityBudgetContext,
    RequiredContextBudgetError,
)
from services.transient_context import (
    ReplyContext,
    ReplyResolutionOutcome,
    ReplyResolutionStatus,
)
from test_sc1_4_context_relevance_runtime_wiring import (
    _EvidenceSearchOrchestrator,
    _LengthEstimator,
    _NOW,
    _ambient,
    _formal,
    _make_harness,
)


class PriorityBudgetWiringTests(unittest.IsolatedAsyncioTestCase):
    def test_budget_priority_values_match_selector_without_reverse_import(self) -> None:
        for selector_priority, budget_priority in zip(
            ContextPriority,
            BudgetPriority,
            strict=True,
        ):
            self.assertEqual(int(selector_priority), int(budget_priority))
        source = Path("services/prompt_budget.py").read_text(encoding="utf-8")
        for forbidden in (
            "services.context_relevance",
            "ContextRelevanceSelector",
            "ContextSelectionPlan",
            "ContextPriority",
            "ContextSelectionSource",
        ):
            self.assertNotIn(forbidden, source)

    async def test_p2_primary_survives_after_p3_support_is_removed(self) -> None:
        current = "他剛剛說要去哪？"
        ambient = (
            _ambient(20, "我要去大阪", author_id=200),
            _ambient(21, "大阪今天很熱", author_id=201),
        )
        probe = await self._run(current, ambient_messages=ambient)
        call = probe.budget.calls[0]
        priority_context = self._priority_context(call)
        self.assertEqual(
            tuple(item.priority for item in priority_context.ambient_items),
            (BudgetPriority.P2_DEPENDENCY, BudgetPriority.P3_SUPPORTING),
        )
        primary_total = self._estimate_call(
            call,
            replace(
                priority_context,
                ambient_items=tuple(
                    item
                    for item in priority_context.ambient_items
                    if item.priority is BudgetPriority.P2_DEPENDENCY
                ),
            ),
        )

        pressured = await self._run(
            current,
            ambient_messages=ambient,
            available_input_tokens=primary_total,
        )
        provider_messages = pressured.provider.last_request.conversation_messages
        payload = "\n".join(message.content for message in provider_messages)
        self.assertIn("我要去大阪", payload)
        self.assertNotIn("大阪今天很熱", payload)

    async def test_p2_long_range_summary_is_removed_from_provider_prompt(self) -> None:
        summary = ConversationSummary("historical project decision", 8, 2)
        probe = await self._run("What did we discuss earlier?", summary=summary)
        call = probe.budget.calls[0]
        priority_context = self._priority_context(call)
        self.assertEqual(
            priority_context.summary_option.priority,
            BudgetPriority.P2_DEPENDENCY,
        )
        p0_total = self._estimate_call(
            call, replace(priority_context, summary_option=None)
        )

        pressured = await self._run(
            "What did we discuss earlier?",
            summary=summary,
            available_input_tokens=p0_total,
        )
        request = pressured.provider.last_request
        self.assertNotIn("historical project decision", request.system_prompt)
        self.assertEqual(
            request.system_prompt,
            pressured.budget.calls[0]["priority_context"].summary_option.system_prompt_without_summary,
        )

    async def test_p4_local_summary_fallback_is_removed(self) -> None:
        summary = ConversationSummary("fallback summary", 8, 2)
        probe = await self._run("它能跑嗎？", summary=summary)
        call = probe.budget.calls[0]
        priority_context = self._priority_context(call)
        self.assertEqual(
            priority_context.summary_option.priority,
            BudgetPriority.P4_FALLBACK,
        )
        p0_total = self._estimate_call(
            call, replace(priority_context, summary_option=None)
        )

        pressured = await self._run(
            "它能跑嗎？",
            summary=summary,
            available_input_tokens=p0_total,
        )
        self.assertNotIn("fallback summary", pressured.provider.last_request.system_prompt)

    async def test_required_reply_survives_pressure(self) -> None:
        reply = ReplyContext(30, 200, "RTX 5090 target", "Other")
        probe = await self._run("那功耗呢？", reply_context=reply)
        call = probe.budget.calls[0]
        priority_context = self._priority_context(call)
        mandatory_total = self._estimate_call(call, priority_context)

        pressured = await self._run(
            "那功耗呢？",
            reply_context=reply,
            available_input_tokens=mandatory_total,
        )
        provider_messages = pressured.provider.last_request.conversation_messages
        self.assertEqual(
            sum("RTX 5090 target" in message.content for message in provider_messages),
            1,
        )

    async def test_required_reply_failure_precedes_provider_and_persistence(self) -> None:
        reply = ReplyContext(30, 200, "RTX 5090 target", "Other")
        prior = _formal(10, "prior question", "prior answer")
        probe = await self._run(
            "那功耗呢？", reply_context=reply, formal_messages=prior
        )
        call = probe.budget.calls[0]
        priority_context = self._priority_context(call)
        p0_only = replace(priority_context, reply_item=None)
        p0_total = self._estimate_call(call, p0_only, reply_message=None)

        harness = _make_harness()
        self._set_available_budget(harness, p0_total)
        await harness.manager.replace_state(harness.key, messages=prior, summary=None)
        request = self._request(harness, "那功耗呢？", reply_context=reply)
        with self.assertRaises(RequiredContextBudgetError) as captured:
            await harness.service.chat(request)
        self.assertEqual(
            captured.exception.failure_code,
            "direct_reply_budget_unsatisfiable",
        )
        self.assertEqual(harness.provider.calls, 0)
        self.assertEqual(await harness.manager.get_messages(harness.key), prior)

    async def test_p0_evidence_survives_while_p2_context_is_removed(self) -> None:
        ambient = (_ambient(20, "the model-x server", author_id=100),)
        orchestrator = _EvidenceSearchOrchestrator()
        probe = await self._run(
            "那 model-x 呢？",
            ambient_messages=ambient,
            search_orchestrator=orchestrator,
        )
        call = probe.budget.calls[0]
        priority_context = self._priority_context(call)
        p0_total = self._estimate_call(
            call, replace(priority_context, ambient_items=())
        )

        pressured = await self._run(
            "那 model-x 呢？",
            ambient_messages=ambient,
            search_orchestrator=_EvidenceSearchOrchestrator(),
            available_input_tokens=p0_total,
        )
        payload = "\n".join(
            message.content
            for message in pressured.provider.last_request.conversation_messages
        )
        self.assertIn("Verified fixture evidence", payload)
        self.assertNotIn("the model-x server", payload)

    async def test_formal_exchange_is_removed_as_one_atomic_group(self) -> None:
        formal = _formal(70, "trace_id-42 build status", "trace_id-42 passed")
        probe = await self._run(
            "那 trace_id-42 呢？", formal_messages=formal
        )
        call = probe.budget.calls[0]
        priority_context = self._priority_context(call)
        self.assertEqual(len(priority_context.formal_exchange_groups), 1)
        self.assertEqual(len(priority_context.formal_exchange_groups[0].messages), 2)
        p0_total = self._estimate_call(
            call, replace(priority_context, formal_exchange_groups=())
        )

        pressured = await self._run(
            "那 trace_id-42 呢？",
            formal_messages=formal,
            available_input_tokens=p0_total,
        )
        payload = "\n".join(
            message.content
            for message in pressured.provider.last_request.conversation_messages
        )
        self.assertNotIn("trace_id-42 build status", payload)
        self.assertNotIn("trace_id-42 passed", payload)

    async def test_reference_unavailable_marker_is_p0_and_survives(self) -> None:
        outcome = ReplyResolutionOutcome(
            ReplyResolutionStatus.REFERENCE_HTTP_FAILED,
        )
        probe = await self._run(
            "請回答目前問題。", reply_resolution_outcome=outcome
        )
        call = probe.budget.calls[0]
        priority_context = self._priority_context(call)
        self.assertIsNone(priority_context.reply_item)
        self.assertIsNotNone(priority_context.reference_unavailable_message)
        payload = "\n".join(
            message.content for message in probe.provider.last_request.conversation_messages
        )
        self.assertIn("<reply_context_unavailable>", payload)

    async def test_group_preserve_knob_does_not_override_p3_removal(self) -> None:
        current = "他剛剛說要去哪？"
        ambient = (
            _ambient(20, "我要去大阪", author_id=200),
            _ambient(21, "大阪今天很熱", author_id=201),
        )
        probe = await self._run(current, ambient_messages=ambient)
        call = probe.budget.calls[0]
        self.assertEqual(call["preserve_recent_ambient_count"], 2)
        priority_context = self._priority_context(call)
        primary_only = replace(
            priority_context,
            ambient_items=tuple(
                item
                for item in priority_context.ambient_items
                if item.priority is BudgetPriority.P2_DEPENDENCY
            ),
        )
        primary_total = self._estimate_call(call, primary_only)
        pressured = await self._run(
            current,
            ambient_messages=ambient,
            available_input_tokens=primary_total,
        )
        payload = "\n".join(
            message.content
            for message in pressured.provider.last_request.conversation_messages
        )
        self.assertIn("我要去大阪", payload)
        self.assertNotIn("大阪今天很熱", payload)

    async def _run(
        self,
        current_text: str,
        *,
        formal_messages=(),
        ambient_messages=(),
        reply_context=None,
        reply_resolution_outcome=ReplyResolutionOutcome(
            ReplyResolutionStatus.NO_REFERENCE
        ),
        summary=None,
        search_orchestrator=None,
        available_input_tokens: int | None = None,
    ):
        harness = _make_harness(search_orchestrator=search_orchestrator)
        if available_input_tokens is not None:
            self._set_available_budget(harness, available_input_tokens)
        await harness.manager.replace_state(
            harness.key,
            messages=tuple(formal_messages),
            summary=summary,
        )
        request = self._request(
            harness,
            current_text,
            ambient_messages=tuple(ambient_messages),
            reply_context=reply_context,
            reply_resolution_outcome=reply_resolution_outcome,
        )
        await harness.service.chat(request)
        return harness

    @staticmethod
    def _request(
        harness,
        current_text: str,
        *,
        ambient_messages=(),
        reply_context=None,
        reply_resolution_outcome=ReplyResolutionOutcome(
            ReplyResolutionStatus.NO_REFERENCE
        ),
    ) -> ChatRequest:
        return ChatRequest(
            harness.key,
            harness.identity,
            current_text,
            ambient_messages=tuple(ambient_messages),
            reply_context=reply_context,
            reply_resolution_outcome=reply_resolution_outcome,
            source_message_id=9000,
            source_message_occurred_at_utc=_NOW,
        )

    @staticmethod
    def _set_available_budget(harness, available_input_tokens: int) -> None:
        settings = harness.budget._settings
        harness.budget._settings = replace(
            settings,
            max_prompt_tokens=(
                available_input_tokens + settings.reserved_output_tokens
            ),
        )

    @staticmethod
    def _priority_context(call: dict[str, object]) -> PriorityBudgetContext:
        context = call["priority_context"]
        assert isinstance(context, PriorityBudgetContext)
        return context

    @staticmethod
    def _estimate_call(
        call: dict[str, object],
        context: PriorityBudgetContext,
        *,
        reply_message=...,
    ) -> int:
        estimator = _LengthEstimator()
        system_prompt = (
            context.summary_option.system_prompt_with_summary
            if context.summary_option is not None
            else (
                call["priority_context"].summary_option.system_prompt_without_summary
                if call["priority_context"].summary_option is not None
                else call["system_prompt"]
            )
        )
        formatted_ambient = AmbientContextFormatter().format(
            tuple(item.message for item in context.ambient_items),
            current_requester_id=call["current_requester_id"],
        )
        selected_reply = (
            call["reply_context_message"] if reply_message is ... else reply_message
        )
        messages = tuple(
            message
            for group in context.formal_exchange_groups
            for message in group.messages
        )
        if formatted_ambient is not None:
            messages = (*messages, formatted_ambient)
        if selected_reply is not None:
            messages = (*messages, selected_reply)
        evidence = call["evidence_context_message"]
        if evidence is not None:
            messages = (*messages, evidence)
        return (
            estimator.estimate_text(system_prompt)
            + estimator.estimate_messages(messages)
            + estimator.estimate_text(call["user_message"])
        )


if __name__ == "__main__":
    unittest.main()
