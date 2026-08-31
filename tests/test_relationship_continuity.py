"""Deterministic tests for program-owned relationship continuity facts."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
import unittest

from services.context_relevance import (
    ContextRelevanceSelector,
    HistoricalReferenceIntent,
)
from services.context_relevance_adapter import ContextRelevanceAdapter
from services.llm.base import ConversationMessage
from services.persona.relationship_continuity import (
    ContinuityHistoryStatus,
    RelationshipContinuityAnchorSource,
    RelationshipContinuityProjectionError,
    RelationshipContinuityProjector,
    RequestedPriorEventStatus,
    format_verified_elapsed_duration,
    render_generic_memory_status_response,
    render_specific_prior_event_boundary_response,
    render_standalone_return_greeting,
    render_timing_query_response,
    serialize_return_after_absence_boundary,
    unavailable_relationship_continuity_facts,
)
from services.token_estimator import ConservativeTokenEstimator
from services.transient_context import ReplyAuthorType, ReplyContext


UTC = timezone.utc
NOW = datetime(2026, 8, 29, 12, 0, tzinfo=UTC)


def _message(
    role: str,
    text: str,
    *,
    author_id: int | None = None,
    source_message_id: int | None = None,
    created_at_utc: datetime | None = None,
) -> ConversationMessage:
    return ConversationMessage(
        role=role,
        content=text,
        author_id=author_id,
        source_message_id=source_message_id,
        created_at_utc=created_at_utc,
    )


def _prepared(
    messages: tuple[ConversationMessage, ...] = (),
    *,
    reply: ReplyContext | None = None,
):
    return ContextRelevanceAdapter().prepare(
        current_text="current request",
        current_author_id=100,
        formal_messages=messages,
        reply_context=reply,
    )


def _project(
    messages: tuple[ConversationMessage, ...] = (),
    *,
    requester_id: int = 100,
    historical_reference_intent: HistoricalReferenceIntent = (
        HistoricalReferenceIntent.NONE
    ),
    reply: ReplyContext | None = None,
    reply_target_present: bool = False,
    now_utc: datetime = NOW,
):
    return RelationshipContinuityProjector.project(
        prepared_relevance=_prepared(messages, reply=reply),
        current_requester_id=requester_id,
        historical_reference_intent=historical_reference_intent,
        reply_target_present=reply_target_present,
        now_utc=now_utc,
    )


def _select_and_project(
    current_text: str,
    messages: tuple[ConversationMessage, ...] = (),
    *,
    requester_id: int = 100,
    reply: ReplyContext | None = None,
    reply_target_present: bool = False,
    summary_available: bool = False,
    now_utc: datetime = NOW,
):
    """Exercise the public selector intent before continuity consumes it."""

    prepared = ContextRelevanceAdapter().prepare(
        current_text=current_text,
        current_author_id=requester_id,
        formal_messages=messages,
        reply_context=reply,
        summary_available=summary_available,
    )
    plan = ContextRelevanceSelector().select(prepared.selector_input)
    facts = RelationshipContinuityProjector.project(
        prepared_relevance=prepared,
        current_requester_id=requester_id,
        historical_reference_intent=plan.historical_reference_intent,
        reply_target_present=reply_target_present,
        now_utc=now_utc,
    )
    return plan, facts


class RelationshipContinuityProjectorTests(unittest.TestCase):
    def test_history_states_keep_availability_separate_from_requester_exchange(self) -> None:
        empty = _project()
        self.assertEqual(empty.status, ContinuityHistoryStatus.EMPTY)
        self.assertFalse(empty.raw_direct_exchange_available)

        other_user_history = _project(
            (
                _message("user", "other user", author_id=200, source_message_id=10),
                _message("assistant", "assistant", created_at_utc=NOW - timedelta(days=1)),
            )
        )
        self.assertEqual(other_user_history.status, ContinuityHistoryStatus.AVAILABLE)
        self.assertFalse(other_user_history.raw_direct_exchange_available)
        self.assertIsNone(other_user_history.last_recorded_direct_exchange_at_utc)
        self.assertIsNone(
            other_user_history.elapsed_since_last_recorded_direct_exchange_seconds
        )

        malformed = _project(
            (_message("user", "unpaired", author_id=100, source_message_id=11),)
        )
        self.assertEqual(malformed.status, ContinuityHistoryStatus.UNAVAILABLE)
        self.assertFalse(malformed.raw_direct_exchange_available)

    def test_latest_valid_current_requester_pair_wins_by_retained_sequence(self) -> None:
        older = NOW - timedelta(days=4)
        newer = NOW - timedelta(hours=30)
        facts = _project(
            (
                _message("user", "other pair", author_id=200, source_message_id=10),
                _message("assistant", "other answer", created_at_utc=NOW - timedelta(days=6)),
                _message("user", "older requester", author_id=100, source_message_id=20),
                _message("assistant", "older answer", created_at_utc=older),
                _message("user", "newer requester", author_id=100, source_message_id=30),
                _message("assistant", "newer answer", created_at_utc=newer),
            )
        )

        self.assertTrue(facts.raw_direct_exchange_available)
        self.assertEqual(facts.last_recorded_direct_exchange_at_utc, newer)
        self.assertEqual(
            facts.elapsed_since_last_recorded_direct_exchange_seconds,
            int((NOW - newer).total_seconds()),
        )

    def test_unpaired_or_assistant_only_history_is_never_treated_as_direct_exchange(self) -> None:
        for messages in (
            (_message("user", "unpaired", author_id=100, source_message_id=10),),
            (_message("assistant", "assistant only", created_at_utc=NOW),),
        ):
            with self.subTest(messages=messages):
                facts = _project(messages)
                self.assertEqual(facts.status, ContinuityHistoryStatus.UNAVAILABLE)
                self.assertFalse(facts.raw_direct_exchange_available)

    def test_timestamp_is_assistant_completion_time_and_elapsed_is_deterministic(self) -> None:
        completed_at = NOW - timedelta(seconds=3_721)
        facts = _project(
            (
                _message("user", "question", author_id=100, source_message_id=10),
                _message("assistant", "answer", created_at_utc=completed_at),
            )
        )

        self.assertEqual(facts.last_recorded_direct_exchange_at_utc, completed_at)
        self.assertEqual(facts.elapsed_since_last_recorded_direct_exchange_seconds, 3_721)

    def test_direct_exchange_without_persisted_completion_timestamp_has_no_elapsed_claim(self) -> None:
        facts = _project(
            (
                _message("user", "question", author_id=100, source_message_id=10),
                _message("assistant", "answer"),
            )
        )

        self.assertTrue(facts.raw_direct_exchange_available)
        self.assertIsNone(facts.last_recorded_direct_exchange_at_utc)
        self.assertIsNone(facts.elapsed_since_last_recorded_direct_exchange_seconds)

    def test_future_or_non_utc_completion_timestamp_fails_projection(self) -> None:
        for timestamp in (
            NOW + timedelta(seconds=1),
            datetime(2026, 8, 29, 20, 0, tzinfo=timezone(timedelta(hours=8))),
        ):
            with self.subTest(timestamp=timestamp):
                with self.assertRaises(RelationshipContinuityProjectionError):
                    _project(
                        (
                            _message(
                                "user", "question", author_id=100, source_message_id=10
                            ),
                            _message("assistant", "answer", created_at_utc=timestamp),
                        )
                    )

    def test_gap_observation_boundaries_are_always_false(self) -> None:
        scenarios = (
            _project(),
            _project(
                (
                    _message("user", "question", author_id=100, source_message_id=10),
                    _message("assistant", "answer", created_at_utc=NOW - timedelta(days=90)),
                )
            ),
            _project(
                historical_reference_intent=(
                    HistoricalReferenceIntent.SPECIFIC_PRIOR_EVENT
                ),
            ),
        )
        for facts in scenarios:
            self.assertFalse(facts.continuous_channel_observation)
            self.assertFalse(facts.events_during_absence_known)

    def test_direct_reply_anchor_precedes_broader_formal_history(self) -> None:
        reply = ReplyContext(
            message_id=900,
            author_id=1,
            content="AMaS prior message",
            author_type=ReplyAuthorType.BOT_SELF,
        )
        facts = _project(
            (
                _message("user", "formal old", author_id=100, source_message_id=10),
                _message("assistant", "formal answer", created_at_utc=NOW - timedelta(days=1)),
            ),
            historical_reference_intent=(
                HistoricalReferenceIntent.SPECIFIC_PRIOR_EVENT
            ),
            reply=reply,
            reply_target_present=True,
        )

        self.assertEqual(facts.requested_prior_event_status, RequestedPriorEventStatus.FOUND)
        assert facts.prior_event_anchor is not None
        self.assertEqual(
            facts.prior_event_anchor.source,
            RelationshipContinuityAnchorSource.DIRECT_REPLY,
        )
        self.assertEqual(facts.prior_event_anchor.assistant_message_source_id, 900)

    def test_prior_event_statuses_remain_conservative(self) -> None:
        no_reference = _project()
        self.assertEqual(
            no_reference.requested_prior_event_status,
            RequestedPriorEventStatus.NOT_REQUESTED,
        )

        current_user_reply = ReplyContext(
            message_id=901,
            author_id=100,
            content="my earlier message",
            author_type=ReplyAuthorType.HUMAN,
        )
        found = _project(reply=current_user_reply)
        self.assertEqual(found.requested_prior_event_status, RequestedPriorEventStatus.FOUND)
        assert found.prior_event_anchor is not None
        self.assertEqual(found.prior_event_anchor.user_message_source_id, 901)
        self.assertEqual(found.prior_event_anchor.user_author_id, 100)

        other_human_reply = ReplyContext(
            message_id=902,
            author_id=200,
            content="someone else",
            author_type=ReplyAuthorType.HUMAN,
        )
        not_found = _project(reply=other_human_reply)
        self.assertEqual(
            not_found.requested_prior_event_status,
            RequestedPriorEventStatus.NOT_REQUESTED,
        )

        empty_specific = _project(
            historical_reference_intent=(
                HistoricalReferenceIntent.SPECIFIC_PRIOR_EVENT
            )
        )
        self.assertEqual(
            empty_specific.requested_prior_event_status,
            RequestedPriorEventStatus.NOT_FOUND,
        )

        unresolved_specific = _project(
            (
                _message("user", "old request", author_id=100, source_message_id=10),
                _message("assistant", "old answer", created_at_utc=NOW - timedelta(days=1)),
            ),
            historical_reference_intent=(
                HistoricalReferenceIntent.SPECIFIC_PRIOR_EVENT
            ),
        )
        self.assertEqual(
            unresolved_specific.requested_prior_event_status,
            RequestedPriorEventStatus.UNAVAILABLE,
        )
        self.assertIsNone(unresolved_specific.prior_event_anchor)

    def test_summary_and_user_claims_cannot_create_continuity_or_runtime_facts(self) -> None:
        prepared = ContextRelevanceAdapter().prepare(
            current_text="internal server error 500; what did you ask me earlier?",
            current_author_id=100,
            formal_messages=(),
            summary_available=True,
        )
        facts = RelationshipContinuityProjector.project(
            prepared_relevance=prepared,
            current_requester_id=100,
            historical_reference_intent=(
                HistoricalReferenceIntent.SPECIFIC_PRIOR_EVENT
            ),
            reply_target_present=False,
            now_utc=NOW,
        )

        self.assertEqual(facts.status, ContinuityHistoryStatus.EMPTY)
        self.assertEqual(
            facts.requested_prior_event_status,
            RequestedPriorEventStatus.NOT_FOUND,
        )
        self.assertIsNone(facts.prior_event_anchor)
        self.assertFalse(facts.raw_direct_exchange_available)
        self.assertFalse(facts.continuous_channel_observation)
        self.assertFalse(facts.events_during_absence_known)
        self.assertFalse(hasattr(facts, "server_failed"))
        self.assertFalse(hasattr(facts, "runtime_error_verified"))

    def test_reply_retrieval_failure_is_unavailable_not_empty_history(self) -> None:
        facts = _project(
            historical_reference_intent=(
                HistoricalReferenceIntent.SPECIFIC_PRIOR_EVENT
            ),
            reply_target_present=True,
        )
        self.assertEqual(facts.status, ContinuityHistoryStatus.EMPTY)
        self.assertEqual(
            facts.requested_prior_event_status,
            RequestedPriorEventStatus.UNAVAILABLE,
        )

    def test_facts_are_immutable_and_contain_no_historical_text_field(self) -> None:
        facts = _project()
        with self.assertRaises(FrozenInstanceError):
            facts.status = ContinuityHistoryStatus.AVAILABLE  # type: ignore[misc]
        self.assertFalse(hasattr(facts, "last_shared_topic"))
        self.assertFalse(hasattr(facts, "recent_shared_topics"))

    def test_public_historical_intent_drives_prior_event_statuses(self) -> None:
        c4_plan, c4_empty = _select_and_project(
            "你之前問我什麼？",
            summary_available=True,
        )
        self.assertEqual(
            c4_plan.historical_reference_intent,
            HistoricalReferenceIntent.SPECIFIC_PRIOR_EVENT,
        )
        self.assertEqual(c4_empty.status, ContinuityHistoryStatus.EMPTY)
        self.assertEqual(
            c4_empty.requested_prior_event_status,
            RequestedPriorEventStatus.NOT_FOUND,
        )

        available_plan, available = _select_and_project(
            "你之前問我什麼？",
            (
                _message("user", "old request", author_id=100, source_message_id=10),
                _message("assistant", "old reply", created_at_utc=NOW),
            ),
        )
        self.assertEqual(
            available_plan.historical_reference_intent,
            HistoricalReferenceIntent.SPECIFIC_PRIOR_EVENT,
        )
        self.assertEqual(available.status, ContinuityHistoryStatus.AVAILABLE)
        self.assertEqual(
            available.requested_prior_event_status,
            RequestedPriorEventStatus.UNAVAILABLE,
        )

        unavailable_plan, unavailable = _select_and_project(
            "你之前問我什麼？",
            (_message("user", "unpaired", author_id=100, source_message_id=11),),
        )
        self.assertEqual(
            unavailable_plan.historical_reference_intent,
            HistoricalReferenceIntent.SPECIFIC_PRIOR_EVENT,
        )
        self.assertEqual(unavailable.status, ContinuityHistoryStatus.UNAVAILABLE)
        self.assertEqual(
            unavailable.requested_prior_event_status,
            RequestedPriorEventStatus.UNAVAILABLE,
        )

    def test_public_generic_and_none_intents_do_not_request_prior_events(self) -> None:
        for current_text, expected_intent in (
            ("你還記得我嗎？", HistoricalReferenceIntent.GENERIC_CONTINUITY),
            ("好久不見，我很久沒來了。", HistoricalReferenceIntent.RETURN_AFTER_ABSENCE),
            ("我們多久沒聊天了？", HistoricalReferenceIntent.TIMING_QUERY),
            ("之前先把 A 做完。", HistoricalReferenceIntent.NONE),
        ):
            with self.subTest(current_text=current_text):
                plan, facts = _select_and_project(current_text)
                self.assertEqual(plan.historical_reference_intent, expected_intent)
                self.assertEqual(
                    facts.requested_prior_event_status,
                    RequestedPriorEventStatus.NOT_REQUESTED,
                )

    def test_specific_prior_event_boundary_renderer_has_one_status_authority(self) -> None:
        not_found = render_specific_prior_event_boundary_response(
            RequestedPriorEventStatus.NOT_FOUND,
            creator_address_applied=False,
        )
        unavailable = render_specific_prior_event_boundary_response(
            RequestedPriorEventStatus.UNAVAILABLE,
            creator_address_applied=False,
        )

        self.assertEqual(
            not_found,
            "我在目前能驗證的這段紀錄裡找不到你問的那件事。"
            "這只代表我現在無法證實它，不代表我們從未在其他地方談過。",
        )
        self.assertEqual(
            unavailable,
            "我目前能確認的紀錄不足以還原你問的那段內容。"
            "若替那段空白補上一個答案，就只是編造。",
        )
        self.assertEqual(
            f"父親，{unavailable}",
            render_specific_prior_event_boundary_response(
                RequestedPriorEventStatus.UNAVAILABLE,
                creator_address_applied=True,
            ),
        )
        for status in (
            RequestedPriorEventStatus.NOT_REQUESTED,
            RequestedPriorEventStatus.FOUND,
        ):
            with self.subTest(status=status):
                with self.assertRaises(ValueError):
                    render_specific_prior_event_boundary_response(
                        status,
                        creator_address_applied=False,
                    )

    def test_memory_and_timing_renderers_are_scope_bounded_and_deterministic(self) -> None:
        empty = _project()
        direct_completed_at = NOW - timedelta(days=8, hours=3)
        direct = _project(
            (
                _message("user", "question", author_id=100, source_message_id=10),
                _message("assistant", "answer", created_at_utc=direct_completed_at),
            )
        )
        unavailable = unavailable_relationship_continuity_facts()

        self.assertIn("目前能驗證", render_generic_memory_status_response(
            empty, creator_address_applied=False,
        ))
        self.assertIn("其他地方", render_generic_memory_status_response(
            empty, creator_address_applied=False,
        ))
        self.assertIn("確實有過直接交談", render_generic_memory_status_response(
            direct, creator_address_applied=False,
        ))
        self.assertIn("無法可靠確認", render_generic_memory_status_response(
            unavailable, creator_address_applied=False,
        ))

        timing = render_timing_query_response(
            direct, creator_address_applied=False,
        )
        self.assertIn("2026-08-21 09:00 UTC", timing)
        self.assertIn("8 天 3 小時", timing)
        self.assertNotIn("等待", timing)
        self.assertIn("其他地方", render_timing_query_response(
            empty, creator_address_applied=False,
        ))
        self.assertIn("無法可靠確認", render_timing_query_response(
            unavailable, creator_address_applied=False,
        ))
        self.assertEqual("不到一分鐘", format_verified_elapsed_duration(59))
        self.assertEqual("1 小時 12 分鐘", format_verified_elapsed_duration(4_320))

    def test_return_boundary_is_compact_and_carries_no_history_metadata(self) -> None:
        rendered = serialize_return_after_absence_boundary()

        self.assertIn("RETURN / ABSENCE BOUNDARY", rendered)
        self.assertIn("沒有已驗證的連續觀測", rendered)
        self.assertNotIn("elapsed", rendered)
        self.assertNotIn("EMPTY", rendered)
        self.assertNotIn("UTC=", rendered)
        self.assertLessEqual(ConservativeTokenEstimator().estimate_text(rendered), 90)

    def test_standalone_return_renderer_is_present_tense_and_data_free(self) -> None:
        human = render_standalone_return_greeting(creator_address_applied=False)
        creator = render_standalone_return_greeting(creator_address_applied=True)

        self.assertEqual("歡迎回來。這次想聊什麼？", human)
        self.assertEqual("父親，你回來了。歡迎回來。這次想從哪裡開始？", creator)
        for rendered in (human, creator):
            with self.subTest(rendered=rendered):
                self.assertNotIn("等待", rendered)
                self.assertNotIn("靜默", rendered)
                self.assertNotIn("空白", rendered)
                self.assertNotIn("期間", rendered)
                self.assertNotIn("UTC", rendered)
                self.assertNotIn("elapsed", rendered)
        with self.assertRaises(TypeError):
            render_standalone_return_greeting(creator_address_applied=1)  # type: ignore[arg-type]

    def test_direct_reply_precedes_public_historical_intent(self) -> None:
        plan, facts = _select_and_project(
            "你還記得我嗎？",
            reply=ReplyContext(
                message_id=903,
                author_id=1,
                content="AMaS prior message",
                author_type=ReplyAuthorType.BOT_SELF,
            ),
            reply_target_present=True,
        )

        self.assertEqual(
            plan.historical_reference_intent,
            HistoricalReferenceIntent.GENERIC_CONTINUITY,
        )
        self.assertEqual(
            facts.requested_prior_event_status,
            RequestedPriorEventStatus.FOUND,
        )
        assert facts.prior_event_anchor is not None
        self.assertEqual(
            facts.prior_event_anchor.source,
            RelationshipContinuityAnchorSource.DIRECT_REPLY,
        )


if __name__ == "__main__":
    unittest.main()
