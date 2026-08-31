"""Executable SC1-4C-B strict adapter and data-contract tests."""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime
import inspect
from pathlib import Path
import unittest

from services.context_relevance_adapter import (
    ContextPlanMappingError,
    ContextRelevanceAdapter,
    FormalHistoryStatus,
)
from services.context_relevance import ContextRelevanceSelector
from services.llm.base import ConversationMessage
from services.transient_context import AmbientMessage, ReplyContext


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ID = 1_000_000_000_000_000_001


def _message(
    role: str,
    content: str,
    *,
    author_id: int | None = None,
    source_message_id: int | None = None,
    author_display_name: str | None = None,
    created_at_utc: datetime | None = None,
) -> ConversationMessage:
    return ConversationMessage(
        role=role,
        content=content,
        author_id=author_id,
        source_message_id=source_message_id,
        author_display_name=author_display_name,
        created_at_utc=created_at_utc,
    )


def _user(
    source_message_id: int | None = SOURCE_ID,
    *,
    author_id: int | None = 100,
    content: str = "question",
    display_name: str | None = "requester",
) -> ConversationMessage:
    return _message(
        "user",
        content,
        author_id=author_id,
        source_message_id=source_message_id,
        author_display_name=display_name,
        created_at_utc=datetime(2026, 8, 20, tzinfo=UTC),
    )


def _assistant(content: str = "answer") -> ConversationMessage:
    return _message(
        "assistant",
        content,
        created_at_utc=datetime(2026, 8, 20, 0, 0, 1, tzinfo=UTC),
    )


def _ambient(
    message_id: int,
    *,
    author_id: int = 200,
    content: str = "ambient",
) -> AmbientMessage:
    return AmbientMessage(
        message_id=message_id,
        author_id=author_id,
        author_display_name=str(author_id),
        content=content,
        created_at=datetime(2026, 8, 20, tzinfo=UTC),
    )


def _prepare(**kwargs: object):
    defaults: dict[str, object] = {
        "current_text": "current request",
        "current_author_id": 999,
    }
    defaults.update(kwargs)
    return ContextRelevanceAdapter().prepare(**defaults)  # type: ignore[arg-type]


class ValidFormalExchangeAdapterTests(unittest.TestCase):
    def test_creator_return_self_reference_authority_is_typed(self) -> None:
        prepared = _prepare(
            current_text="父親消失了一陣子，現在回來了。幫我解釋 tuple。",
            creator_return_self_reference_allowed=True,
        )
        plan = ContextRelevanceSelector().select(prepared.selector_input)
        self.assertTrue(plan.return_after_absence_present)
        self.assertFalse(plan.return_is_standalone)

        untrusted = _prepare(
            current_text="父親消失了一陣子，現在回來了。幫我解釋 tuple。"
        )
        untrusted_plan = ContextRelevanceSelector().select(untrusted.selector_input)
        self.assertFalse(untrusted_plan.return_after_absence_present)

    def test_valid_pair_uses_fixed_identity_and_position_contract(self) -> None:
        prepared = _prepare(formal_messages=(_user(), _assistant()))

        self.assertEqual(prepared.formal_history_status, FormalHistoryStatus.AVAILABLE)
        self.assertEqual(len(prepared.selector_input.formal_exchanges), 1)
        exchange = prepared.selector_input.formal_exchanges[0]
        self.assertEqual(exchange.exchange_id, f"formal-exchange:{SOURCE_ID}")
        self.assertEqual(exchange.user_candidate_id, f"discord-message:{SOURCE_ID}")
        self.assertEqual(
            exchange.assistant_candidate_id, f"formal-assistant-for:{SOURCE_ID}"
        )
        self.assertEqual(exchange.user_text, "question")
        self.assertEqual(exchange.assistant_text, "answer")
        self.assertEqual(exchange.user_author_id, 100)
        self.assertEqual(exchange.position, SOURCE_ID)
        self.assertEqual(prepared.formal_message_count, 2)

    def test_multi_author_pairs_preserve_historical_authors(self) -> None:
        first_id = SOURCE_ID
        second_id = SOURCE_ID + 100
        prepared = _prepare(
            current_author_id=300,
            formal_messages=(
                _user(first_id, author_id=100, content="A asks"),
                _assistant("A answer"),
                _user(second_id, author_id=200, content="B asks"),
                _assistant("B answer"),
            ),
        )

        exchanges = prepared.selector_input.formal_exchanges
        self.assertEqual(len(exchanges), 2)
        self.assertEqual(tuple(item.user_author_id for item in exchanges), (100, 200))
        self.assertEqual(tuple(item.position for item in exchanges), (first_id, second_id))
        self.assertEqual(len({item.exchange_id for item in exchanges}), 2)
        self.assertEqual(prepared.selector_input.current_author_id, 300)

    def test_raw_content_and_pair_bindings_are_preserved(self) -> None:
        user = _user(content="  exact question  ")
        assistant = _assistant("  exact answer  ")
        prepared = _prepare(formal_messages=(user, assistant))

        exchange = prepared.selector_input.formal_exchanges[0]
        self.assertEqual(exchange.user_text, "  exact question  ")
        self.assertEqual(exchange.assistant_text, "  exact answer  ")
        self.assertIs(
            prepared.formal_pair_for(exchange.exchange_id)[0],  # type: ignore[index]
            user,
        )
        self.assertIs(
            prepared.formal_pair_for(exchange.exchange_id)[1],  # type: ignore[index]
            assistant,
        )
        self.assertIsNone(prepared.formal_pair_for("formal-exchange:missing"))

    def test_empty_history_is_distinct_from_unavailable(self) -> None:
        prepared = _prepare(formal_messages=())

        self.assertEqual(prepared.formal_history_status, FormalHistoryStatus.EMPTY)
        self.assertEqual(prepared.selector_input.formal_exchanges, ())
        self.assertEqual(prepared.formal_bindings, ())
        self.assertEqual(prepared.formal_message_count, 0)


class MalformedFormalHistoryFailClosedTests(unittest.TestCase):
    def test_malformed_role_and_orphan_matrix_fails_closed(self) -> None:
        cases = {
            "single_user": (_user(),),
            "single_assistant": (_assistant(),),
            "leading_assistant": (_assistant(), _user()),
            "consecutive_users": (_user(), _user(SOURCE_ID + 1)),
            "consecutive_assistants": (_assistant(), _assistant()),
            "valid_pair_orphan_tail": (_user(), _assistant(), _user(SOURCE_ID + 1)),
            "orphan_prefix_valid_pair": (_assistant(), _user(), _assistant()),
            "assistant_user_assistant": (_assistant(), _user(), _assistant()),
        }

        for name, messages in cases.items():
            with self.subTest(name=name):
                prepared = _prepare(formal_messages=messages)
                self.assertEqual(
                    prepared.formal_history_status,
                    FormalHistoryStatus.UNAVAILABLE_MALFORMED,
                )
                self.assertEqual(prepared.selector_input.formal_exchanges, ())
                self.assertEqual(prepared.formal_bindings, ())

    def test_blank_member_content_fails_closed(self) -> None:
        for messages in (
            (_user(content=" "), _assistant()),
            (_user(), _assistant("\t")),
        ):
            with self.subTest(messages=messages):
                prepared = _prepare(formal_messages=messages)
                self.assertEqual(
                    prepared.formal_history_status,
                    FormalHistoryStatus.UNAVAILABLE_MALFORMED,
                )
                self.assertEqual(prepared.selector_input.formal_exchanges, ())

    def test_missing_user_identity_fails_closed(self) -> None:
        for user in (
            _user(None),
            _user(0),
            _user(-1),
            _user(author_id=None),
            _user(author_id=0),
        ):
            with self.subTest(user=user):
                prepared = _prepare(formal_messages=(user, _assistant()))
                self.assertEqual(
                    prepared.formal_history_status,
                    FormalHistoryStatus.UNAVAILABLE_MISSING_IDENTITY,
                )
                self.assertEqual(prepared.selector_input.formal_exchanges, ())
                self.assertEqual(prepared.formal_bindings, ())

    def test_invalid_pair_followed_by_valid_pair_is_not_salvaged(self) -> None:
        prepared = _prepare(
            formal_messages=(
                _user(None),
                _assistant("invalid answer"),
                _user(SOURCE_ID + 1),
                _assistant("valid answer"),
            )
        )

        self.assertEqual(
            prepared.formal_history_status,
            FormalHistoryStatus.UNAVAILABLE_MISSING_IDENTITY,
        )
        self.assertEqual(prepared.selector_input.formal_exchanges, ())
        self.assertEqual(prepared.formal_bindings, ())

    def test_duplicate_formal_user_source_id_fails_closed(self) -> None:
        prepared = _prepare(
            formal_messages=(
                _user(SOURCE_ID, content="first"),
                _assistant("first answer"),
                _user(SOURCE_ID, content="second"),
                _assistant("second answer"),
            )
        )

        self.assertEqual(
            prepared.formal_history_status,
            FormalHistoryStatus.UNAVAILABLE_DUPLICATE_IDENTITY,
        )
        self.assertEqual(prepared.selector_input.formal_exchanges, ())
        self.assertEqual(prepared.formal_bindings, ())


class StableIdentityAndChronologyTests(unittest.TestCase):
    def test_formal_and_ambient_same_discord_source_share_candidate_id(self) -> None:
        prepared = _prepare(
            formal_messages=(_user(SOURCE_ID), _assistant()),
            ambient_messages=(_ambient(SOURCE_ID),),
        )

        formal_id = prepared.selector_input.formal_exchanges[0].user_candidate_id
        ambient_id = prepared.selector_input.ambient_candidates[0].candidate_id
        self.assertEqual(formal_id, f"discord-message:{SOURCE_ID}")
        self.assertEqual(ambient_id, formal_id)

    def test_formal_and_ambient_positions_share_snowflake_domain(self) -> None:
        newer = SOURCE_ID + 500
        prepared = _prepare(
            formal_messages=(_user(SOURCE_ID), _assistant()),
            ambient_messages=(_ambient(newer),),
        )

        formal_position = prepared.selector_input.formal_exchanges[0].position
        ambient_position = prepared.selector_input.ambient_candidates[0].position
        self.assertEqual(formal_position, SOURCE_ID)
        self.assertEqual(ambient_position, newer)
        self.assertGreater(ambient_position, formal_position)

    def test_ambient_input_order_does_not_define_chronology(self) -> None:
        older = _ambient(SOURCE_ID + 10, content="older")
        newer = _ambient(SOURCE_ID + 20, content="newer")
        prepared = _prepare(ambient_messages=(newer, older))

        self.assertEqual(
            tuple(item.position for item in prepared.selector_input.ambient_candidates),
            (older.message_id, newer.message_id),
        )


class AmbientAndReplyAdapterTests(unittest.TestCase):
    def test_valid_ambient_and_reply_create_stable_bindings(self) -> None:
        ambient = _ambient(SOURCE_ID + 1, author_id=200, content="ambient raw")
        reply = ReplyContext(
            message_id=SOURCE_ID + 2,
            author_id=300,
            content="reply raw",
        )
        prepared = _prepare(
            ambient_messages=(ambient,),
            reply_context=reply,
            summary_available=True,
        )

        ambient_candidate = prepared.selector_input.ambient_candidates[0]
        self.assertEqual(ambient_candidate.candidate_id, f"discord-message:{SOURCE_ID + 1}")
        self.assertEqual(ambient_candidate.text, "ambient raw")
        self.assertEqual(ambient_candidate.author_id, 200)
        self.assertIs(prepared.ambient_for(ambient_candidate.candidate_id), ambient)
        self.assertIsNone(prepared.ambient_for("discord-message:missing"))

        direct_reply = prepared.selector_input.direct_reply
        self.assertIsNotNone(direct_reply)
        self.assertEqual(direct_reply.candidate_id, f"discord-message:{SOURCE_ID + 2}")
        self.assertEqual(direct_reply.text, "reply raw")
        self.assertEqual(direct_reply.author_id, 300)
        self.assertIs(prepared.reply_for(direct_reply.candidate_id), reply)
        self.assertIsNone(prepared.reply_for("discord-message:missing"))
        self.assertTrue(prepared.selector_input.summary_available)
        self.assertFalse(prepared.reply_dropped)

    def test_no_reply_produces_no_reply_candidate_or_binding(self) -> None:
        prepared = _prepare(reply_context=None)

        self.assertIsNone(prepared.selector_input.direct_reply)
        self.assertIsNone(prepared.reply_binding)
        self.assertFalse(prepared.reply_dropped)

    def test_invalid_ambient_items_are_dropped_without_fabricated_ids(self) -> None:
        valid = _ambient(SOURCE_ID + 1)
        invalid = (
            _ambient(0),
            _ambient(-1),
            _ambient(SOURCE_ID + 2, author_id=0),
            _ambient(SOURCE_ID + 3, content=" "),
        )
        prepared = _prepare(ambient_messages=(valid, *invalid))

        self.assertEqual(
            prepared.selector_input.ambient_candidates[0].candidate_id,
            f"discord-message:{valid.message_id}",
        )
        self.assertEqual(len(prepared.selector_input.ambient_candidates), 1)
        self.assertEqual(prepared.ambient_input_count, 5)
        self.assertEqual(prepared.ambient_dropped_count, 4)

    def test_exact_duplicate_ambient_identity_is_deduplicated(self) -> None:
        message = _ambient(SOURCE_ID + 1)
        prepared = _prepare(ambient_messages=(message, message))

        self.assertEqual(len(prepared.selector_input.ambient_candidates), 1)
        self.assertEqual(prepared.ambient_dropped_count, 1)

    def test_conflicting_duplicate_ambient_identity_is_dropped_whole(self) -> None:
        first = _ambient(SOURCE_ID + 1, content="first")
        conflicting = _ambient(SOURCE_ID + 1, content="conflicting")
        prepared = _prepare(ambient_messages=(first, conflicting))

        self.assertEqual(prepared.selector_input.ambient_candidates, ())
        self.assertEqual(prepared.ambient_bindings, ())
        self.assertEqual(prepared.ambient_dropped_count, 2)

    def test_invalid_reply_is_dropped_as_optional_source(self) -> None:
        for reply in (
            ReplyContext(message_id=0, author_id=100, content="reply"),
            ReplyContext(message_id=SOURCE_ID, author_id=0, content="reply"),
            ReplyContext(message_id=SOURCE_ID, author_id=100, content=" "),
        ):
            with self.subTest(reply=reply):
                prepared = _prepare(reply_context=reply)
                self.assertIsNone(prepared.selector_input.direct_reply)
                self.assertIsNone(prepared.reply_binding)
                self.assertTrue(prepared.reply_dropped)


class RestartEquivalentDerivationTests(unittest.TestCase):
    def test_persisted_field_equivalent_input_derives_same_identity(self) -> None:
        pre_restart_user = _user(
            SOURCE_ID,
            author_id=100,
            content="question",
            display_name="requester",
        )
        pre_restart_assistant = _assistant("answer")
        restored_user = ConversationMessage(
            role=pre_restart_user.role,
            content=pre_restart_user.content,
            author_id=pre_restart_user.author_id,
            author_display_name=pre_restart_user.author_display_name,
            source_message_id=pre_restart_user.source_message_id,
            created_at_utc=pre_restart_user.created_at_utc,
        )
        restored_assistant = ConversationMessage(
            role=pre_restart_assistant.role,
            content=pre_restart_assistant.content,
            author_id=pre_restart_assistant.author_id,
            author_display_name=pre_restart_assistant.author_display_name,
            source_message_id=pre_restart_assistant.source_message_id,
            created_at_utc=pre_restart_assistant.created_at_utc,
        )

        before = _prepare(formal_messages=(pre_restart_user, pre_restart_assistant))
        after = _prepare(formal_messages=(restored_user, restored_assistant))
        before_exchange = before.selector_input.formal_exchanges[0]
        after_exchange = after.selector_input.formal_exchanges[0]
        self.assertEqual(before_exchange.exchange_id, after_exchange.exchange_id)
        self.assertEqual(
            before_exchange.user_candidate_id, after_exchange.user_candidate_id
        )
        self.assertEqual(
            before_exchange.assistant_candidate_id,
            after_exchange.assistant_candidate_id,
        )
        self.assertEqual(before_exchange.position, after_exchange.position)


class PlanApplicationTests(unittest.TestCase):
    def test_selected_formal_pair_maps_to_exact_raw_messages(self) -> None:
        raw = (
            _user(10, content="trace_id-42 build status"),
            _assistant("trace_id-42 passed"),
        )
        prepared = _prepare(
            current_text="那 trace_id-42 呢？",
            formal_messages=raw,
        )
        plan = ContextRelevanceSelector().select(prepared.selector_input)

        applied = prepared.apply_plan(plan)

        self.assertEqual(applied.formal_messages, raw)
        self.assertIs(applied.formal_messages[0], raw[0])
        self.assertIs(applied.formal_messages[1], raw[1])
        self.assertEqual(applied.ambient_messages, ())
        self.assertIsNone(applied.reply_context)
        self.assertFalse(applied.include_summary)

    def test_selected_ambient_maps_to_exact_raw_message(self) -> None:
        raw = _ambient(20, content="Mac mini antecedent")
        prepared = _prepare(
            current_text="它能跑嗎？",
            ambient_messages=(raw,),
        )
        plan = ContextRelevanceSelector().select(prepared.selector_input)

        applied = prepared.apply_plan(plan)

        self.assertEqual(applied.formal_messages, ())
        self.assertEqual(applied.ambient_messages, (raw,))
        self.assertIs(applied.ambient_messages[0], raw)

    def test_unknown_or_mismatched_selected_ids_fail_closed(self) -> None:
        formal_prepared = _prepare(
            current_text="那 trace_id-42 呢？",
            formal_messages=(
                _user(10, content="trace_id-42 build status"),
                _assistant("trace_id-42 passed"),
            ),
        )
        formal_plan = ContextRelevanceSelector().select(
            formal_prepared.selector_input
        )
        unknown_formal = replace(
            formal_plan,
            selected_formal_exchange_ids=("formal-exchange:999",),
        )
        wrong_position = replace(
            formal_plan,
            selected_formal_exchange_positions=(999,),
        )

        ambient_prepared = _prepare(
            current_text="它能跑嗎？",
            ambient_messages=(_ambient(20, content="antecedent"),),
        )
        ambient_plan = ContextRelevanceSelector().select(
            ambient_prepared.selector_input
        )
        unknown_ambient = replace(
            ambient_plan,
            selected_ambient_candidate_ids=("discord-message:999",),
        )

        for prepared, plan in (
            (formal_prepared, unknown_formal),
            (formal_prepared, wrong_position),
            (ambient_prepared, unknown_ambient),
        ):
            with self.subTest(plan=plan):
                with self.assertRaises(ContextPlanMappingError):
                    prepared.apply_plan(plan)

    def test_unknown_reply_and_unavailable_summary_fail_closed(self) -> None:
        reply_prepared = _prepare(
            current_text="那功耗呢？",
            reply_context=ReplyContext(30, 200, "RTX 5090 target"),
        )
        reply_plan = ContextRelevanceSelector().select(reply_prepared.selector_input)
        unknown_reply = replace(
            reply_plan,
            reply_candidate_id="discord-message:999",
        )
        with self.assertRaises(ContextPlanMappingError):
            reply_prepared.apply_plan(unknown_reply)

        summary_plan = ContextRelevanceSelector().select(
            _prepare(
                current_text="What did we discuss earlier?",
                summary_available=True,
            ).selector_input
        )
        unavailable = _prepare(current_text="What did we discuss earlier?")
        with self.assertRaises(ContextPlanMappingError):
            unavailable.apply_plan(summary_plan)


class AdapterIsolationTests(unittest.TestCase):
    def test_prepared_result_and_bindings_are_frozen_and_slotted(self) -> None:
        prepared = _prepare(
            formal_messages=(_user(), _assistant()),
            ambient_messages=(_ambient(SOURCE_ID + 1),),
            reply_context=ReplyContext(
                message_id=SOURCE_ID + 2,
                author_id=200,
                content="reply",
            ),
        )

        with self.assertRaises(FrozenInstanceError):
            prepared.formal_history_status = FormalHistoryStatus.EMPTY  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            prepared.formal_bindings[0].exchange_id = "changed"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            prepared.ambient_bindings[0].candidate_id = "changed"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            prepared.reply_binding.candidate_id = "changed"  # type: ignore[union-attr,misc]
        self.assertFalse(hasattr(prepared, "__dict__"))

    def test_adapter_is_synchronous_and_does_not_execute_selector(self) -> None:
        source_path = ROOT / "services" / "context_relevance_adapter.py"
        source = source_path.read_text(encoding="utf-8")
        tree = ast.parse(source)

        self.assertFalse(inspect.iscoroutinefunction(ContextRelevanceAdapter.prepare))
        self.assertFalse(any(isinstance(node, ast.AsyncFunctionDef) for node in ast.walk(tree)))
        self.assertFalse(any(isinstance(node, ast.Await) for node in ast.walk(tree)))
        self.assertNotIn("ContextRelevanceSelector", source)
        self.assertNotIn(".select(", source)

    def test_adapter_has_no_forbidden_dependency_or_io_surface(self) -> None:
        source_path = ROOT / "services" / "context_relevance_adapter.py"
        source = source_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        imports = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in node.names
        }
        forbidden_fragments = (
            "chat_service",
            "prompt_budget",
            "prompt_builder",
            "persistence",
            "sqlite",
            "provider",
            "discord",
            "requests",
            "httpx",
            "aiohttp",
        )

        self.assertFalse(
            any(fragment in name for name in imports for fragment in forbidden_fragments)
        )
        self.assertFalse(
            any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "open"
                for node in ast.walk(tree)
            )
        )
        self.assertFalse(
            any(
                isinstance(node, (ast.Assign, ast.AnnAssign))
                and isinstance(
                    node.value,
                    (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp),
                )
                for node in tree.body
            )
        )

    def test_adapter_runtime_wiring_is_confined_to_authorized_chat_service_seam(
        self,
    ) -> None:
        authorized_source = (ROOT / "services/chat_service.py").read_text(
            encoding="utf-8"
        )
        for dynamic_import_escape in ("importlib.import_module", "__import__("):
            self.assertNotIn(dynamic_import_escape, authorized_source)

        for relative_path in (
            "services/prompt_budget.py",
            "services/prompt_builder.py",
            "services/context_manager.py",
            "services/context_provenance.py",
            "services/conversation_formatter.py",
            "handlers/ambient_context_loader.py",
            "handlers/message_chat.py",
            "main.py",
        ):
            with self.subTest(path=relative_path):
                source = (ROOT / relative_path).read_text(encoding="utf-8")
                self.assertNotIn("context_relevance_adapter", source)
                self.assertNotIn("ContextRelevanceAdapter", source)

    def test_ambient_loader_excludes_bot_authors(self) -> None:
        source = (ROOT / "handlers" / "ambient_context_loader.py").read_text(
            encoding="utf-8"
        )
        self.assertIn('getattr(author, "bot", False)', source)


if __name__ == "__main__":
    unittest.main()
