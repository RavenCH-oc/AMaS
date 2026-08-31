"""SQLite contract tests for guild-scoped resonance persistence."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from services.persona.resonance_models import (
    ResonanceActorType,
    ResonanceOperation,
)
from services.persona.runtime_context import IdentityType
from services.persona.sqlite_resonance_repository import (
    RESONANCE_SCHEMA_VERSION,
    ResonanceDataIntegrityError,
    ResonanceIdentityMismatchError,
    ResonanceNoChangeError,
    ResonanceRepositoryError,
    ResonanceRevisionConflictError,
    SQLiteResonanceRepository,
)


class SQLiteResonanceRepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self._temporary_directory.name) / "persona.sqlite3"
        self.repository = SQLiteResonanceRepository(self.database_path)
        self.repository.initialize()

    def tearDown(self) -> None:
        self.repository.close()
        self._temporary_directory.cleanup()

    def _rows(self, statement: str) -> list[sqlite3.Row]:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        try:
            return connection.execute(statement).fetchall()
        finally:
            connection.close()

    def _write(self, statement: str, parameters: tuple[object, ...] = ()) -> None:
        connection = sqlite3.connect(self.database_path)
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute(statement, parameters)
            connection.commit()
        finally:
            connection.close()

    def _valid_future_event_values(
        self,
        *,
        event_id: str = "event-2",
        identity_type: str = "HUMAN",
        previous_value: int | None = 50,
        new_value: int = 50,
        revision: int = 2,
        operation: str = "ADMIN_SET",
        actor_type: str = "ADMIN",
        actor_user_id: str | None = "30",
        reason_code: str = "FUTURE_TEST",
    ) -> tuple[object, ...]:
        return (
            event_id,
            "10",
            "20",
            identity_type,
            operation,
            previous_value,
            new_value,
            revision,
            actor_type,
            actor_user_id,
            reason_code,
            datetime.now(UTC).isoformat(),
        )

    @staticmethod
    def _event_insert_sql() -> str:
        return (
            "INSERT INTO resonance_events("
            "event_id, guild_id, user_id, identity_type, operation, previous_value, "
            "new_value, revision, actor_type, actor_user_id, reason_code, created_at_utc) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )

    def _replace_events_schema_for_validation(
        self,
        *,
        include_revision_check: bool = True,
        include_previous_value_null: bool = True,
    ) -> None:
        """Build a near-v1 events table with one selected invariant omitted."""
        self.repository.close()
        self._write("DROP TABLE resonance_events")
        checks = [
            "CHECK (identity_type IN ('HUMAN', 'AI_BOT'))",
            "CHECK (operation IN ('INITIALIZED', 'ADMIN_SET', 'POLICY_ADJUSTMENT', "
            "'IDENTITY_RECLASSIFIED'))",
            "CHECK (actor_type IN ('SYSTEM', 'ADMIN', 'POLICY'))",
            "CHECK ((identity_type = 'HUMAN' AND new_value BETWEEN 15 AND 80) "
            "OR (identity_type = 'AI_BOT' AND new_value BETWEEN 0 AND 14))",
            (
                "CHECK (previous_value IS NULL OR "
                "(identity_type = 'HUMAN' AND previous_value BETWEEN 15 AND 80) OR "
                "(identity_type = 'AI_BOT' AND previous_value BETWEEN 0 AND 14))"
                if include_previous_value_null
                else "CHECK ((identity_type = 'HUMAN' AND previous_value BETWEEN 15 AND 80) "
                "OR (identity_type = 'AI_BOT' AND previous_value BETWEEN 0 AND 14))"
            ),
            "CHECK (length(trim(event_id)) > 0)",
            "CHECK (length(trim(reason_code)) > 0)",
            "CHECK (operation != 'INITIALIZED' OR (identity_type = 'HUMAN' "
            "AND previous_value IS NULL AND revision = 1 AND actor_type = 'SYSTEM' "
            "AND actor_user_id IS NULL AND reason_code = 'DEFAULT_HUMAN_PROFILE'))",
        ]
        if include_revision_check:
            checks.insert(5, "CHECK (revision >= 1)")
        self._write(
            "CREATE TABLE resonance_events ("
            "event_id TEXT NOT NULL PRIMARY KEY, guild_id TEXT NOT NULL, user_id TEXT NOT NULL, "
            "identity_type TEXT NOT NULL, operation TEXT NOT NULL, previous_value INTEGER, "
            "new_value INTEGER NOT NULL, revision INTEGER NOT NULL, actor_type TEXT NOT NULL, "
            "actor_user_id TEXT, reason_code TEXT NOT NULL, created_at_utc TEXT NOT NULL, "
            "UNIQUE (guild_id, user_id, revision), "
            "FOREIGN KEY (guild_id, user_id, identity_type) "
            "REFERENCES resonance_profiles(guild_id, user_id, identity_type), "
            + ", ".join(checks)
            + ")"
        )
        self._write(
            "CREATE INDEX idx_resonance_events_profile_created "
            "ON resonance_events(guild_id, user_id, created_at_utc)"
        )

    def test_empty_database_creates_schema_v3_with_content_free_tables(self) -> None:
        self.assertEqual(self.repository.schema_version(), RESONANCE_SCHEMA_VERSION)
        tables = {row["name"] for row in self._rows("SELECT name FROM sqlite_master WHERE type = 'table'")}
        self.assertTrue(
            {
                "resonance_profiles",
                "resonance_events",
                "resonance_relationship_evaluation_states",
            }.issubset(tables)
        )
        indexes = {row["name"] for row in self._rows("SELECT name FROM sqlite_master WHERE type = 'index'")}
        self.assertIn("idx_resonance_events_profile_created", indexes)
        profile_indexes = self._rows("PRAGMA index_list(resonance_profiles)")
        self.assertTrue(
            any(
                tuple(
                    item["name"]
                    for item in self._rows(
                        f"PRAGMA index_info('{index['name']}')"
                    )
                )
                == ("guild_id", "user_id", "identity_type")
                for index in profile_indexes
                if index["unique"]
            )
        )
        profile_columns = {
            row["name"]
            for row in self._rows("PRAGMA table_info(resonance_profiles)")
        }
        event_columns = {
            row["name"]
            for row in self._rows("PRAGMA table_info(resonance_events)")
        }
        relationship_columns = {
            row["name"]
            for row in self._rows(
                "PRAGMA table_info(resonance_relationship_evaluation_states)"
            )
        }
        self.assertEqual(
            relationship_columns,
            {
                "guild_id",
                "user_id",
                "last_evaluated_exchange_id",
                "last_evaluated_at_utc",
            },
        )
        forbidden = {"display_name", "message", "content", "prompt", "metadata_json"}
        self.assertFalse(
            forbidden & (profile_columns | event_columns | relationship_columns)
        )

    def test_v2_database_upgrades_to_v3_relationship_cadence_schema(self) -> None:
        original_profile = self.repository.get_or_create_human_profile("10", "20", 63)
        self.repository.close()
        self._write("DROP INDEX idx_relationship_evaluation_scope_time")
        self._write("DROP TABLE resonance_relationship_evaluation_states")
        self._write("PRAGMA user_version = 2")
        repository = SQLiteResonanceRepository(self.database_path)
        try:
            repository.initialize()
            self.assertEqual(repository.schema_version(), 3)
            self.assertIsNone(repository.get_relationship_evaluation_state("10", "20"))
            self.assertEqual(repository.get_profile("10", "20"), original_profile)
        finally:
            repository.close()

    def test_relationship_evaluation_state_claim_is_content_free_and_replay_safe(self) -> None:
        evaluated_at = datetime(2026, 8, 7, 12, tzinfo=UTC)
        self.assertTrue(
            self.repository.claim_relationship_evaluation(
                guild_id="10",
                user_id="20",
                exchange_id="30",
                evaluated_at_utc=evaluated_at,
            )
        )
        state = self.repository.get_relationship_evaluation_state("10", "20")
        assert state is not None
        self.assertEqual(state.last_evaluated_exchange_id, "30")
        self.assertEqual(state.last_evaluated_at_utc, evaluated_at)
        self.assertFalse(
            self.repository.claim_relationship_evaluation(
                guild_id="10",
                user_id="20",
                exchange_id="30",
                evaluated_at_utc=evaluated_at + timedelta(seconds=1),
            )
        )
        self.assertFalse(
            self.repository.claim_relationship_evaluation(
                guild_id="10",
                user_id="20",
                exchange_id="31",
                evaluated_at_utc=evaluated_at,
            )
        )
        self.assertFalse(
            self.repository.claim_relationship_evaluation(
                guild_id="10",
                user_id="20",
                exchange_id="29",
                evaluated_at_utc=evaluated_at + timedelta(seconds=2),
            )
        )
        self.assertTrue(
            self.repository.claim_relationship_evaluation(
                guild_id="10",
                user_id="20",
                exchange_id="31",
                evaluated_at_utc=evaluated_at + timedelta(seconds=2),
            )
        )
        self.repository.close()
        restarted = SQLiteResonanceRepository(self.database_path)
        try:
            restarted.initialize()
            state = restarted.get_relationship_evaluation_state("10", "20")
            assert state is not None
            self.assertEqual(state.last_evaluated_exchange_id, "31")
            self.assertFalse(
                restarted.claim_relationship_evaluation(
                    guild_id="10",
                    user_id="20",
                    exchange_id="30",
                    evaluated_at_utc=evaluated_at + timedelta(seconds=3),
                )
            )
        finally:
            restarted.close()
            self.repository = SQLiteResonanceRepository(self.database_path)
            self.repository.initialize()
        self.assertEqual(self._rows("SELECT * FROM resonance_profiles"), [])
        self.assertEqual(self._rows("SELECT * FROM resonance_events"), [])

    def test_existing_v1_schema_missing_required_column_fails_fast(self) -> None:
        self.repository.close()
        self._write("DROP TABLE resonance_events")
        self._write("DROP TABLE resonance_profiles")
        self._write(
            "CREATE TABLE resonance_profiles (guild_id TEXT NOT NULL, user_id TEXT NOT NULL, "
            "identity_type TEXT NOT NULL, resonance_value INTEGER NOT NULL, revision INTEGER NOT NULL, "
            "created_at_utc TEXT NOT NULL, PRIMARY KEY (guild_id, user_id), "
            "UNIQUE (guild_id, user_id, identity_type))"
        )
        self._write("PRAGMA user_version = 1")
        repository = SQLiteResonanceRepository(self.database_path)
        try:
            with self.assertRaises(ResonanceRepositoryError):
                repository.initialize()
        finally:
            repository.close()

    def test_existing_v1_schema_missing_required_index_fails_fast(self) -> None:
        self.repository.close()
        self._write("DROP INDEX idx_resonance_events_profile_created")
        repository = SQLiteResonanceRepository(self.database_path)
        try:
            with self.assertRaises(ResonanceRepositoryError):
                repository.initialize()
        finally:
            repository.close()

    def test_existing_v3_schema_missing_relationship_state_index_fails_fast(self) -> None:
        self.repository.close()
        self._write("DROP INDEX idx_relationship_evaluation_scope_time")
        repository = SQLiteResonanceRepository(self.database_path)
        try:
            with self.assertRaises(ResonanceRepositoryError):
                repository.initialize()
        finally:
            repository.close()

    def test_existing_v1_schema_with_wrong_event_foreign_key_fails_fast(self) -> None:
        self.repository.close()
        self._write("DROP TABLE resonance_events")
        self._write(
            "CREATE TABLE resonance_events ("
            "event_id TEXT NOT NULL PRIMARY KEY, guild_id TEXT NOT NULL, user_id TEXT NOT NULL, "
            "identity_type TEXT NOT NULL, operation TEXT NOT NULL, previous_value INTEGER, "
            "new_value INTEGER NOT NULL, revision INTEGER NOT NULL, actor_type TEXT NOT NULL, "
            "actor_user_id TEXT, reason_code TEXT NOT NULL, created_at_utc TEXT NOT NULL, "
            "UNIQUE (guild_id, user_id, revision), "
            "FOREIGN KEY (guild_id, user_id) REFERENCES resonance_profiles(guild_id, user_id), "
            "CHECK (identity_type IN ('HUMAN', 'AI_BOT')), "
            "CHECK (operation IN ('INITIALIZED', 'ADMIN_SET', 'POLICY_ADJUSTMENT', 'IDENTITY_RECLASSIFIED')), "
            "CHECK (actor_type IN ('SYSTEM', 'ADMIN', 'POLICY')), "
            "CHECK (length(trim(event_id)) > 0), CHECK (length(trim(reason_code)) > 0), "
            "CHECK (operation != 'INITIALIZED' OR (previous_value IS NULL AND revision = 1 "
            "AND actor_type = 'SYSTEM' AND actor_user_id IS NULL "
            "AND reason_code = 'DEFAULT_HUMAN_PROFILE')))"
        )
        self._write(
            "CREATE INDEX idx_resonance_events_profile_created "
            "ON resonance_events(guild_id, user_id, created_at_utc)"
        )
        repository = SQLiteResonanceRepository(self.database_path)
        try:
            with self.assertRaises(ResonanceRepositoryError):
                repository.initialize()
        finally:
            repository.close()

    def test_existing_v1_schema_missing_event_revision_check_fails_fast(self) -> None:
        self._replace_events_schema_for_validation(include_revision_check=False)
        repository = SQLiteResonanceRepository(self.database_path)
        try:
            with self.assertRaises(ResonanceRepositoryError):
                repository.initialize()
        finally:
            repository.close()

    def test_existing_v1_schema_missing_nullable_previous_value_semantics_fails_fast(self) -> None:
        self._replace_events_schema_for_validation(include_previous_value_null=False)
        repository = SQLiteResonanceRepository(self.database_path)
        try:
            with self.assertRaises(ResonanceRepositoryError):
                repository.initialize()
        finally:
            repository.close()

    def test_repeated_initialization_is_safe(self) -> None:
        self.repository.initialize()
        self.assertEqual(self.repository.schema_version(), RESONANCE_SCHEMA_VERSION)

    def test_profile_persists_and_initializes_exactly_one_event(self) -> None:
        first = self.repository.get_or_create_human_profile("10", "20", 50)
        second = self.repository.get_or_create_human_profile("10", "20", 50)

        self.assertEqual(first, second)
        self.assertEqual(first.revision, 1)
        self.assertEqual(len(self._rows("SELECT * FROM resonance_profiles")), 1)
        events = self._rows("SELECT * FROM resonance_events")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["operation"], ResonanceOperation.INITIALIZED.value)
        self.assertIsNone(events[0]["previous_value"])
        self.assertEqual(events[0]["new_value"], 50)
        self.assertEqual(events[0]["revision"], 1)
        self.assertEqual(events[0]["actor_type"], ResonanceActorType.SYSTEM.value)
        self.assertIsNone(events[0]["actor_user_id"])
        self.assertEqual(events[0]["reason_code"], "DEFAULT_HUMAN_PROFILE")

    def test_sqlite_rejects_unknown_operation_and_actor_type(self) -> None:
        self.repository.get_or_create_human_profile("10", "20", 50)
        values = self._valid_future_event_values(operation="UNKNOWN")
        with self.assertRaises(sqlite3.IntegrityError):
            self._write(self._event_insert_sql(), values)
        values = self._valid_future_event_values(actor_type="UNKNOWN")
        with self.assertRaises(sqlite3.IntegrityError):
            self._write(self._event_insert_sql(), values)

    def test_sqlite_rejects_event_values_outside_the_identity_range(self) -> None:
        self.repository.get_or_create_human_profile("10", "20", 50)
        with self.assertRaises(sqlite3.IntegrityError):
            self._write(
                self._event_insert_sql(),
                self._valid_future_event_values(new_value=100),
            )

    def test_sqlite_rejects_event_when_profile_identity_does_not_match(self) -> None:
        self.repository.get_or_create_human_profile("10", "20", 50)
        with self.assertRaises(sqlite3.IntegrityError):
            self._write(
                self._event_insert_sql(),
                self._valid_future_event_values(
                    identity_type="AI_BOT", previous_value=7, new_value=7
                ),
            )

    def test_sqlite_rejects_invalid_initialized_event(self) -> None:
        self.repository.get_or_create_human_profile("10", "20", 50)
        values = self._valid_future_event_values(
            operation="INITIALIZED",
            previous_value=None,
            revision=2,
            actor_type="SYSTEM",
            actor_user_id=None,
            reason_code="DEFAULT_HUMAN_PROFILE",
        )
        with self.assertRaises(sqlite3.IntegrityError):
            self._write(self._event_insert_sql(), values)

    def test_sqlite_rejects_ai_bot_initialized_event(self) -> None:
        now = datetime.now(UTC).isoformat()
        self._write(
            "INSERT INTO resonance_profiles VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("10", "20", "AI_BOT", 7, 1, now, now),
        )
        values = self._valid_future_event_values(
            identity_type="AI_BOT",
            operation="INITIALIZED",
            previous_value=None,
            new_value=7,
            revision=1,
            actor_type="SYSTEM",
            actor_user_id=None,
            reason_code="DEFAULT_HUMAN_PROFILE",
        )
        with self.assertRaises(sqlite3.IntegrityError):
            self._write(self._event_insert_sql(), values)

    def test_second_read_does_not_modify_updated_timestamp(self) -> None:
        first = self.repository.get_or_create_human_profile("10", "20", 50)
        second = self.repository.get_or_create_human_profile("10", "20", 68)
        self.assertEqual(second.resonance_value, 50)
        self.assertEqual(first.updated_at_utc, second.updated_at_utc)

    def test_profiles_are_scoped_by_guild_and_user(self) -> None:
        one = self.repository.get_or_create_human_profile("10", "20", 50)
        two = self.repository.get_or_create_human_profile("11", "20", 68)
        three = self.repository.get_or_create_human_profile("10", "21", 80)
        self.assertEqual((one.resonance_value, two.resonance_value, three.resonance_value), (50, 68, 80))
        self.assertEqual(len(self._rows("SELECT * FROM resonance_profiles")), 3)

    def test_invalid_default_value_fails_before_writing(self) -> None:
        with self.assertRaises(ValueError):
            self.repository.get_or_create_human_profile("10", "20", 14)
        self.assertEqual(self._rows("SELECT * FROM resonance_profiles"), [])

    def test_identity_mismatch_fails_closed_without_reclassification(self) -> None:
        now = datetime.now(UTC).isoformat()
        connection = sqlite3.connect(self.database_path)
        try:
            connection.execute(
                "INSERT INTO resonance_profiles VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("10", "20", "AI_BOT", 7, 1, now, now),
            )
            connection.commit()
        finally:
            connection.close()
        with self.assertRaises(ResonanceIdentityMismatchError):
            self.repository.get_or_create_human_profile("10", "20", 50)
        self.assertEqual(self.repository.get_profile("10", "20").identity_type, IdentityType.AI_BOT)  # type: ignore[union-attr]

    def test_corrupt_stored_data_fails_closed(self) -> None:
        now = datetime.now(UTC).isoformat()
        connection = sqlite3.connect(self.database_path)
        try:
            connection.execute(
                "INSERT INTO resonance_profiles VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("10", "20", "HUMAN", 50, 1, now, "not-a-utc-timestamp"),
            )
            connection.commit()
        finally:
            connection.close()
        with self.assertRaises(ResonanceDataIntegrityError):
            self.repository.get_profile("10", "20")

    def test_unknown_schema_version_fails_fast(self) -> None:
        self.repository.close()
        connection = sqlite3.connect(self.database_path)
        try:
            connection.execute("PRAGMA user_version = 4")
            connection.commit()
        finally:
            connection.close()
        repository = SQLiteResonanceRepository(self.database_path)
        try:
            with self.assertRaises(ResonanceRepositoryError):
                repository.initialize()
        finally:
            repository.close()

    def test_initialization_transaction_rolls_back_when_event_insert_fails(self) -> None:
        connection = sqlite3.connect(self.database_path)
        try:
            connection.execute(
                "CREATE TRIGGER reject_resonance_event BEFORE INSERT ON resonance_events "
                "BEGIN SELECT RAISE(ABORT, 'forced event failure'); END"
            )
            connection.commit()
        finally:
            connection.close()
        with self.assertRaises(ResonanceRepositoryError):
            self.repository.get_or_create_human_profile("10", "20", 50)
        self.assertEqual(self._rows("SELECT * FROM resonance_profiles"), [])
        self.assertEqual(self._rows("SELECT * FROM resonance_events"), [])

    def test_two_repository_instances_initialize_once_under_concurrency(self) -> None:
        self.repository.close()
        first = SQLiteResonanceRepository(self.database_path)
        second = SQLiteResonanceRepository(self.database_path)
        try:
            first.initialize()
            second.initialize()
            with ThreadPoolExecutor(max_workers=2) as executor:
                profiles = tuple(
                    executor.map(
                        lambda repository: repository.get_or_create_human_profile("10", "20", 50),
                        (first, second),
                    )
                )
            self.assertEqual(profiles[0], profiles[1])
            self.assertEqual(len(self._rows("SELECT * FROM resonance_profiles")), 1)
            self.assertEqual(len(self._rows("SELECT * FROM resonance_events")), 1)
        finally:
            first.close()
            second.close()

    def test_reopen_keeps_existing_profile(self) -> None:
        self.repository.get_or_create_human_profile("10", "20", 68)
        self.repository.close()
        reopened = SQLiteResonanceRepository(self.database_path)
        try:
            reopened.initialize()
            profile = reopened.get_profile("10", "20")
            assert profile is not None
            self.assertEqual(profile.resonance_value, 68)
        finally:
            reopened.close()

    def test_close_is_idempotent_and_prevents_future_reads(self) -> None:
        self.repository.close()
        self.repository.close()
        with self.assertRaises(ResonanceRepositoryError):
            self.repository.get_profile("10", "20")

    def test_admin_set_creates_profile_and_admin_event_without_initialized_event(self) -> None:
        result = self.repository.set_human_resonance(
            guild_id="10",
            user_id="20",
            new_value=68,
            expected_revision=0,
            actor_user_id="30",
            reason_code="CREATOR_REVIEW",
        )

        self.assertEqual(result.profile.resonance_value, 68)
        self.assertEqual(result.profile.revision, 1)
        self.assertIsNone(result.event.previous_value)
        self.assertEqual(result.event.operation, ResonanceOperation.ADMIN_SET)
        self.assertEqual(result.event.actor_type, ResonanceActorType.ADMIN)
        self.assertEqual(result.event.actor_user_id, "30")
        self.assertEqual(result.event.reason_code, "CREATOR_REVIEW")
        operations = [row["operation"] for row in self._rows("SELECT operation FROM resonance_events")]
        self.assertEqual(operations, ["ADMIN_SET"])

    def test_admin_set_updates_profile_with_optimistic_revision_and_event_chain(self) -> None:
        first = self.repository.set_human_resonance(
            guild_id="10", user_id="20", new_value=50, expected_revision=0,
            actor_user_id="30", reason_code="CREATOR_REVIEW",
        )
        second = self.repository.set_human_resonance(
            guild_id="10", user_id="20", new_value=80, expected_revision=1,
            actor_user_id="30", reason_code="DATA_CORRECTION",
        )

        self.assertEqual(first.event.revision, 1)
        self.assertEqual(second.profile.revision, 2)
        self.assertEqual(second.event.previous_value, 50)
        self.assertEqual(second.event.new_value, 80)
        self.assertEqual(second.event.revision, 2)
        self.assertEqual(self.repository.get_profile("10", "20"), second.profile)

    def test_admin_set_revision_conflicts_and_no_change_leave_state_unchanged(self) -> None:
        created = self.repository.set_human_resonance(
            guild_id="10", user_id="20", new_value=50, expected_revision=0,
            actor_user_id="30", reason_code="CREATOR_REVIEW",
        )
        with self.assertRaises(ResonanceRevisionConflictError) as stale:
            self.repository.set_human_resonance(
                guild_id="10", user_id="20", new_value=68, expected_revision=0,
                actor_user_id="30", reason_code="CREATOR_REVIEW",
            )
        self.assertEqual(stale.exception.expected_revision, 0)
        self.assertEqual(stale.exception.actual_revision, 1)
        with self.assertRaises(ResonanceNoChangeError):
            self.repository.set_human_resonance(
                guild_id="10", user_id="20", new_value=50, expected_revision=1,
                actor_user_id="30", reason_code="CREATOR_REVIEW",
            )
        profile = self.repository.get_profile("10", "20")
        assert profile is not None
        self.assertEqual(profile.revision, 1)
        self.assertEqual(profile.updated_at_utc, created.profile.updated_at_utc)
        self.assertEqual(len(self.repository.list_events(guild_id="10", user_id="20", limit=20)), 1)

    def test_admin_set_missing_profile_requires_expected_revision_zero(self) -> None:
        with self.assertRaises(ResonanceRevisionConflictError) as conflict:
            self.repository.set_human_resonance(
                guild_id="10", user_id="20", new_value=50, expected_revision=1,
                actor_user_id="30", reason_code="CREATOR_REVIEW",
            )
        self.assertEqual(conflict.exception.expected_revision, 1)
        self.assertIsNone(conflict.exception.actual_revision)
        self.assertIsNone(self.repository.get_profile("10", "20"))

    def test_admin_set_validates_human_range_actor_and_reason(self) -> None:
        invalid_requests = (
            dict(new_value=14, expected_revision=0, actor_user_id="30", reason_code="CREATOR_REVIEW"),
            dict(new_value=81, expected_revision=0, actor_user_id="30", reason_code="CREATOR_REVIEW"),
            dict(new_value=50, expected_revision=-1, actor_user_id="30", reason_code="CREATOR_REVIEW"),
            dict(new_value=50, expected_revision=0, actor_user_id="0030", reason_code="CREATOR_REVIEW"),
            dict(new_value=50, expected_revision=0, actor_user_id="30", reason_code="FREE_TEXT"),
        )
        for request in invalid_requests:
            with self.subTest(request=request), self.assertRaises(ValueError):
                self.repository.set_human_resonance(guild_id="10", user_id="20", **request)
        self.assertEqual(self._rows("SELECT * FROM resonance_profiles"), [])

    def test_admin_set_identity_mismatch_fails_closed(self) -> None:
        now = datetime.now(UTC).isoformat()
        self._write(
            "INSERT INTO resonance_profiles VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("10", "20", "AI_BOT", 7, 1, now, now),
        )
        with self.assertRaises(ResonanceIdentityMismatchError):
            self.repository.set_human_resonance(
                guild_id="10", user_id="20", new_value=50, expected_revision=1,
                actor_user_id="30", reason_code="CREATOR_REVIEW",
            )
        self.assertEqual(self.repository.get_profile("10", "20").identity_type, IdentityType.AI_BOT)  # type: ignore[union-attr]

    def test_admin_set_rolls_back_profile_update_when_event_insert_fails(self) -> None:
        self.repository.set_human_resonance(
            guild_id="10", user_id="20", new_value=50, expected_revision=0,
            actor_user_id="30", reason_code="CREATOR_REVIEW",
        )
        self._write(
            "CREATE TRIGGER reject_admin_event BEFORE INSERT ON resonance_events "
            "BEGIN SELECT RAISE(ABORT, 'forced event failure'); END"
        )
        with self.assertRaises(ResonanceRepositoryError):
            self.repository.set_human_resonance(
                guild_id="10", user_id="20", new_value=68, expected_revision=1,
                actor_user_id="30", reason_code="DATA_CORRECTION",
            )
        profile = self.repository.get_profile("10", "20")
        assert profile is not None
        self.assertEqual((profile.resonance_value, profile.revision), (50, 1))
        self.assertEqual(len(self.repository.list_events(guild_id="10", user_id="20", limit=20)), 1)

    def test_two_repository_instances_competing_first_admin_set_produce_one_revision(self) -> None:
        self.repository.close()
        first = SQLiteResonanceRepository(self.database_path)
        second = SQLiteResonanceRepository(self.database_path)
        first.initialize()
        second.initialize()
        try:
            def set_once(repository: SQLiteResonanceRepository):
                try:
                    return repository.set_human_resonance(
                        guild_id="10", user_id="20", new_value=50, expected_revision=0,
                        actor_user_id="30", reason_code="CREATOR_REVIEW",
                    )
                except ResonanceRevisionConflictError:
                    return None

            with ThreadPoolExecutor(max_workers=2) as executor:
                results = tuple(executor.map(set_once, (first, second)))
            self.assertEqual(sum(result is not None for result in results), 1)
            self.assertEqual(len(self._rows("SELECT * FROM resonance_profiles")), 1)
            self.assertEqual(len(self._rows("SELECT * FROM resonance_events")), 1)
        finally:
            first.close()
            second.close()

    def test_list_events_is_bounded_descending_and_guild_scoped(self) -> None:
        self.repository.set_human_resonance(
            guild_id="10", user_id="20", new_value=50, expected_revision=0,
            actor_user_id="30", reason_code="CREATOR_REVIEW",
        )
        self.repository.set_human_resonance(
            guild_id="10", user_id="20", new_value=68, expected_revision=1,
            actor_user_id="30", reason_code="DATA_CORRECTION",
        )
        self.repository.set_human_resonance(
            guild_id="11", user_id="20", new_value=80, expected_revision=0,
            actor_user_id="30", reason_code="CREATOR_REVIEW",
        )
        events = self.repository.list_events(guild_id="10", user_id="20", limit=1)
        self.assertEqual(tuple(event.revision for event in events), (2,))
        self.assertEqual(len(self.repository.list_events(guild_id="11", user_id="20", limit=20)), 1)
        for invalid_limit in (0, 21):
            with self.subTest(limit=invalid_limit), self.assertRaises(ValueError):
                self.repository.list_events(guild_id="10", user_id="20", limit=invalid_limit)

    def test_invalid_admin_set_sql_row_fails_closed_when_read_as_an_event_model(self) -> None:
        self.repository.get_or_create_human_profile("10", "20", 50)
        self._write(
            self._event_insert_sql(),
            self._valid_future_event_values(
                operation="ADMIN_SET",
                actor_type="ADMIN",
                actor_user_id="30",
                reason_code="FREE_TEXT",
                previous_value=50,
                new_value=68,
                revision=2,
            ),
        )

        with self.assertRaises(ResonanceDataIntegrityError):
            self.repository.list_events(guild_id="10", user_id="20", limit=20)

    def test_invalid_policy_adjustment_sql_row_fails_closed_when_read_as_an_event_model(self) -> None:
        self.repository.get_or_create_human_profile("10", "20", 50)
        self._write(
            self._event_insert_sql(),
            self._valid_future_event_values(
                event_id=str(uuid4()),
                operation="POLICY_ADJUSTMENT",
                actor_type="POLICY",
                actor_user_id=None,
                reason_code="POLICY:FREE_TEXT",
                previous_value=50,
                new_value=68,
                revision=2,
            ),
        )

        with self.assertRaises(ResonanceDataIntegrityError):
            self.repository.list_events(guild_id="10", user_id="20", limit=20)

    def test_admin_set_result_validation_happens_before_commit_and_rolls_back(self) -> None:
        first = self.repository.set_human_resonance(
            guild_id="10", user_id="20", new_value=50, expected_revision=0,
            actor_user_id="30", reason_code="CREATOR_REVIEW",
        )
        with patch(
            "services.persona.sqlite_resonance_repository.ResonanceMutationResult",
            side_effect=ValueError("forced result validation failure"),
        ):
            with self.assertRaises(ResonanceRepositoryError):
                self.repository.set_human_resonance(
                    guild_id="10", user_id="20", new_value=68, expected_revision=1,
                    actor_user_id="30", reason_code="DATA_CORRECTION",
                )

        profile = self.repository.get_profile("10", "20")
        assert profile is not None
        self.assertEqual(profile, first.profile)
        self.assertEqual(len(self.repository.list_events(guild_id="10", user_id="20", limit=20)), 1)

    def test_two_repository_instances_competing_update_only_commit_one_revision(self) -> None:
        first_result = self.repository.set_human_resonance(
            guild_id="10", user_id="20", new_value=50, expected_revision=0,
            actor_user_id="30", reason_code="CREATOR_REVIEW",
        )
        self.repository.close()
        first = SQLiteResonanceRepository(self.database_path)
        second = SQLiteResonanceRepository(self.database_path)
        first.initialize()
        second.initialize()
        try:
            def update_once(repository: SQLiteResonanceRepository, value: int):
                try:
                    return repository.set_human_resonance(
                        guild_id="10", user_id="20", new_value=value, expected_revision=1,
                        actor_user_id="30", reason_code="DATA_CORRECTION",
                    )
                except ResonanceRevisionConflictError:
                    return None

            with ThreadPoolExecutor(max_workers=2) as executor:
                results = tuple(executor.map(
                    lambda arguments: update_once(*arguments),
                    ((first, 68), (second, 80)),
                ))
            self.assertEqual(sum(result is not None for result in results), 1)
            profile = first.get_profile("10", "20")
            assert profile is not None
            self.assertEqual(profile.revision, first_result.profile.revision + 1)
            self.assertIn(profile.resonance_value, (68, 80))
            events = first.list_events(guild_id="10", user_id="20", limit=20)
            self.assertEqual(tuple(event.revision for event in events), (2, 1))
        finally:
            first.close()
            second.close()
