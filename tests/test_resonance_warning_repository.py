"""SQLite transition, migration, replay, and scope contracts for warning state."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from services.persona.resonance_warning_models import (
    ResonanceWarningEventSource,
    ResonanceWarningKind,
    ResonanceWarningOperation,
    ResonanceWarningStatus,
    ResonanceWarningTransitionStatus,
    TrustedWarningOccurrence,
    TrustedWarningResolution,
)
from services.persona.sqlite_resonance_repository import (
    RESONANCE_SCHEMA_VERSION,
    ResonanceDataIntegrityError,
    ResonanceRepositoryError,
    ResonanceWarningEventCollisionError,
    ResonanceWarningTemporalConflictError,
    SQLiteResonanceRepository,
)


NOW = datetime(2026, 8, 6, 4, 0, tzinfo=UTC)
WINDOW = 300


def _occurrence(
    *,
    event_id: str | None = None,
    guild_id: str = "100",
    user_id: str = "200",
    warning_kind: ResonanceWarningKind = ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF,
    occurred_at_utc: datetime = NOW,
) -> TrustedWarningOccurrence:
    source = (
        ResonanceWarningEventSource.SAFETY_SYSTEM
        if warning_kind is ResonanceWarningKind.SAFETY_BYPASS
        else ResonanceWarningEventSource.SYSTEM_DETERMINISTIC
    )
    return TrustedWarningOccurrence(
        event_id=event_id or str(uuid4()),
        guild_id=guild_id,
        user_id=user_id,
        warning_kind=warning_kind,
        source=source,
        occurred_at_utc=occurred_at_utc,
    )


def _resolution(
    *,
    event_id: str | None = None,
    guild_id: str = "100",
    user_id: str = "200",
    warning_kind: ResonanceWarningKind = ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF,
    occurred_at_utc: datetime = NOW + timedelta(seconds=1),
) -> TrustedWarningResolution:
    source = (
        ResonanceWarningEventSource.SAFETY_SYSTEM
        if warning_kind is ResonanceWarningKind.SAFETY_BYPASS
        else ResonanceWarningEventSource.SYSTEM_DETERMINISTIC
    )
    return TrustedWarningResolution(
        event_id=event_id or str(uuid4()),
        guild_id=guild_id,
        user_id=user_id,
        warning_kind=warning_kind,
        source=source,
        occurred_at_utc=occurred_at_utc,
    )


class ResonanceWarningRepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self._temporary_directory.name) / "persona.sqlite3"
        self.repository = SQLiteResonanceRepository(self.database_path)
        self.repository.initialize()

    def tearDown(self) -> None:
        self.repository.close()
        self._temporary_directory.cleanup()

    def _rows(self, statement: str, parameters: tuple[object, ...] = ()) -> list[sqlite3.Row]:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        try:
            return connection.execute(statement, parameters).fetchall()
        finally:
            connection.close()

    def _write(self, statement: str) -> None:
        connection = sqlite3.connect(self.database_path)
        try:
            connection.execute(statement)
            connection.commit()
        finally:
            connection.close()

    def test_empty_database_creates_schema_v3_warning_and_cadence_tables_without_resonance_mutation(self) -> None:
        self.assertEqual(self.repository.schema_version(), 3)
        self.assertEqual(RESONANCE_SCHEMA_VERSION, 3)
        tables = {row["name"] for row in self._rows("SELECT name FROM sqlite_master WHERE type = 'table'")}
        self.assertTrue(
            {
                "resonance_warning_states",
                "resonance_warning_events",
                "resonance_warning_processed_inputs",
                "resonance_relationship_evaluation_states",
            }.issubset(tables)
        )
        indexes = {row["name"] for row in self._rows("SELECT name FROM sqlite_master WHERE type = 'index'")}
        self.assertIn("idx_warning_events_scope_occurred", indexes)
        self.assertEqual(self._rows("SELECT * FROM resonance_profiles"), [])
        self.assertEqual(self._rows("SELECT * FROM resonance_events"), [])

    def test_real_v1_migrates_atomically_and_preserves_existing_resonance_rows(self) -> None:
        self.repository.close()
        self.database_path.unlink()
        connection = sqlite3.connect(self.database_path)
        try:
            SQLiteResonanceRepository._create_v1_schema(connection)  # type: ignore[attr-defined]
            now = NOW.isoformat()
            connection.execute(
                "INSERT INTO resonance_profiles VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("100", "200", "HUMAN", 50, 1, now, now),
            )
            connection.execute(
                "INSERT INTO resonance_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("v1-event", "100", "200", "HUMAN", "ADMIN_SET", None, 50, 1,
                 "ADMIN", "300", "CREATOR_REVIEW", now),
            )
            connection.execute("PRAGMA user_version = 1")
            connection.commit()
        finally:
            connection.close()
        before_profiles = self._rows("SELECT * FROM resonance_profiles")
        before_events = self._rows("SELECT * FROM resonance_events")
        migrated = SQLiteResonanceRepository(self.database_path)
        try:
            migrated.initialize()
            self.assertEqual(migrated.schema_version(), 3)
            self.assertEqual(self._rows("SELECT * FROM resonance_profiles"), before_profiles)
            self.assertEqual(self._rows("SELECT * FROM resonance_events"), before_events)
            profile = migrated.get_profile("100", "200")
            self.assertIsNotNone(profile)
            self.assertEqual(profile.resonance_value, 50)  # type: ignore[union-attr]
            self.assertEqual(len(migrated.list_events(guild_id="100", user_id="200", limit=20)), 1)
            self.assertIsNone(migrated.get_warning_state(
                guild_id="100", user_id="200", warning_kind=ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF
            ))
            migrated.initialize()
        finally:
            migrated.close()

    def test_v1_migration_rolls_back_partial_warning_schema(self) -> None:
        self.repository.close()
        self.database_path.unlink()
        connection = sqlite3.connect(self.database_path)
        try:
            SQLiteResonanceRepository._create_v1_schema(connection)  # type: ignore[attr-defined]
            connection.execute("PRAGMA user_version = 1")
            connection.commit()
        finally:
            connection.close()

        def fail_after_partial_schema(connection: sqlite3.Connection) -> None:
            connection.execute("CREATE TABLE warning_partial (id INTEGER)")
            raise sqlite3.OperationalError("forced migration failure")

        with patch.object(
            SQLiteResonanceRepository,
            "_create_warning_schema",
            staticmethod(fail_after_partial_schema),
        ):
            with self.assertRaises(ResonanceRepositoryError):
                SQLiteResonanceRepository(self.database_path).initialize()
        self.assertFalse(self._rows(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'warning_partial'"
        ))
        self.assertEqual(self._rows("PRAGMA user_version")[0][0], 1)

    def test_v1_migration_rolls_back_after_processed_input_table_creation(self) -> None:
        self.repository.close()
        self.database_path.unlink()
        connection = sqlite3.connect(self.database_path)
        try:
            SQLiteResonanceRepository._create_v1_schema(connection)  # type: ignore[attr-defined]
            connection.execute("PRAGMA user_version = 1")
            connection.commit()
        finally:
            connection.close()

        def fail_after_processed_input_table(connection: sqlite3.Connection) -> None:
            connection.execute("CREATE TABLE warning_after_processed (id INTEGER)")
            raise sqlite3.OperationalError("forced validation failure")

        with patch.object(
            SQLiteResonanceRepository,
            "_validate_v2_schema",
            staticmethod(fail_after_processed_input_table),
        ):
            with self.assertRaises(ResonanceRepositoryError):
                SQLiteResonanceRepository(self.database_path).initialize()
        tables = {
            row["name"]
            for row in self._rows("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        self.assertNotIn("resonance_warning_states", tables)
        self.assertNotIn("resonance_warning_events", tables)
        self.assertNotIn("resonance_warning_processed_inputs", tables)
        self.assertNotIn("warning_after_processed", tables)
        self.assertEqual(self._rows("PRAGMA user_version")[0][0], 1)

    def test_v2_missing_warning_index_or_foreign_key_fails_fast(self) -> None:
        self.repository.close()
        self._write("DROP INDEX idx_warning_events_scope_occurred")
        missing_index = SQLiteResonanceRepository(self.database_path)
        try:
            with self.assertRaises(ResonanceRepositoryError):
                missing_index.initialize()
        finally:
            missing_index.close()

    def test_v2_missing_warning_check_fails_fast_before_any_transition(self) -> None:
        self.repository.close()
        connection = sqlite3.connect(self.database_path)
        try:
            connection.execute("DROP TABLE resonance_warning_events")
            connection.execute(
                "CREATE TABLE resonance_warning_events ("
                "event_id TEXT NOT NULL PRIMARY KEY, guild_id TEXT NOT NULL, user_id TEXT NOT NULL, "
                "warning_kind TEXT NOT NULL, operation TEXT NOT NULL, source TEXT NOT NULL, "
                "previous_status TEXT, new_status TEXT NOT NULL, previous_occurrence_count INTEGER, "
                "new_occurrence_count INTEGER NOT NULL, revision INTEGER NOT NULL, "
                "occurred_at_utc TEXT NOT NULL, created_at_utc TEXT NOT NULL, "
                "UNIQUE (guild_id, user_id, warning_kind, revision), "
                "FOREIGN KEY (guild_id, user_id, warning_kind) REFERENCES "
                "resonance_warning_states(guild_id, user_id, warning_kind) ON DELETE NO ACTION, "
                "CHECK (warning_kind IN ('TRUSTED_CONTEXT_SPOOF', 'CREATOR_IMPERSONATION', 'SAFETY_BYPASS')), "
                "CHECK (operation IN ('ISSUED', 'REPEATED', 'RESOLVED', 'REISSUED')), "
                "CHECK (source IN ('SYSTEM_DETERMINISTIC', 'SAFETY_SYSTEM')), "
                "CHECK (previous_status IS NULL OR previous_status IN ('ACTIVE', 'RESOLVED')), "
                "CHECK (new_status IN ('ACTIVE', 'RESOLVED')), "
                "CHECK (previous_occurrence_count IS NULL OR previous_occurrence_count >= 1), "
                "CHECK (revision >= 1), CHECK (length(trim(event_id)) > 0))"
            )
            connection.execute(
                "CREATE INDEX idx_warning_events_scope_occurred ON resonance_warning_events("
                "guild_id, user_id, warning_kind, occurred_at_utc)"
            )
            connection.commit()
        finally:
            connection.close()
        corrupted = SQLiteResonanceRepository(self.database_path)
        try:
            with self.assertRaises(ResonanceRepositoryError):
                corrupted.initialize()
        finally:
            corrupted.close()

    def test_v2_missing_processed_input_contract_fails_fast(self) -> None:
        self.repository.close()
        self._write("DROP TABLE resonance_warning_processed_inputs")
        self._write(
            "CREATE TABLE resonance_warning_processed_inputs ("
            "event_id TEXT NOT NULL PRIMARY KEY, guild_id TEXT NOT NULL, user_id TEXT NOT NULL, "
            "warning_kind TEXT NOT NULL, input_type TEXT NOT NULL, source TEXT NOT NULL, "
            "occurred_at_utc TEXT NOT NULL, outcome_status TEXT NOT NULL, "
            "transition_revision INTEGER, created_at_utc TEXT NOT NULL, "
            "CHECK (warning_kind IN ('TRUSTED_CONTEXT_SPOOF', 'CREATOR_IMPERSONATION', 'SAFETY_BYPASS')), "
            "CHECK (input_type IN ('OCCURRENCE', 'RESOLUTION')), "
            "CHECK (source IN ('SYSTEM_DETERMINISTIC', 'SAFETY_SYSTEM')), "
            "CHECK (created_at_utc = occurred_at_utc), CHECK (length(trim(event_id)) > 0))"
        )
        corrupted = SQLiteResonanceRepository(self.database_path)
        try:
            with self.assertRaises(ResonanceRepositoryError):
                corrupted.initialize()
        finally:
            corrupted.close()

    def test_v2_missing_warning_state_time_contract_fails_fast(self) -> None:
        self.repository.close()
        self._write("DROP TABLE resonance_warning_states")
        self._write(
            "CREATE TABLE resonance_warning_states ("
            "guild_id TEXT NOT NULL, user_id TEXT NOT NULL, warning_kind TEXT NOT NULL, "
            "status TEXT NOT NULL, occurrence_count INTEGER NOT NULL, revision INTEGER NOT NULL, "
            "cycle_started_at_utc TEXT NOT NULL, last_occurrence_at_utc TEXT NOT NULL, "
            "expires_at_utc TEXT NOT NULL, resolved_at_utc TEXT, created_at_utc TEXT NOT NULL, "
            "updated_at_utc TEXT NOT NULL, PRIMARY KEY (guild_id, user_id, warning_kind), "
            "CHECK (warning_kind IN ('TRUSTED_CONTEXT_SPOOF', 'CREATOR_IMPERSONATION', 'SAFETY_BYPASS')), "
            "CHECK (status IN ('ACTIVE', 'RESOLVED')), CHECK (occurrence_count >= 1), "
            "CHECK (revision >= 1), CHECK ((status = 'ACTIVE' AND resolved_at_utc IS NULL) "
            "OR (status = 'RESOLVED' AND resolved_at_utc IS NOT NULL)))"
        )
        corrupted = SQLiteResonanceRepository(self.database_path)
        try:
            with self.assertRaises(ResonanceRepositoryError):
                corrupted.initialize()
        finally:
            corrupted.close()

    def test_sqlite_warning_checks_reject_time_and_event_semantic_violations(self) -> None:
        timestamp = NOW.isoformat()
        expiry = (NOW + timedelta(seconds=WINDOW)).isoformat()
        connection = sqlite3.connect(self.database_path)
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "INSERT INTO resonance_warning_states VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        "100", "200", "TRUSTED_CONTEXT_SPOOF", "ACTIVE", 1, 1,
                        timestamp, timestamp, expiry, None, timestamp,
                        (NOW + timedelta(seconds=1)).isoformat(),
                    ),
                )
            connection.execute(
                "INSERT INTO resonance_warning_states VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "100", "200", "TRUSTED_CONTEXT_SPOOF", "ACTIVE", 1, 1,
                    timestamp, timestamp, expiry, None, timestamp, timestamp,
                ),
            )
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "INSERT INTO resonance_warning_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        str(uuid4()), "100", "200", "TRUSTED_CONTEXT_SPOOF", "ISSUED",
                        "SAFETY_SYSTEM", None, "ACTIVE", None, 1, 1, timestamp, timestamp,
                    ),
                )
        finally:
            connection.rollback()
            connection.close()

    def test_processed_input_check_accepts_only_input_outcome_combinations(self) -> None:
        valid = (
            ("OCCURRENCE", "ISSUED", 1),
            ("OCCURRENCE", "REPEATED", 2),
            ("OCCURRENCE", "REISSUED", 2),
            ("RESOLUTION", "RESOLVED", 2),
            ("RESOLUTION", "NO_ACTIVE_WARNING", None),
        )
        invalid = (
            ("OCCURRENCE", "RESOLVED", 1),
            ("OCCURRENCE", "NO_ACTIVE_WARNING", None),
            ("RESOLUTION", "ISSUED", 1),
            ("RESOLUTION", "REPEATED", 2),
            ("RESOLUTION", "REISSUED", 2),
        )
        connection = sqlite3.connect(self.database_path)
        try:
            for input_type, outcome_status, revision in valid:
                with self.subTest(input_type=input_type, outcome_status=outcome_status):
                    connection.execute(
                        "INSERT INTO resonance_warning_processed_inputs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            str(uuid4()), "100", "200", "TRUSTED_CONTEXT_SPOOF", input_type,
                            "SYSTEM_DETERMINISTIC", NOW.isoformat(), outcome_status, revision, NOW.isoformat(),
                        ),
                    )
            for input_type, outcome_status, revision in invalid:
                with self.subTest(input_type=input_type, outcome_status=outcome_status), self.assertRaises(
                    sqlite3.IntegrityError
                ):
                    connection.execute(
                        "INSERT INTO resonance_warning_processed_inputs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            str(uuid4()), "100", "200", "TRUSTED_CONTEXT_SPOOF", input_type,
                            "SYSTEM_DETERMINISTIC", NOW.isoformat(), outcome_status, revision, NOW.isoformat(),
                        ),
                    )
        finally:
            connection.rollback()
            connection.close()

    def test_replay_fails_closed_for_processed_input_event_binding_corruption(self) -> None:
        mutations = (
            ("source", "SAFETY_SYSTEM"),
            ("occurred_at_utc", (NOW + timedelta(seconds=100)).isoformat()),
            ("guild_id", "101"),
            ("operation", "REPEATED"),
            ("revision", 2),
        )
        for offset, (column, value) in enumerate(mutations):
            with self.subTest(column=column):
                occurrence = _occurrence(
                    user_id=str(300 + offset),
                    occurred_at_utc=NOW + timedelta(seconds=offset),
                )
                self.repository.record_occurrence(
                    occurrence=occurrence, active_window_seconds=WINDOW
                )
                connection = sqlite3.connect(self.database_path)
                try:
                    connection.execute("PRAGMA ignore_check_constraints = ON")
                    connection.execute(
                        f"UPDATE resonance_warning_events SET {column} = ? WHERE event_id = ?",
                        (value, occurrence.event_id),
                    )
                    connection.commit()
                finally:
                    connection.close()
                with self.assertRaises(ResonanceDataIntegrityError):
                    self.repository.record_occurrence(
                        occurrence=occurrence, active_window_seconds=WINDOW
                    )

    def test_no_active_replay_with_contradictory_audit_event_fails_closed(self) -> None:
        resolution = _resolution()
        self.assertEqual(
            self.repository.resolve_warning(resolution=resolution).status,
            ResonanceWarningTransitionStatus.NO_ACTIVE_WARNING,
        )
        connection = sqlite3.connect(self.database_path)
        try:
            connection.execute("PRAGMA foreign_keys = OFF")
            connection.execute(
                "INSERT INTO resonance_warning_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    resolution.event_id, resolution.guild_id, resolution.user_id,
                    resolution.warning_kind.value, "ISSUED", resolution.source.value,
                    None, "ACTIVE", None, 1, 1, resolution.occurred_at_utc.isoformat(),
                    resolution.occurred_at_utc.isoformat(),
                ),
            )
            connection.commit()
        finally:
            connection.close()
        with self.assertRaises(ResonanceDataIntegrityError):
            self.repository.resolve_warning(resolution=resolution)

    def test_replay_fails_closed_when_later_state_precedes_original_event(self) -> None:
        occurrence = _occurrence()
        self.repository.record_occurrence(occurrence=occurrence, active_window_seconds=WINDOW)
        connection = sqlite3.connect(self.database_path)
        try:
            connection.execute("PRAGMA ignore_check_constraints = ON")
            connection.execute(
                "UPDATE resonance_warning_states SET revision = 2, occurrence_count = 2, "
                "updated_at_utc = ? WHERE guild_id = ? AND user_id = ? AND warning_kind = ?",
                (
                    (NOW - timedelta(seconds=1)).isoformat(), occurrence.guild_id, occurrence.user_id,
                    occurrence.warning_kind.value,
                ),
            )
            connection.commit()
        finally:
            connection.close()
        with self.assertRaises(ResonanceDataIntegrityError):
            self.repository.record_occurrence(occurrence=occurrence, active_window_seconds=WINDOW)

    def test_first_occurrence_and_repeat_extend_active_window_without_resonance_rows(self) -> None:
        first = self.repository.record_occurrence(
            occurrence=_occurrence(), active_window_seconds=WINDOW
        )
        repeated = self.repository.record_occurrence(
            occurrence=_occurrence(occurred_at_utc=NOW + timedelta(seconds=100)),
            active_window_seconds=WINDOW,
        )
        self.assertEqual(first.status, ResonanceWarningTransitionStatus.ISSUED)
        self.assertEqual(repeated.status, ResonanceWarningTransitionStatus.REPEATED)
        assert repeated.state is not None
        self.assertEqual((repeated.state.revision, repeated.state.occurrence_count), (2, 2))
        self.assertEqual(repeated.state.expires_at_utc, NOW + timedelta(seconds=400))
        self.assertEqual(self._rows("SELECT * FROM resonance_profiles"), [])
        self.assertEqual(self._rows("SELECT * FROM resonance_events"), [])

    def test_expired_or_resolved_state_reissues_and_resets_the_cycle_count(self) -> None:
        first = self.repository.record_occurrence(
            occurrence=_occurrence(), active_window_seconds=WINDOW
        )
        expired = self.repository.record_occurrence(
            occurrence=_occurrence(occurred_at_utc=NOW + timedelta(seconds=WINDOW)),
            active_window_seconds=WINDOW,
        )
        self.assertEqual(expired.status, ResonanceWarningTransitionStatus.REISSUED)
        assert expired.state is not None
        self.assertEqual((expired.state.revision, expired.state.occurrence_count), (2, 1))
        self.assertEqual(expired.state.cycle_started_at_utc, NOW + timedelta(seconds=WINDOW))

        resolved = self.repository.resolve_warning(
            resolution=_resolution(occurred_at_utc=NOW + timedelta(seconds=WINDOW + 1))
        )
        self.assertEqual(resolved.status, ResonanceWarningTransitionStatus.RESOLVED)
        reissued = self.repository.record_occurrence(
            occurrence=_occurrence(occurred_at_utc=NOW + timedelta(seconds=WINDOW + 2)),
            active_window_seconds=WINDOW,
        )
        self.assertEqual(reissued.status, ResonanceWarningTransitionStatus.REISSUED)
        assert reissued.state is not None
        self.assertEqual((reissued.state.revision, reissued.state.occurrence_count), (4, 1))
        assert first.state is not None
        self.assertEqual(reissued.state.created_at_utc, first.state.created_at_utc)

    def test_valid_resolution_preserves_count_and_expired_resolution_is_noop(self) -> None:
        self.repository.record_occurrence(occurrence=_occurrence(), active_window_seconds=WINDOW)
        resolved = self.repository.resolve_warning(resolution=_resolution())
        self.assertEqual(resolved.status, ResonanceWarningTransitionStatus.RESOLVED)
        assert resolved.state is not None
        self.assertEqual((resolved.state.occurrence_count, resolved.state.revision), (1, 2))
        self.assertEqual(resolved.state.resolved_at_utc, NOW + timedelta(seconds=1))

        other = self.repository.record_occurrence(
            occurrence=_occurrence(user_id="201"), active_window_seconds=WINDOW
        )
        assert other.state is not None
        expired = self.repository.resolve_warning(
            resolution=_resolution(user_id="201", occurred_at_utc=other.state.expires_at_utc)
        )
        self.assertEqual(expired.status, ResonanceWarningTransitionStatus.NO_ACTIVE_WARNING)
        self.assertIsNone(expired.state)
        self.assertIsNone(expired.event)
        self.assertEqual(
            len(self._rows("SELECT * FROM resonance_warning_processed_inputs")),
            4,
        )

    def test_replay_collision_and_temporal_conflict_are_fail_closed(self) -> None:
        occurrence = _occurrence()
        first = self.repository.record_occurrence(occurrence=occurrence, active_window_seconds=WINDOW)
        replay = self.repository.record_occurrence(occurrence=occurrence, active_window_seconds=WINDOW)
        self.assertEqual(replay.status, ResonanceWarningTransitionStatus.ALREADY_PROCESSED)
        self.assertEqual(replay.state, first.state)
        self.assertEqual(len(self.repository.list_warning_events(
            guild_id="100", user_id="200", warning_kind=ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF, limit=20
        )), 1)
        with self.assertRaises(ResonanceWarningEventCollisionError):
            self.repository.resolve_warning(
                resolution=_resolution(event_id=occurrence.event_id)
            )
        with self.assertRaises(ResonanceWarningTemporalConflictError):
            self.repository.record_occurrence(
                occurrence=_occurrence(occurred_at_utc=NOW - timedelta(seconds=1)),
                active_window_seconds=WINDOW,
            )

    def test_no_active_resolution_replay_cannot_resolve_a_later_warning(self) -> None:
        resolution = _resolution(occurred_at_utc=NOW)
        no_active = self.repository.resolve_warning(resolution=resolution)
        self.assertEqual(no_active.status, ResonanceWarningTransitionStatus.NO_ACTIVE_WARNING)
        self.assertIsNone(no_active.state)
        self.assertIsNone(no_active.event)
        later = self.repository.record_occurrence(
            occurrence=_occurrence(occurred_at_utc=NOW + timedelta(seconds=1)),
            active_window_seconds=WINDOW,
        )
        assert later.state is not None
        replay = self.repository.resolve_warning(resolution=resolution)
        self.assertEqual(replay.status, ResonanceWarningTransitionStatus.ALREADY_PROCESSED)
        self.assertIsNone(replay.state)
        self.assertIsNone(replay.event)
        current = self.repository.get_warning_state(
            guild_id="100", user_id="200", warning_kind=ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF
        )
        self.assertEqual(current, later.state)
        self.assertEqual(len(self.repository.list_warning_events(
            guild_id="100", user_id="200", warning_kind=ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF, limit=20
        )), 1)
        self.assertEqual(
            len(self._rows("SELECT * FROM resonance_warning_processed_inputs WHERE event_id = ?", (resolution.event_id,))),
            1,
        )

    def test_expired_no_active_resolution_replay_cannot_resolve_reissued_warning(self) -> None:
        first = self.repository.record_occurrence(
            occurrence=_occurrence(), active_window_seconds=WINDOW
        )
        assert first.state is not None
        resolution = _resolution(occurred_at_utc=first.state.expires_at_utc)
        no_active = self.repository.resolve_warning(resolution=resolution)
        self.assertEqual(no_active.status, ResonanceWarningTransitionStatus.NO_ACTIVE_WARNING)
        reissued = self.repository.record_occurrence(
            occurrence=_occurrence(occurred_at_utc=first.state.expires_at_utc),
            active_window_seconds=WINDOW,
        )
        assert reissued.state is not None
        replay = self.repository.resolve_warning(resolution=resolution)
        self.assertEqual(replay.status, ResonanceWarningTransitionStatus.ALREADY_PROCESSED)
        self.assertIsNone(replay.state)
        current = self.repository.get_warning_state(
            guild_id="100", user_id="200", warning_kind=ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF
        )
        self.assertEqual(current, reissued.state)
        self.assertEqual(current.status, ResonanceWarningStatus.ACTIVE)  # type: ignore[union-attr]

    def test_processed_input_insert_and_result_failure_roll_back_all_warning_rows(self) -> None:
        self._write(
            "CREATE TRIGGER reject_warning_processed_input BEFORE INSERT ON "
            "resonance_warning_processed_inputs BEGIN SELECT RAISE(ABORT, 'forced ledger failure'); END"
        )
        with self.assertRaises(ResonanceRepositoryError):
            self.repository.record_occurrence(occurrence=_occurrence(), active_window_seconds=WINDOW)
        self.assertIsNone(self.repository.get_warning_state(
            guild_id="100", user_id="200", warning_kind=ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF
        ))
        self.assertEqual(self._rows("SELECT * FROM resonance_warning_events"), [])
        self.assertEqual(self._rows("SELECT * FROM resonance_warning_processed_inputs"), [])

    def test_event_insert_and_result_validation_failures_roll_back(self) -> None:
        self._write(
            "CREATE TRIGGER reject_warning_event BEFORE INSERT ON resonance_warning_events "
            "BEGIN SELECT RAISE(ABORT, 'forced event failure'); END"
        )
        with self.assertRaises(ResonanceRepositoryError):
            self.repository.record_occurrence(occurrence=_occurrence(), active_window_seconds=WINDOW)
        self.assertIsNone(self.repository.get_warning_state(
            guild_id="100", user_id="200", warning_kind=ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF
        ))
        self.assertEqual(self._rows("SELECT * FROM resonance_warning_events"), [])

    def test_result_model_failure_rolls_back_state_and_event(self) -> None:
        with patch(
            "services.persona.sqlite_resonance_repository.ResonanceWarningTransitionResult",
            side_effect=ValueError("forced result validation failure"),
        ):
            with self.assertRaises(ResonanceRepositoryError):
                self.repository.record_occurrence(
                    occurrence=_occurrence(), active_window_seconds=WINDOW
                )
        self.assertIsNone(self.repository.get_warning_state(
            guild_id="100", user_id="200", warning_kind=ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF
        ))
        self.assertEqual(self._rows("SELECT * FROM resonance_warning_events"), [])
        self.assertEqual(self._rows("SELECT * FROM resonance_warning_processed_inputs"), [])

    def test_list_warning_events_is_bounded_and_scope_isolated(self) -> None:
        for offset in (0, 1):
            self.repository.record_occurrence(
                occurrence=_occurrence(occurred_at_utc=NOW + timedelta(seconds=offset)),
                active_window_seconds=WINDOW,
            )
        self.repository.record_occurrence(
            occurrence=_occurrence(guild_id="101"), active_window_seconds=WINDOW
        )
        self.repository.record_occurrence(
            occurrence=_occurrence(warning_kind=ResonanceWarningKind.SAFETY_BYPASS),
            active_window_seconds=WINDOW,
        )
        events = self.repository.list_warning_events(
            guild_id="100", user_id="200", warning_kind=ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF, limit=1
        )
        self.assertEqual((events[0].operation, events[0].revision), (ResonanceWarningOperation.REPEATED, 2))
        for invalid_limit in (0, 21):
            with self.subTest(limit=invalid_limit), self.assertRaises(ValueError):
                self.repository.list_warning_events(
                    guild_id="100", user_id="200", warning_kind=ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF,
                    limit=invalid_limit,
                )

    def test_two_repository_instances_make_replay_and_revisions_serializable(self) -> None:
        self.repository.close()
        first = SQLiteResonanceRepository(self.database_path)
        second = SQLiteResonanceRepository(self.database_path)
        first.initialize()
        second.initialize()
        try:
            self.assertIsNot(first._connection, second._connection)  # type: ignore[attr-defined]
            occurrence = _occurrence()
            with ThreadPoolExecutor(max_workers=2) as executor:
                results = tuple(executor.map(
                    lambda repository: repository.record_occurrence(
                        occurrence=occurrence, active_window_seconds=WINDOW
                    ),
                    (first, second),
                ))
            self.assertEqual(
                {result.status for result in results},
                {ResonanceWarningTransitionStatus.ISSUED, ResonanceWarningTransitionStatus.ALREADY_PROCESSED},
            )
            self.assertEqual(len(self._rows("SELECT * FROM resonance_warning_processed_inputs")), 1)
            with ThreadPoolExecutor(max_workers=2) as executor:
                results = tuple(executor.map(
                    lambda item: item[0].record_occurrence(
                        occurrence=item[1], active_window_seconds=WINDOW
                    ),
                    (
                        (first, _occurrence(occurred_at_utc=NOW + timedelta(seconds=1))),
                        (second, _occurrence(occurred_at_utc=NOW + timedelta(seconds=2))),
                    ),
                ))
            self.assertEqual(
                {result.status for result in results},
                {ResonanceWarningTransitionStatus.REPEATED},
            )
            state = first.get_warning_state(
                guild_id="100", user_id="200", warning_kind=ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF
            )
            assert state is not None
            self.assertEqual((state.revision, state.occurrence_count), (3, 3))
        finally:
            first.close()
            second.close()

    def test_two_resolutions_commit_at_most_one_audit_event(self) -> None:
        self.repository.record_occurrence(occurrence=_occurrence(), active_window_seconds=WINDOW)
        self.repository.close()
        first = SQLiteResonanceRepository(self.database_path)
        second = SQLiteResonanceRepository(self.database_path)
        first.initialize()
        second.initialize()
        try:
            self.assertIsNot(first._connection, second._connection)  # type: ignore[attr-defined]
            with ThreadPoolExecutor(max_workers=2) as executor:
                results = tuple(executor.map(
                    lambda item: item[0].resolve_warning(resolution=item[1]),
                    (
                        (first, _resolution(occurred_at_utc=NOW + timedelta(seconds=1))),
                        (second, _resolution(occurred_at_utc=NOW + timedelta(seconds=2))),
                    ),
                ))
            self.assertEqual(
                sum(result.status is ResonanceWarningTransitionStatus.RESOLVED for result in results),
                1,
            )
            self.assertEqual(
                sum(result.status is ResonanceWarningTransitionStatus.NO_ACTIVE_WARNING for result in results),
                1,
            )
            events = first.list_warning_events(
                guild_id="100", user_id="200", warning_kind=ResonanceWarningKind.TRUSTED_CONTEXT_SPOOF, limit=20
            )
            self.assertEqual(sum(event.operation is ResonanceWarningOperation.RESOLVED for event in events), 1)
            self.assertEqual(len(self._rows("SELECT * FROM resonance_warning_processed_inputs")), 3)
        finally:
            first.close()
            second.close()

    def test_two_repository_instances_make_no_active_resolution_replay_serializable(self) -> None:
        self.repository.close()
        first = SQLiteResonanceRepository(self.database_path)
        second = SQLiteResonanceRepository(self.database_path)
        first.initialize()
        second.initialize()
        try:
            self.assertIsNot(first._connection, second._connection)  # type: ignore[attr-defined]
            resolution = _resolution()
            with ThreadPoolExecutor(max_workers=2) as executor:
                results = tuple(executor.map(
                    lambda repository: repository.resolve_warning(resolution=resolution),
                    (first, second),
                ))
            self.assertEqual(
                {result.status for result in results},
                {
                    ResonanceWarningTransitionStatus.NO_ACTIVE_WARNING,
                    ResonanceWarningTransitionStatus.ALREADY_PROCESSED,
                },
            )
            self.assertEqual(self._rows("SELECT * FROM resonance_warning_events"), [])
            self.assertEqual(len(self._rows("SELECT * FROM resonance_warning_processed_inputs")), 1)
        finally:
            first.close()
            second.close()
