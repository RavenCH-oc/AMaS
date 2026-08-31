"""Dedicated SQLite repository for content-free, guild-scoped resonance state."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from services.persona.resonance_models import (
    ResonanceAdminReasonCode,
    ResonanceActorType,
    ResonanceEvent,
    ResonanceMutationResult,
    ResonanceOperation,
    ResonanceProfile,
    validate_discord_decimal_id,
)
from services.persona.resonance_policy_application import (
    ResonancePolicyApplicationResult,
    ResonancePolicyApplicationStatus,
    ResonancePolicySignalCollisionError,
    ResonancePolicyTemporalConflictError,
)
from services.persona.resonance_policy_engine import (
    ResonancePolicyEngine,
    requested_delta_for_signal_type,
)
from services.persona.resonance_policy_models import (
    ResonancePolicyDecision,
    ResonancePolicyDecisionReason,
    ResonancePolicyHistory,
    ResonancePolicyProposal,
    ResonancePolicySignal,
    validate_policy_utc_datetime,
)
from services.persona.resonance_policy_reason_codec import encode_policy_reason_code
from services.persona.resonance_warning_models import (
    ResonanceWarningEvent,
    ResonanceWarningEventSource,
    ResonanceWarningKind,
    ResonanceWarningOperation,
    ResonanceWarningState,
    ResonanceWarningStatus,
    ResonanceWarningTransitionResult,
    ResonanceWarningTransitionStatus,
    TrustedWarningOccurrence,
    TrustedWarningResolution,
)
from services.persona.resonance_relationship_evaluator import RelationshipEvaluationState
from services.persona.runtime_context import IdentityType

if TYPE_CHECKING:
    from services.persona.resonance_freeze_service import ResonanceFreezeService


# The persona database contains resonance, warning, and content-free cadence state.
RESONANCE_SCHEMA_VERSION = 3


class ResonanceRepositoryError(RuntimeError):
    """Base error for safe, fail-closed resonance persistence failures."""


class ResonanceIdentityMismatchError(ResonanceRepositoryError):
    """Raised when an existing profile identity cannot be safely reclassified."""


class ResonanceDataIntegrityError(ResonanceRepositoryError):
    """Raised when stored rows do not satisfy the immutable model contract."""


class ResonanceRevisionConflictError(ResonanceRepositoryError):
    """Raised when an optimistic HUMAN profile revision cannot be applied."""

    def __init__(self, *, expected_revision: int, actual_revision: int | None) -> None:
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision
        super().__init__("The resonance profile revision no longer matches the requested revision.")


class ResonanceNoChangeError(ResonanceRepositoryError):
    """Raised when an admin set request would not change a HUMAN profile."""


class ResonanceWarningEventCollisionError(ResonanceRepositoryError):
    """Raised when a warning event ID is already bound to another trusted event."""


class ResonanceWarningTemporalConflictError(ResonanceRepositoryError):
    """Raised when a warning transition would move one scope backwards in time."""


class SQLiteResonanceRepository:
    """Own one SQLite connection and atomically initialize HUMAN profiles.

    This repository never accepts display names, message content, prompts, or
    arbitrary metadata.  Its narrow API intentionally exposes no mutation
    operation beyond controlled, append-only HUMAN administration.
    """

    def __init__(self, database_path: Path, *, busy_timeout_ms: int = 5_000) -> None:
        if not isinstance(database_path, Path):
            raise TypeError("database_path must be a pathlib.Path.")
        if type(busy_timeout_ms) is not int or busy_timeout_ms <= 0:
            raise ValueError("busy_timeout_ms must be a positive integer.")
        self._database_path = database_path
        self._busy_timeout_ms = busy_timeout_ms
        self._connection: sqlite3.Connection | None = None
        self._lock = threading.RLock()
        self._automatic_mutation_freeze_service: ResonanceFreezeService | None = None
        self._initialized = False
        self._closed = False

    @property
    def database_path(self) -> Path:
        return self._database_path

    def set_automatic_mutation_freeze_service(
        self, service: ResonanceFreezeService | None
    ) -> None:
        """Install the process-global interlock for policy-owned writes only."""
        with self._lock:
            self._automatic_mutation_freeze_service = service

    def initialize(self) -> None:
        """Create, migrate, or validate the released persona schema in one transaction."""
        with self._lock:
            if self._initialized:
                return
            if self._closed:
                raise ResonanceRepositoryError("Resonance repository has been closed.")
            if self._database_path.exists() and self._database_path.is_dir():
                raise ResonanceRepositoryError("Resonance database path points to a directory.")
            try:
                self._database_path.parent.mkdir(parents=True, exist_ok=True)
                connection = self._connect()
                connection.execute("BEGIN IMMEDIATE")
                try:
                    version = int(connection.execute("PRAGMA user_version").fetchone()[0])
                    if version < 0 or version > RESONANCE_SCHEMA_VERSION:
                        raise ResonanceRepositoryError(
                            "Unsupported newer resonance database schema version."
                        )
                    if version == 0:
                        if self._has_user_schema(connection):
                            raise ResonanceRepositoryError(
                                "Cannot migrate a non-empty resonance database with schema version 0."
                            )
                        self._create_v1_schema(connection)
                        self._create_warning_schema(connection)
                        self._create_relationship_evaluation_schema(connection)
                        self._validate_v3_schema(connection)
                        connection.execute(f"PRAGMA user_version = {RESONANCE_SCHEMA_VERSION}")
                    elif version == 1:
                        self._validate_v1_schema(connection)
                        self._create_warning_schema(connection)
                        self._create_relationship_evaluation_schema(connection)
                        self._validate_v3_schema(connection)
                        connection.execute(f"PRAGMA user_version = {RESONANCE_SCHEMA_VERSION}")
                    elif version == 2:
                        self._validate_v2_schema(connection)
                        self._create_relationship_evaluation_schema(connection)
                        self._validate_v3_schema(connection)
                        connection.execute(f"PRAGMA user_version = {RESONANCE_SCHEMA_VERSION}")
                    elif version == RESONANCE_SCHEMA_VERSION:
                        self._validate_v3_schema(connection)
                    connection.commit()
                except Exception:
                    connection.rollback()
                    connection.close()
                    raise
            except (OSError, sqlite3.Error) as error:
                raise ResonanceRepositoryError("Resonance database could not be initialized.") from error
            self._connection = connection
            self._initialized = True

    def close(self) -> None:
        """Close the single local connection idempotently."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            connection = self._connection
            self._connection = None
            if connection is not None:
                connection.close()

    async def aclose(self) -> None:
        """Async-compatible shutdown hook for the existing application lifecycle."""
        self.close()

    def schema_version(self) -> int:
        connection = self._require_connection()
        with self._lock:
            return int(connection.execute("PRAGMA user_version").fetchone()[0])

    def get_profile(self, guild_id: str, user_id: str) -> ResonanceProfile | None:
        guild_id = validate_discord_decimal_id(guild_id, field_name="guild_id")
        user_id = validate_discord_decimal_id(user_id, field_name="user_id")
        connection = self._require_connection()
        with self._lock:
            try:
                row = connection.execute(
                    "SELECT guild_id, user_id, identity_type, resonance_value, revision, "
                    "created_at_utc, updated_at_utc FROM resonance_profiles "
                    "WHERE guild_id = ? AND user_id = ?",
                    (guild_id, user_id),
                ).fetchone()
            except sqlite3.Error as error:
                raise ResonanceRepositoryError("Resonance profile lookup failed.") from error
        return None if row is None else self._profile_from_row(row)

    def get_relationship_evaluation_state(
        self, guild_id: str, user_id: str
    ) -> RelationshipEvaluationState | None:
        """Read one content-free cadence watermark without creating a profile."""
        guild_id = validate_discord_decimal_id(guild_id, field_name="guild_id")
        user_id = validate_discord_decimal_id(user_id, field_name="user_id")
        connection = self._require_connection()
        with self._lock:
            try:
                row = connection.execute(
                    "SELECT guild_id, user_id, last_evaluated_exchange_id, "
                    "last_evaluated_at_utc FROM resonance_relationship_evaluation_states "
                    "WHERE guild_id = ? AND user_id = ?",
                    (guild_id, user_id),
                ).fetchone()
            except sqlite3.Error as error:
                raise ResonanceRepositoryError("Relationship evaluation state lookup failed.") from error
        return None if row is None else self._relationship_state_from_row(row)

    def claim_relationship_evaluation(
        self, *, guild_id: str, user_id: str, exchange_id: str, evaluated_at_utc: datetime
    ) -> bool:
        """Claim automatic relationship cadence under the global freeze interlock."""
        freeze_service = self._automatic_mutation_freeze_service
        if freeze_service is None:
            return self._claim_relationship_evaluation(
                guild_id=guild_id,
                user_id=user_id,
                exchange_id=exchange_id,
                evaluated_at_utc=evaluated_at_utc,
            )
        with freeze_service.automatic_mutation_scope() as automatic_mutation_frozen:
            if automatic_mutation_frozen:
                return False
            return self._claim_relationship_evaluation(
                guild_id=guild_id,
                user_id=user_id,
                exchange_id=exchange_id,
                evaluated_at_utc=evaluated_at_utc,
            )

    def _claim_relationship_evaluation(
        self, *, guild_id: str, user_id: str, exchange_id: str, evaluated_at_utc: datetime
    ) -> bool:
        """Atomically advance one cadence watermark before an evaluator call.

        This stores only Discord scope, an evidence boundary ID, and a UTC timestamp;
        it never creates a resonance profile or audit event.
        """
        guild_id = validate_discord_decimal_id(guild_id, field_name="guild_id")
        user_id = validate_discord_decimal_id(user_id, field_name="user_id")
        exchange_id = validate_discord_decimal_id(exchange_id, field_name="exchange_id")
        validate_policy_utc_datetime(evaluated_at_utc, field_name="evaluated_at_utc")
        connection = self._require_connection()
        with self._lock:
            try:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT guild_id, user_id, last_evaluated_exchange_id, "
                    "last_evaluated_at_utc FROM resonance_relationship_evaluation_states "
                    "WHERE guild_id = ? AND user_id = ?",
                    (guild_id, user_id),
                ).fetchone()
                if row is not None:
                    stored = self._relationship_state_from_row(row)
                    if (
                        int(exchange_id) <= int(stored.last_evaluated_exchange_id)
                        or stored.last_evaluated_at_utc >= evaluated_at_utc
                    ):
                        connection.commit()
                        return False
                connection.execute(
                    "INSERT INTO resonance_relationship_evaluation_states "
                    "(guild_id, user_id, last_evaluated_exchange_id, last_evaluated_at_utc) "
                    "VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(guild_id, user_id) DO UPDATE SET "
                    "last_evaluated_exchange_id = excluded.last_evaluated_exchange_id, "
                    "last_evaluated_at_utc = excluded.last_evaluated_at_utc",
                    (guild_id, user_id, exchange_id, _format_utc(evaluated_at_utc)),
                )
                connection.commit()
                return True
            except (sqlite3.Error, ValueError, TypeError) as error:
                connection.rollback()
                raise ResonanceRepositoryError("Relationship evaluation state update failed.") from error

    def get_or_create_human_profile(
        self, guild_id: str, user_id: str, default_value: int
    ) -> ResonanceProfile:
        guild_id = validate_discord_decimal_id(guild_id, field_name="guild_id")
        user_id = validate_discord_decimal_id(user_id, field_name="user_id")
        if type(default_value) is not int or not 15 <= default_value <= 80:
            raise ValueError("default_value must be a HUMAN resonance integer from 15 through 80.")
        connection = self._require_connection()
        with self._lock:
            try:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT guild_id, user_id, identity_type, resonance_value, revision, "
                    "created_at_utc, updated_at_utc FROM resonance_profiles "
                    "WHERE guild_id = ? AND user_id = ?",
                    (guild_id, user_id),
                ).fetchone()
                if row is not None:
                    profile = self._profile_from_row(row)
                    if profile.identity_type is not IdentityType.HUMAN:
                        raise ResonanceIdentityMismatchError(
                            "Existing resonance profile identity does not match HUMAN."
                        )
                    connection.commit()
                    return profile

                now = _utc_now()
                profile = ResonanceProfile(
                    guild_id=guild_id,
                    user_id=user_id,
                    identity_type=IdentityType.HUMAN,
                    resonance_value=default_value,
                    revision=1,
                    created_at_utc=now,
                    updated_at_utc=now,
                )
                event = ResonanceEvent(
                    event_id=str(uuid4()),
                    guild_id=guild_id,
                    user_id=user_id,
                    identity_type=IdentityType.HUMAN,
                    operation=ResonanceOperation.INITIALIZED,
                    previous_value=None,
                    new_value=default_value,
                    revision=1,
                    actor_type=ResonanceActorType.SYSTEM,
                    actor_user_id=None,
                    reason_code="DEFAULT_HUMAN_PROFILE",
                    created_at_utc=now,
                )
                connection.execute(
                    "INSERT INTO resonance_profiles("
                    "guild_id, user_id, identity_type, resonance_value, revision, "
                    "created_at_utc, updated_at_utc) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        profile.guild_id,
                        profile.user_id,
                        profile.identity_type.value,
                        profile.resonance_value,
                        profile.revision,
                        _format_utc(profile.created_at_utc),
                        _format_utc(profile.updated_at_utc),
                    ),
                )
                connection.execute(
                    "INSERT INTO resonance_events("
                    "event_id, guild_id, user_id, identity_type, operation, previous_value, "
                    "new_value, revision, actor_type, actor_user_id, reason_code, created_at_utc) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        event.event_id,
                        event.guild_id,
                        event.user_id,
                        event.identity_type.value,
                        event.operation.value,
                        event.previous_value,
                        event.new_value,
                        event.revision,
                        event.actor_type.value,
                        event.actor_user_id,
                        event.reason_code,
                        _format_utc(event.created_at_utc),
                    ),
                )
                connection.commit()
                return profile
            except ResonanceRepositoryError:
                connection.rollback()
                raise
            except (sqlite3.Error, ValueError, TypeError) as error:
                connection.rollback()
                raise ResonanceRepositoryError("Resonance profile initialization failed.") from error

    def set_human_resonance(
        self,
        *,
        guild_id: str,
        user_id: str,
        new_value: int,
        expected_revision: int,
        actor_user_id: str,
        reason_code: str,
    ) -> ResonanceMutationResult:
        """Atomically write exactly one HUMAN ADMIN_SET profile revision and event."""
        guild_id = validate_discord_decimal_id(guild_id, field_name="guild_id")
        user_id = validate_discord_decimal_id(user_id, field_name="user_id")
        actor_user_id = validate_discord_decimal_id(actor_user_id, field_name="actor_user_id")
        if type(new_value) is not int or not 15 <= new_value <= 80:
            raise ValueError("new_value must be a HUMAN resonance integer from 15 through 80.")
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError("expected_revision must be a non-negative integer.")
        try:
            normalized_reason = ResonanceAdminReasonCode(reason_code)
        except (TypeError, ValueError) as error:
            raise ValueError("reason_code must be an approved resonance admin reason code.") from error

        connection = self._require_connection()
        with self._lock:
            try:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT guild_id, user_id, identity_type, resonance_value, revision, "
                    "created_at_utc, updated_at_utc FROM resonance_profiles "
                    "WHERE guild_id = ? AND user_id = ?",
                    (guild_id, user_id),
                ).fetchone()
                now = _utc_now()
                if row is None:
                    if expected_revision != 0:
                        raise ResonanceRevisionConflictError(
                            expected_revision=expected_revision,
                            actual_revision=None,
                        )
                    profile = ResonanceProfile(
                        guild_id=guild_id,
                        user_id=user_id,
                        identity_type=IdentityType.HUMAN,
                        resonance_value=new_value,
                        revision=1,
                        created_at_utc=now,
                        updated_at_utc=now,
                    )
                    event = self._admin_set_event(
                        profile=profile,
                        previous_value=None,
                        actor_user_id=actor_user_id,
                        reason_code=normalized_reason,
                    )
                    self._insert_profile(connection, profile)
                    self._insert_event(connection, event)
                else:
                    stored = self._profile_from_row(row)
                    if stored.identity_type is not IdentityType.HUMAN:
                        raise ResonanceIdentityMismatchError(
                            "Existing resonance profile identity does not match HUMAN."
                        )
                    if stored.revision != expected_revision:
                        raise ResonanceRevisionConflictError(
                            expected_revision=expected_revision,
                            actual_revision=stored.revision,
                        )
                    if stored.resonance_value == new_value:
                        raise ResonanceNoChangeError("The requested resonance value is already stored.")
                    profile = ResonanceProfile(
                        guild_id=stored.guild_id,
                        user_id=stored.user_id,
                        identity_type=IdentityType.HUMAN,
                        resonance_value=new_value,
                        revision=stored.revision + 1,
                        created_at_utc=stored.created_at_utc,
                        updated_at_utc=now,
                    )
                    cursor = connection.execute(
                        "UPDATE resonance_profiles SET resonance_value = ?, revision = ?, "
                        "updated_at_utc = ? WHERE guild_id = ? AND user_id = ? "
                        "AND identity_type = ? AND revision = ?",
                        (
                            profile.resonance_value,
                            profile.revision,
                            _format_utc(profile.updated_at_utc),
                            profile.guild_id,
                            profile.user_id,
                            IdentityType.HUMAN.value,
                            stored.revision,
                        ),
                    )
                    if cursor.rowcount != 1:
                        current_row = connection.execute(
                            "SELECT revision FROM resonance_profiles WHERE guild_id = ? AND user_id = ?",
                            (guild_id, user_id),
                        ).fetchone()
                        actual_revision = (
                            int(current_row["revision"]) if current_row is not None else None
                        )
                        raise ResonanceRevisionConflictError(
                            expected_revision=expected_revision,
                            actual_revision=actual_revision,
                        )
                    event = self._admin_set_event(
                        profile=profile,
                        previous_value=stored.resonance_value,
                        actor_user_id=actor_user_id,
                        reason_code=normalized_reason,
                    )
                    self._insert_event(connection, event)
                result = ResonanceMutationResult(profile=profile, event=event)
                connection.commit()
                return result
            except ResonanceRepositoryError:
                connection.rollback()
                raise
            except (sqlite3.Error, ValueError, TypeError) as error:
                connection.rollback()
                raise ResonanceRepositoryError("Resonance profile administration failed.") from error

    def apply_policy_signal(
        self,
        *,
        signal: ResonancePolicySignal,
        evaluated_at_utc: datetime,
        default_human_resonance: int,
        policy_engine: ResonancePolicyEngine,
    ) -> ResonancePolicyApplicationResult:
        """Apply one automatic signal under the global freeze write interlock."""
        freeze_service = self._automatic_mutation_freeze_service
        if freeze_service is None:
            return self._apply_policy_signal(
                signal=signal,
                evaluated_at_utc=evaluated_at_utc,
                default_human_resonance=default_human_resonance,
                policy_engine=policy_engine,
                automatic_mutation_frozen=False,
            )
        with freeze_service.automatic_mutation_scope() as automatic_mutation_frozen:
            return self._apply_policy_signal(
                signal=signal,
                evaluated_at_utc=evaluated_at_utc,
                default_human_resonance=default_human_resonance,
                policy_engine=policy_engine,
                automatic_mutation_frozen=automatic_mutation_frozen,
            )

    def _apply_policy_signal(
        self,
        *,
        signal: ResonancePolicySignal,
        evaluated_at_utc: datetime,
        default_human_resonance: int,
        policy_engine: ResonancePolicyEngine,
        automatic_mutation_frozen: bool,
    ) -> ResonancePolicyApplicationResult:
        """Atomically evaluate and optionally apply one replay-protected policy signal.

        The proposal is deliberately evaluated only after this transaction has read the
        current profile and the policy-only history.  No caller-provided proposal,
        revision, delta, or audit metadata crosses this boundary.
        """
        if not isinstance(signal, ResonancePolicySignal):
            raise TypeError("signal must be a ResonancePolicySignal.")
        if signal.guild_id is None:
            raise ValueError("Policy signal application requires a guild_id.")
        validate_policy_utc_datetime(evaluated_at_utc, field_name="evaluated_at_utc")
        if signal.occurred_at_utc > evaluated_at_utc:
            raise ValueError("Policy signals cannot occur after evaluation.")
        if type(default_human_resonance) is not int or not 15 <= default_human_resonance <= 80:
            raise ValueError("default_human_resonance must be an integer from 15 through 80.")
        if not isinstance(policy_engine, ResonancePolicyEngine):
            raise TypeError("policy_engine must be a ResonancePolicyEngine instance.")
        if type(automatic_mutation_frozen) is not bool:
            raise TypeError("automatic_mutation_frozen must be a boolean.")
        guild_id = signal.guild_id
        connection = self._require_connection()
        with self._lock:
            try:
                connection.execute("BEGIN IMMEDIATE")
                existing_event_row = connection.execute(
                    "SELECT event_id, guild_id, user_id, identity_type, operation, previous_value, "
                    "new_value, revision, actor_type, actor_user_id, reason_code, created_at_utc "
                    "FROM resonance_events WHERE event_id = ?",
                    (signal.signal_id,),
                ).fetchone()
                if existing_event_row is not None:
                    result = self._replay_policy_signal_in_transaction(
                        connection=connection,
                        signal=signal,
                        row=existing_event_row,
                    )
                    connection.commit()
                    return result

                profile_row = connection.execute(
                    "SELECT guild_id, user_id, identity_type, resonance_value, revision, "
                    "created_at_utc, updated_at_utc FROM resonance_profiles "
                    "WHERE guild_id = ? AND user_id = ?",
                    (guild_id, signal.user_id),
                ).fetchone()
                stored_profile = None if profile_row is None else self._profile_from_row(profile_row)
                if stored_profile is not None and stored_profile.identity_type is not IdentityType.HUMAN:
                    raise ResonanceIdentityMismatchError(
                        "Existing resonance profile identity does not match HUMAN."
                    )
                if (
                    stored_profile is not None
                    and stored_profile.updated_at_utc > evaluated_at_utc
                ):
                    raise ResonancePolicyTemporalConflictError(
                        "Policy evaluation cannot read a resonance profile from its future."
                    )

                current_value = (
                    default_human_resonance
                    if stored_profile is None
                    else stored_profile.resonance_value
                )
                current_revision = 0 if stored_profile is None else stored_profile.revision
                history = self._policy_history_in_transaction(
                    connection=connection,
                    guild_id=guild_id,
                    user_id=signal.user_id,
                    evaluated_at_utc=evaluated_at_utc,
                )
                proposal = policy_engine.evaluate(
                    identity_type=IdentityType.HUMAN,
                    current_value=current_value,
                    current_revision=current_revision,
                    signal=signal,
                    history=history,
                    evaluated_at_utc=evaluated_at_utc,
                )
                if proposal.decision is ResonancePolicyDecision.NO_CHANGE:
                    result = ResonancePolicyApplicationResult(
                        status=ResonancePolicyApplicationStatus.NO_CHANGE,
                        proposal=proposal,
                        profile=stored_profile,
                        event=None,
                    )
                    connection.commit()
                    return result
                if proposal.decision is ResonancePolicyDecision.REJECT:
                    result = ResonancePolicyApplicationResult(
                        status=ResonancePolicyApplicationStatus.REJECTED,
                        proposal=proposal,
                        profile=stored_profile,
                        event=None,
                    )
                    connection.commit()
                    return result
                if not policy_engine.settings.enabled or policy_engine.settings.mode != "apply":
                    result = ResonancePolicyApplicationResult(
                        status=ResonancePolicyApplicationStatus.DRY_RUN,
                        proposal=proposal,
                        profile=stored_profile,
                        event=None,
                    )
                    connection.commit()
                    return result
                if automatic_mutation_frozen:
                    result = ResonancePolicyApplicationResult(
                        status=ResonancePolicyApplicationStatus.FROZEN,
                        proposal=proposal,
                        profile=stored_profile,
                        event=None,
                    )
                    connection.commit()
                    return result

                profile, event = self._apply_policy_proposal_in_transaction(
                    connection=connection,
                    stored_profile=stored_profile,
                    proposal=proposal,
                    signal=signal,
                    guild_id=guild_id,
                    default_human_resonance=default_human_resonance,
                    evaluated_at_utc=evaluated_at_utc,
                )
                result = ResonancePolicyApplicationResult(
                    status=ResonancePolicyApplicationStatus.APPLIED,
                    proposal=proposal,
                    profile=profile,
                    event=event,
                )
                connection.commit()
                return result
            except (
                ResonanceRepositoryError,
                ResonancePolicySignalCollisionError,
                ResonancePolicyTemporalConflictError,
            ):
                connection.rollback()
                raise
            except (sqlite3.Error, ValueError, TypeError) as error:
                connection.rollback()
                raise ResonanceRepositoryError("Resonance policy application failed.") from error

    def get_warning_state(
        self,
        *,
        guild_id: str,
        user_id: str,
        warning_kind: ResonanceWarningKind,
    ) -> ResonanceWarningState | None:
        """Return one content-free warning state without performing lazy mutation."""
        guild_id = validate_discord_decimal_id(guild_id, field_name="guild_id")
        user_id = validate_discord_decimal_id(user_id, field_name="user_id")
        if not isinstance(warning_kind, ResonanceWarningKind):
            raise TypeError("warning_kind must be a ResonanceWarningKind.")
        connection = self._require_connection()
        with self._lock:
            try:
                row = connection.execute(
                    "SELECT guild_id, user_id, warning_kind, status, occurrence_count, revision, "
                    "cycle_started_at_utc, last_occurrence_at_utc, expires_at_utc, resolved_at_utc, "
                    "created_at_utc, updated_at_utc FROM resonance_warning_states "
                    "WHERE guild_id = ? AND user_id = ? AND warning_kind = ?",
                    (guild_id, user_id, warning_kind.value),
                ).fetchone()
            except sqlite3.Error as error:
                raise ResonanceRepositoryError("Warning state lookup failed.") from error
        return None if row is None else self._warning_state_from_row(row)

    def record_occurrence(
        self,
        *,
        occurrence: TrustedWarningOccurrence,
        active_window_seconds: int,
    ) -> ResonanceWarningTransitionResult:
        """Atomically issue, repeat, or reissue a trusted warning occurrence."""
        if not isinstance(occurrence, TrustedWarningOccurrence):
            raise TypeError("occurrence must be a TrustedWarningOccurrence.")
        if type(active_window_seconds) is not int or not 300 <= active_window_seconds <= 604_800:
            raise ValueError("active_window_seconds must be an integer from 300 through 604800.")
        connection = self._require_connection()
        with self._lock:
            try:
                connection.execute("BEGIN IMMEDIATE")
                processed_row = self._warning_processed_input_row_by_id(
                    connection, occurrence.event_id
                )
                if processed_row is not None:
                    result = self._replay_warning_processed_input_in_transaction(
                        connection=connection,
                        processed_row=processed_row,
                        guild_id=occurrence.guild_id,
                        user_id=occurrence.user_id,
                        warning_kind=occurrence.warning_kind,
                        source=occurrence.source,
                        occurred_at_utc=occurrence.occurred_at_utc,
                        input_type="OCCURRENCE",
                    )
                    connection.commit()
                    return result
                if self._warning_event_row_by_id(connection, occurrence.event_id) is not None:
                    raise ResonanceDataIntegrityError(
                        "Warning audit event is missing its processed-input record."
                    )

                stored = self._warning_state_in_transaction(
                    connection=connection,
                    guild_id=occurrence.guild_id,
                    user_id=occurrence.user_id,
                    warning_kind=occurrence.warning_kind,
                )
                if stored is not None and occurrence.occurred_at_utc < stored.updated_at_utc:
                    raise ResonanceWarningTemporalConflictError(
                        "Warning occurrence cannot move a state backwards in time."
                    )
                state, event = self._next_warning_occurrence(
                    stored=stored,
                    occurrence=occurrence,
                    active_window_seconds=active_window_seconds,
                )
                self._upsert_warning_state(connection, state)
                self._insert_warning_event(connection, event)
                self._insert_warning_processed_input(
                    connection,
                    event_id=occurrence.event_id,
                    guild_id=occurrence.guild_id,
                    user_id=occurrence.user_id,
                    warning_kind=occurrence.warning_kind,
                    input_type="OCCURRENCE",
                    source=occurrence.source,
                    occurred_at_utc=occurrence.occurred_at_utc,
                    outcome_status=event.operation.value,
                    transition_revision=event.revision,
                )
                result = ResonanceWarningTransitionResult(
                    ResonanceWarningTransitionStatus(event.operation.value), state, event
                )
                connection.commit()
                return result
            except (
                ResonanceRepositoryError,
                ResonanceWarningEventCollisionError,
                ResonanceWarningTemporalConflictError,
            ):
                connection.rollback()
                raise
            except (sqlite3.Error, TypeError, ValueError) as error:
                connection.rollback()
                raise ResonanceRepositoryError("Warning occurrence could not be recorded.") from error

    def resolve_warning(
        self,
        *,
        resolution: TrustedWarningResolution,
    ) -> ResonanceWarningTransitionResult:
        """Atomically resolve an active warning, or return a safe no-op result."""
        if not isinstance(resolution, TrustedWarningResolution):
            raise TypeError("resolution must be a TrustedWarningResolution.")
        connection = self._require_connection()
        with self._lock:
            try:
                connection.execute("BEGIN IMMEDIATE")
                processed_row = self._warning_processed_input_row_by_id(
                    connection, resolution.event_id
                )
                if processed_row is not None:
                    result = self._replay_warning_processed_input_in_transaction(
                        connection=connection,
                        processed_row=processed_row,
                        guild_id=resolution.guild_id,
                        user_id=resolution.user_id,
                        warning_kind=resolution.warning_kind,
                        source=resolution.source,
                        occurred_at_utc=resolution.occurred_at_utc,
                        input_type="RESOLUTION",
                    )
                    connection.commit()
                    return result
                if self._warning_event_row_by_id(connection, resolution.event_id) is not None:
                    raise ResonanceDataIntegrityError(
                        "Warning audit event is missing its processed-input record."
                    )

                stored = self._warning_state_in_transaction(
                    connection=connection,
                    guild_id=resolution.guild_id,
                    user_id=resolution.user_id,
                    warning_kind=resolution.warning_kind,
                )
                if stored is None:
                    self._insert_warning_processed_input(
                        connection,
                        event_id=resolution.event_id,
                        guild_id=resolution.guild_id,
                        user_id=resolution.user_id,
                        warning_kind=resolution.warning_kind,
                        input_type="RESOLUTION",
                        source=resolution.source,
                        occurred_at_utc=resolution.occurred_at_utc,
                        outcome_status=ResonanceWarningTransitionStatus.NO_ACTIVE_WARNING.value,
                        transition_revision=None,
                    )
                    result = ResonanceWarningTransitionResult(
                        ResonanceWarningTransitionStatus.NO_ACTIVE_WARNING, None, None
                    )
                    connection.commit()
                    return result
                if resolution.occurred_at_utc < stored.updated_at_utc:
                    raise ResonanceWarningTemporalConflictError(
                        "Warning resolution cannot move a state backwards in time."
                    )
                if (
                    stored.status is ResonanceWarningStatus.RESOLVED
                    or resolution.occurred_at_utc >= stored.expires_at_utc
                ):
                    self._insert_warning_processed_input(
                        connection,
                        event_id=resolution.event_id,
                        guild_id=resolution.guild_id,
                        user_id=resolution.user_id,
                        warning_kind=resolution.warning_kind,
                        input_type="RESOLUTION",
                        source=resolution.source,
                        occurred_at_utc=resolution.occurred_at_utc,
                        outcome_status=ResonanceWarningTransitionStatus.NO_ACTIVE_WARNING.value,
                        transition_revision=None,
                    )
                    result = ResonanceWarningTransitionResult(
                        ResonanceWarningTransitionStatus.NO_ACTIVE_WARNING, None, None
                    )
                    connection.commit()
                    return result
                state = ResonanceWarningState(
                    guild_id=stored.guild_id,
                    user_id=stored.user_id,
                    warning_kind=stored.warning_kind,
                    status=ResonanceWarningStatus.RESOLVED,
                    occurrence_count=stored.occurrence_count,
                    revision=stored.revision + 1,
                    cycle_started_at_utc=stored.cycle_started_at_utc,
                    last_occurrence_at_utc=stored.last_occurrence_at_utc,
                    expires_at_utc=stored.expires_at_utc,
                    resolved_at_utc=resolution.occurred_at_utc,
                    created_at_utc=stored.created_at_utc,
                    updated_at_utc=resolution.occurred_at_utc,
                )
                event = ResonanceWarningEvent(
                    event_id=resolution.event_id,
                    guild_id=state.guild_id,
                    user_id=state.user_id,
                    warning_kind=state.warning_kind,
                    operation=ResonanceWarningOperation.RESOLVED,
                    source=resolution.source,
                    previous_status=ResonanceWarningStatus.ACTIVE,
                    new_status=ResonanceWarningStatus.RESOLVED,
                    previous_occurrence_count=stored.occurrence_count,
                    new_occurrence_count=stored.occurrence_count,
                    revision=state.revision,
                    occurred_at_utc=resolution.occurred_at_utc,
                    created_at_utc=resolution.occurred_at_utc,
                )
                self._upsert_warning_state(connection, state)
                self._insert_warning_event(connection, event)
                self._insert_warning_processed_input(
                    connection,
                    event_id=resolution.event_id,
                    guild_id=resolution.guild_id,
                    user_id=resolution.user_id,
                    warning_kind=resolution.warning_kind,
                    input_type="RESOLUTION",
                    source=resolution.source,
                    occurred_at_utc=resolution.occurred_at_utc,
                    outcome_status=event.operation.value,
                    transition_revision=event.revision,
                )
                result = ResonanceWarningTransitionResult(
                    ResonanceWarningTransitionStatus.RESOLVED, state, event
                )
                connection.commit()
                return result
            except (
                ResonanceRepositoryError,
                ResonanceWarningEventCollisionError,
                ResonanceWarningTemporalConflictError,
            ):
                connection.rollback()
                raise
            except (sqlite3.Error, TypeError, ValueError) as error:
                connection.rollback()
                raise ResonanceRepositoryError("Warning resolution could not be recorded.") from error

    def list_warning_events(
        self,
        *,
        guild_id: str,
        user_id: str,
        warning_kind: ResonanceWarningKind,
        limit: int,
    ) -> tuple[ResonanceWarningEvent, ...]:
        """Return bounded warning history in descending per-kind revision order."""
        guild_id = validate_discord_decimal_id(guild_id, field_name="guild_id")
        user_id = validate_discord_decimal_id(user_id, field_name="user_id")
        if not isinstance(warning_kind, ResonanceWarningKind):
            raise TypeError("warning_kind must be a ResonanceWarningKind.")
        if type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError("limit must be an integer from 1 through 20.")
        connection = self._require_connection()
        with self._lock:
            try:
                rows = connection.execute(
                    "SELECT event_id, guild_id, user_id, warning_kind, operation, source, "
                    "previous_status, new_status, previous_occurrence_count, new_occurrence_count, "
                    "revision, occurred_at_utc, created_at_utc FROM resonance_warning_events "
                    "WHERE guild_id = ? AND user_id = ? AND warning_kind = ? "
                    "ORDER BY revision DESC LIMIT ?",
                    (guild_id, user_id, warning_kind.value, limit),
                ).fetchall()
            except sqlite3.Error as error:
                raise ResonanceRepositoryError("Warning event lookup failed.") from error
        return tuple(self._warning_event_from_row(row) for row in rows)

    def list_events(
        self, *, guild_id: str, user_id: str, limit: int
    ) -> tuple[ResonanceEvent, ...]:
        """Return a bounded, guild-scoped audit history without modifying state."""
        guild_id = validate_discord_decimal_id(guild_id, field_name="guild_id")
        user_id = validate_discord_decimal_id(user_id, field_name="user_id")
        if type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError("limit must be an integer from 1 through 20.")
        connection = self._require_connection()
        with self._lock:
            try:
                rows = connection.execute(
                    "SELECT event_id, guild_id, user_id, identity_type, operation, previous_value, "
                    "new_value, revision, actor_type, actor_user_id, reason_code, created_at_utc "
                    "FROM resonance_events WHERE guild_id = ? AND user_id = ? "
                    "ORDER BY revision DESC LIMIT ?",
                    (guild_id, user_id, limit),
                ).fetchall()
            except sqlite3.Error as error:
                raise ResonanceRepositoryError("Resonance event lookup failed.") from error
        return tuple(self._event_from_row(row) for row in rows)

    @staticmethod
    def _warning_event_row_by_id(
        connection: sqlite3.Connection, event_id: str
    ) -> sqlite3.Row | None:
        return connection.execute(
            "SELECT event_id, guild_id, user_id, warning_kind, operation, source, "
            "previous_status, new_status, previous_occurrence_count, new_occurrence_count, "
            "revision, occurred_at_utc, created_at_utc FROM resonance_warning_events "
            "WHERE event_id = ?",
            (event_id,),
        ).fetchone()

    @staticmethod
    def _warning_processed_input_row_by_id(
        connection: sqlite3.Connection, event_id: str
    ) -> sqlite3.Row | None:
        return connection.execute(
            "SELECT event_id, guild_id, user_id, warning_kind, input_type, source, "
            "occurred_at_utc, outcome_status, transition_revision, created_at_utc "
            "FROM resonance_warning_processed_inputs WHERE event_id = ?",
            (event_id,),
        ).fetchone()

    @staticmethod
    def _warning_state_in_transaction(
        *,
        connection: sqlite3.Connection,
        guild_id: str,
        user_id: str,
        warning_kind: ResonanceWarningKind,
    ) -> ResonanceWarningState | None:
        row = connection.execute(
            "SELECT guild_id, user_id, warning_kind, status, occurrence_count, revision, "
            "cycle_started_at_utc, last_occurrence_at_utc, expires_at_utc, resolved_at_utc, "
            "created_at_utc, updated_at_utc FROM resonance_warning_states "
            "WHERE guild_id = ? AND user_id = ? AND warning_kind = ?",
            (guild_id, user_id, warning_kind.value),
        ).fetchone()
        return None if row is None else SQLiteResonanceRepository._warning_state_from_row(row)

    @staticmethod
    def _next_warning_occurrence(
        *,
        stored: ResonanceWarningState | None,
        occurrence: TrustedWarningOccurrence,
        active_window_seconds: int,
    ) -> tuple[ResonanceWarningState, ResonanceWarningEvent]:
        expires_at = occurrence.occurred_at_utc + timedelta(seconds=active_window_seconds)
        if stored is None:
            state = ResonanceWarningState(
                guild_id=occurrence.guild_id,
                user_id=occurrence.user_id,
                warning_kind=occurrence.warning_kind,
                status=ResonanceWarningStatus.ACTIVE,
                occurrence_count=1,
                revision=1,
                cycle_started_at_utc=occurrence.occurred_at_utc,
                last_occurrence_at_utc=occurrence.occurred_at_utc,
                expires_at_utc=expires_at,
                resolved_at_utc=None,
                created_at_utc=occurrence.occurred_at_utc,
                updated_at_utc=occurrence.occurred_at_utc,
            )
            event = ResonanceWarningEvent(
                event_id=occurrence.event_id,
                guild_id=state.guild_id,
                user_id=state.user_id,
                warning_kind=state.warning_kind,
                operation=ResonanceWarningOperation.ISSUED,
                source=occurrence.source,
                previous_status=None,
                new_status=ResonanceWarningStatus.ACTIVE,
                previous_occurrence_count=None,
                new_occurrence_count=1,
                revision=1,
                occurred_at_utc=occurrence.occurred_at_utc,
                created_at_utc=occurrence.occurred_at_utc,
            )
            return state, event

        is_active = (
            stored.status is ResonanceWarningStatus.ACTIVE
            and occurrence.occurred_at_utc < stored.expires_at_utc
        )
        operation = (
            ResonanceWarningOperation.REPEATED
            if is_active
            else ResonanceWarningOperation.REISSUED
        )
        count = stored.occurrence_count + 1 if is_active else 1
        cycle_started = stored.cycle_started_at_utc if is_active else occurrence.occurred_at_utc
        state = ResonanceWarningState(
            guild_id=stored.guild_id,
            user_id=stored.user_id,
            warning_kind=stored.warning_kind,
            status=ResonanceWarningStatus.ACTIVE,
            occurrence_count=count,
            revision=stored.revision + 1,
            cycle_started_at_utc=cycle_started,
            last_occurrence_at_utc=occurrence.occurred_at_utc,
            expires_at_utc=expires_at,
            resolved_at_utc=None,
            created_at_utc=stored.created_at_utc,
            updated_at_utc=occurrence.occurred_at_utc,
        )
        event = ResonanceWarningEvent(
            event_id=occurrence.event_id,
            guild_id=state.guild_id,
            user_id=state.user_id,
            warning_kind=state.warning_kind,
            operation=operation,
            source=occurrence.source,
            previous_status=stored.status,
            new_status=ResonanceWarningStatus.ACTIVE,
            previous_occurrence_count=stored.occurrence_count,
            new_occurrence_count=count,
            revision=state.revision,
            occurred_at_utc=occurrence.occurred_at_utc,
            created_at_utc=occurrence.occurred_at_utc,
        )
        return state, event

    @staticmethod
    def _upsert_warning_state(
        connection: sqlite3.Connection,
        state: ResonanceWarningState,
    ) -> None:
        connection.execute(
            "INSERT INTO resonance_warning_states("
            "guild_id, user_id, warning_kind, status, occurrence_count, revision, "
            "cycle_started_at_utc, last_occurrence_at_utc, expires_at_utc, resolved_at_utc, "
            "created_at_utc, updated_at_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(guild_id, user_id, warning_kind) DO UPDATE SET "
            "status = excluded.status, occurrence_count = excluded.occurrence_count, "
            "revision = excluded.revision, cycle_started_at_utc = excluded.cycle_started_at_utc, "
            "last_occurrence_at_utc = excluded.last_occurrence_at_utc, "
            "expires_at_utc = excluded.expires_at_utc, resolved_at_utc = excluded.resolved_at_utc, "
            "updated_at_utc = excluded.updated_at_utc",
            (
                state.guild_id,
                state.user_id,
                state.warning_kind.value,
                state.status.value,
                state.occurrence_count,
                state.revision,
                _format_utc(state.cycle_started_at_utc),
                _format_utc(state.last_occurrence_at_utc),
                _format_utc(state.expires_at_utc),
                None if state.resolved_at_utc is None else _format_utc(state.resolved_at_utc),
                _format_utc(state.created_at_utc),
                _format_utc(state.updated_at_utc),
            ),
        )

    @staticmethod
    def _insert_warning_event(
        connection: sqlite3.Connection,
        event: ResonanceWarningEvent,
    ) -> None:
        connection.execute(
            "INSERT INTO resonance_warning_events("
            "event_id, guild_id, user_id, warning_kind, operation, source, previous_status, "
            "new_status, previous_occurrence_count, new_occurrence_count, revision, "
            "occurred_at_utc, created_at_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event.event_id,
                event.guild_id,
                event.user_id,
                event.warning_kind.value,
                event.operation.value,
                event.source.value,
                None if event.previous_status is None else event.previous_status.value,
                event.new_status.value,
                event.previous_occurrence_count,
                event.new_occurrence_count,
                event.revision,
                _format_utc(event.occurred_at_utc),
                _format_utc(event.created_at_utc),
            ),
        )

    @staticmethod
    def _insert_warning_processed_input(
        connection: sqlite3.Connection,
        *,
        event_id: str,
        guild_id: str,
        user_id: str,
        warning_kind: ResonanceWarningKind,
        input_type: str,
        source: ResonanceWarningEventSource,
        occurred_at_utc: datetime,
        outcome_status: str,
        transition_revision: int | None,
    ) -> None:
        connection.execute(
            "INSERT INTO resonance_warning_processed_inputs("
            "event_id, guild_id, user_id, warning_kind, input_type, source, occurred_at_utc, "
            "outcome_status, transition_revision, created_at_utc) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event_id,
                guild_id,
                user_id,
                warning_kind.value,
                input_type,
                source.value,
                _format_utc(occurred_at_utc),
                outcome_status,
                transition_revision,
                _format_utc(occurred_at_utc),
            ),
        )

    def _replay_warning_processed_input_in_transaction(
        self,
        *,
        connection: sqlite3.Connection,
        processed_row: sqlite3.Row,
        guild_id: str,
        user_id: str,
        warning_kind: ResonanceWarningKind,
        source: ResonanceWarningEventSource,
        occurred_at_utc: datetime,
        input_type: str,
    ) -> ResonanceWarningTransitionResult:
        if (
            processed_row["guild_id"] != guild_id
            or processed_row["user_id"] != user_id
            or processed_row["warning_kind"] != warning_kind.value
            or processed_row["input_type"] != input_type
            or processed_row["source"] != source.value
            or _parse_utc_datetime(processed_row["occurred_at_utc"]) != occurred_at_utc
        ):
            raise ResonanceWarningEventCollisionError(
                "Warning input identifier is already bound to a different trusted input."
            )
        outcome_status = processed_row["outcome_status"]
        transition_revision = processed_row["transition_revision"]
        event_row = self._warning_event_row_by_id(connection, processed_row["event_id"])
        if outcome_status == ResonanceWarningTransitionStatus.NO_ACTIVE_WARNING.value:
            if transition_revision is not None:
                raise ResonanceDataIntegrityError(
                    "No-op warning input has an invalid transition revision."
                )
            if event_row is not None:
                raise ResonanceDataIntegrityError(
                    "No-op warning input conflicts with an audit event."
                )
            return ResonanceWarningTransitionResult(
                ResonanceWarningTransitionStatus.ALREADY_PROCESSED,
                None,
                None,
            )
        try:
            transition_status = ResonanceWarningTransitionStatus(outcome_status)
        except (TypeError, ValueError) as error:
            raise ResonanceDataIntegrityError("Warning processed-input outcome is invalid.") from error
        if transition_status not in {
            ResonanceWarningTransitionStatus.ISSUED,
            ResonanceWarningTransitionStatus.REPEATED,
            ResonanceWarningTransitionStatus.RESOLVED,
            ResonanceWarningTransitionStatus.REISSUED,
        } or type(transition_revision) is not int or transition_revision < 1:
            raise ResonanceDataIntegrityError("Warning processed-input transition is invalid.")
        if event_row is None:
            raise ResonanceDataIntegrityError("Warning processed input has no audit event.")
        event = self._warning_event_from_row(event_row)
        if (
            event.event_id != processed_row["event_id"]
            or event.guild_id != processed_row["guild_id"]
            or event.user_id != processed_row["user_id"]
            or event.warning_kind.value != processed_row["warning_kind"]
            or event.source.value != processed_row["source"]
            or _format_utc(event.occurred_at_utc) != processed_row["occurred_at_utc"]
            or event.operation.value != transition_status.value
            or event.revision != transition_revision
        ):
            raise ResonanceDataIntegrityError(
                "Warning processed input does not match its audit event."
            )
        state = self._warning_state_in_transaction(
            connection=connection,
            guild_id=guild_id,
            user_id=user_id,
            warning_kind=warning_kind,
        )
        if state is None or state.revision < event.revision:
            raise ResonanceDataIntegrityError("Warning audit event has no valid current state.")
        if state.updated_at_utc < event.occurred_at_utc:
            raise ResonanceDataIntegrityError(
                "Warning state precedes the audit event being replayed."
            )
        return ResonanceWarningTransitionResult(
            ResonanceWarningTransitionStatus.ALREADY_PROCESSED,
            state,
            event,
        )

    @staticmethod
    def _admin_set_event(
        *,
        profile: ResonanceProfile,
        previous_value: int | None,
        actor_user_id: str,
        reason_code: ResonanceAdminReasonCode,
    ) -> ResonanceEvent:
        return ResonanceEvent(
            event_id=str(uuid4()),
            guild_id=profile.guild_id,
            user_id=profile.user_id,
            identity_type=IdentityType.HUMAN,
            operation=ResonanceOperation.ADMIN_SET,
            previous_value=previous_value,
            new_value=profile.resonance_value,
            revision=profile.revision,
            actor_type=ResonanceActorType.ADMIN,
            actor_user_id=actor_user_id,
            reason_code=reason_code,
            created_at_utc=profile.updated_at_utc,
        )

    @staticmethod
    def _insert_profile(connection: sqlite3.Connection, profile: ResonanceProfile) -> None:
        connection.execute(
            "INSERT INTO resonance_profiles("
            "guild_id, user_id, identity_type, resonance_value, revision, "
            "created_at_utc, updated_at_utc) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                profile.guild_id,
                profile.user_id,
                profile.identity_type.value,
                profile.resonance_value,
                profile.revision,
                _format_utc(profile.created_at_utc),
                _format_utc(profile.updated_at_utc),
            ),
        )

    @staticmethod
    def _insert_event(connection: sqlite3.Connection, event: ResonanceEvent) -> None:
        connection.execute(
            "INSERT INTO resonance_events("
            "event_id, guild_id, user_id, identity_type, operation, previous_value, "
            "new_value, revision, actor_type, actor_user_id, reason_code, created_at_utc) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event.event_id,
                event.guild_id,
                event.user_id,
                event.identity_type.value,
                event.operation.value,
                event.previous_value,
                event.new_value,
                event.revision,
                event.actor_type.value,
                event.actor_user_id,
                str(event.reason_code),
                _format_utc(event.created_at_utc),
            ),
        )

    @staticmethod
    def _policy_history_in_transaction(
        *,
        connection: sqlite3.Connection,
        guild_id: str,
        user_id: str,
        evaluated_at_utc: datetime,
    ) -> ResonancePolicyHistory:
        rows = connection.execute(
            "SELECT event_id, guild_id, user_id, identity_type, operation, previous_value, "
            "new_value, revision, actor_type, actor_user_id, reason_code, created_at_utc "
            "FROM resonance_events WHERE guild_id = ? AND user_id = ? "
            "AND operation = ? ORDER BY created_at_utc ASC, revision ASC",
            (guild_id, user_id, ResonanceOperation.POLICY_ADJUSTMENT.value),
        ).fetchall()
        start_of_day = evaluated_at_utc.replace(hour=0, minute=0, second=0, microsecond=0)
        positive_today = 0
        negative_today = 0
        last_positive: datetime | None = None
        last_negative: datetime | None = None
        for row in rows:
            event = SQLiteResonanceRepository._event_from_row(row)
            if event.created_at_utc > evaluated_at_utc:
                raise ResonancePolicyTemporalConflictError(
                    "Policy evaluation cannot read a policy event from its future."
                )
            assert event.previous_value is not None  # ResonanceEvent validates policy events.
            delta = event.new_value - event.previous_value
            if delta > 0:
                last_positive = event.created_at_utc
                if event.created_at_utc >= start_of_day:
                    positive_today += delta
            elif delta < 0:
                last_negative = event.created_at_utc
                if event.created_at_utc >= start_of_day:
                    negative_today += abs(delta)
        return ResonancePolicyHistory(
            positive_applied_today=positive_today,
            negative_applied_today=negative_today,
            last_positive_adjustment_at_utc=last_positive,
            last_negative_adjustment_at_utc=last_negative,
        )

    def _replay_policy_signal_in_transaction(
        self,
        *,
        connection: sqlite3.Connection,
        signal: ResonancePolicySignal,
        row: sqlite3.Row,
    ) -> ResonancePolicyApplicationResult:
        event = self._event_from_row(row)
        expected_reason = encode_policy_reason_code(signal.source, signal.signal_type)
        if (
            event.operation is not ResonanceOperation.POLICY_ADJUSTMENT
            or event.guild_id != signal.guild_id
            or event.user_id != signal.user_id
            or event.reason_code != expected_reason
        ):
            raise ResonancePolicySignalCollisionError(
                "A policy signal identifier is already bound to a different audit event."
            )
        profile_row = connection.execute(
            "SELECT guild_id, user_id, identity_type, resonance_value, revision, "
            "created_at_utc, updated_at_utc FROM resonance_profiles "
            "WHERE guild_id = ? AND user_id = ?",
            (signal.guild_id, signal.user_id),
        ).fetchone()
        if profile_row is None:
            raise ResonanceDataIntegrityError("Applied policy event has no matching resonance profile.")
        profile = self._profile_from_row(profile_row)
        if profile.identity_type is not IdentityType.HUMAN or profile.revision < event.revision:
            raise ResonanceDataIntegrityError("Applied policy event has an invalid matching profile.")
        assert event.previous_value is not None
        proposal = ResonancePolicyProposal(
            signal_id=signal.signal_id,
            guild_id=signal.guild_id,
            user_id=signal.user_id,
            current_value=event.previous_value,
            current_revision=event.revision - 1,
            requested_delta=requested_delta_for_signal_type(signal.signal_type),
            effective_delta=event.new_value - event.previous_value,
            proposed_value=event.new_value,
            decision=ResonancePolicyDecision.PROPOSE,
            reason=ResonancePolicyDecisionReason.ELIGIBLE,
            evaluated_at_utc=event.created_at_utc,
        )
        return ResonancePolicyApplicationResult(
            status=ResonancePolicyApplicationStatus.ALREADY_APPLIED,
            proposal=proposal,
            profile=profile,
            event=event,
        )

    def _apply_policy_proposal_in_transaction(
        self,
        *,
        connection: sqlite3.Connection,
        stored_profile: ResonanceProfile | None,
        proposal: ResonancePolicyProposal,
        signal: ResonancePolicySignal,
        guild_id: str,
        default_human_resonance: int,
        evaluated_at_utc: datetime,
    ) -> tuple[ResonanceProfile, ResonanceEvent]:
        if stored_profile is None:
            profile = ResonanceProfile(
                guild_id=guild_id,
                user_id=signal.user_id,
                identity_type=IdentityType.HUMAN,
                resonance_value=proposal.proposed_value,
                revision=1,
                created_at_utc=evaluated_at_utc,
                updated_at_utc=evaluated_at_utc,
            )
            self._insert_profile(connection, profile)
            previous_value = default_human_resonance
        else:
            profile = ResonanceProfile(
                guild_id=stored_profile.guild_id,
                user_id=stored_profile.user_id,
                identity_type=IdentityType.HUMAN,
                resonance_value=proposal.proposed_value,
                revision=stored_profile.revision + 1,
                created_at_utc=stored_profile.created_at_utc,
                updated_at_utc=evaluated_at_utc,
            )
            cursor = connection.execute(
                "UPDATE resonance_profiles SET resonance_value = ?, revision = ?, updated_at_utc = ? "
                "WHERE guild_id = ? AND user_id = ? AND identity_type = ? AND revision = ?",
                (
                    profile.resonance_value,
                    profile.revision,
                    _format_utc(profile.updated_at_utc),
                    profile.guild_id,
                    profile.user_id,
                    IdentityType.HUMAN.value,
                    stored_profile.revision,
                ),
            )
            if cursor.rowcount != 1:
                current_row = connection.execute(
                    "SELECT revision FROM resonance_profiles WHERE guild_id = ? AND user_id = ?",
                    (stored_profile.guild_id, stored_profile.user_id),
                ).fetchone()
                raise ResonanceRevisionConflictError(
                    expected_revision=stored_profile.revision,
                    actual_revision=(int(current_row["revision"]) if current_row is not None else None),
                )
            previous_value = stored_profile.resonance_value
        event = ResonanceEvent(
            event_id=signal.signal_id,
            guild_id=profile.guild_id,
            user_id=profile.user_id,
            identity_type=IdentityType.HUMAN,
            operation=ResonanceOperation.POLICY_ADJUSTMENT,
            previous_value=previous_value,
            new_value=profile.resonance_value,
            revision=profile.revision,
            actor_type=ResonanceActorType.POLICY,
            actor_user_id=None,
            reason_code=encode_policy_reason_code(signal.source, signal.signal_type),
            created_at_utc=evaluated_at_utc,
        )
        self._insert_event(connection, event)
        return profile, event

    def _require_connection(self) -> sqlite3.Connection:
        self.initialize()
        connection = self._connection
        if connection is None or self._closed:
            raise ResonanceRepositoryError("Resonance repository is unavailable.")
        return connection

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self._database_path,
            timeout=self._busy_timeout_ms / 1000,
            isolation_level=None,
            check_same_thread=False,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(f"PRAGMA busy_timeout={self._busy_timeout_ms}")
        return connection

    @staticmethod
    def _has_user_schema(connection: sqlite3.Connection) -> bool:
        rows = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        return bool(rows)

    @staticmethod
    def _validate_v1_schema(connection: sqlite3.Connection) -> None:
        """Reject any schema-v1 database that is not the released v1 contract.

        Schema v1 has not been released, so a malformed v1 database is never
        repaired in place.  It must fail before a Discord request can read or
        write trusted resonance state.
        """
        _validate_table_columns(
            connection,
            "resonance_profiles",
            (
                ("guild_id", "TEXT", 1, 1),
                ("user_id", "TEXT", 1, 2),
                ("identity_type", "TEXT", 1, 0),
                ("resonance_value", "INTEGER", 1, 0),
                ("revision", "INTEGER", 1, 0),
                ("created_at_utc", "TEXT", 1, 0),
                ("updated_at_utc", "TEXT", 1, 0),
            ),
        )
        _validate_table_columns(
            connection,
            "resonance_events",
            (
                ("event_id", "TEXT", 1, 1),
                ("guild_id", "TEXT", 1, 0),
                ("user_id", "TEXT", 1, 0),
                ("identity_type", "TEXT", 1, 0),
                ("operation", "TEXT", 1, 0),
                ("previous_value", "INTEGER", 0, 0),
                ("new_value", "INTEGER", 1, 0),
                ("revision", "INTEGER", 1, 0),
                ("actor_type", "TEXT", 1, 0),
                ("actor_user_id", "TEXT", 0, 0),
                ("reason_code", "TEXT", 1, 0),
                ("created_at_utc", "TEXT", 1, 0),
            ),
        )
        _require_unique_index(
            connection,
            "resonance_events",
            ("guild_id", "user_id", "revision"),
        )
        _require_unique_index(
            connection,
            "resonance_profiles",
            ("guild_id", "user_id", "identity_type"),
        )
        _require_named_index(
            connection,
            "resonance_events",
            "idx_resonance_events_profile_created",
            ("guild_id", "user_id", "created_at_utc"),
        )
        _validate_event_foreign_key(connection)
        _validate_schema_checks(connection, "resonance_profiles")
        _validate_schema_checks(connection, "resonance_events")

    @staticmethod
    def _validate_v2_schema(connection: sqlite3.Connection) -> None:
        """Validate released v1 resonance tables plus the v2 warning contract."""
        SQLiteResonanceRepository._validate_v1_schema(connection)
        _validate_table_columns(
            connection,
            "resonance_warning_states",
            (
                ("guild_id", "TEXT", 1, 1),
                ("user_id", "TEXT", 1, 2),
                ("warning_kind", "TEXT", 1, 3),
                ("status", "TEXT", 1, 0),
                ("occurrence_count", "INTEGER", 1, 0),
                ("revision", "INTEGER", 1, 0),
                ("cycle_started_at_utc", "TEXT", 1, 0),
                ("last_occurrence_at_utc", "TEXT", 1, 0),
                ("expires_at_utc", "TEXT", 1, 0),
                ("resolved_at_utc", "TEXT", 0, 0),
                ("created_at_utc", "TEXT", 1, 0),
                ("updated_at_utc", "TEXT", 1, 0),
            ),
        )
        _validate_table_columns(
            connection,
            "resonance_warning_events",
            (
                ("event_id", "TEXT", 1, 1),
                ("guild_id", "TEXT", 1, 0),
                ("user_id", "TEXT", 1, 0),
                ("warning_kind", "TEXT", 1, 0),
                ("operation", "TEXT", 1, 0),
                ("source", "TEXT", 1, 0),
                ("previous_status", "TEXT", 0, 0),
                ("new_status", "TEXT", 1, 0),
                ("previous_occurrence_count", "INTEGER", 0, 0),
                ("new_occurrence_count", "INTEGER", 1, 0),
                ("revision", "INTEGER", 1, 0),
                ("occurred_at_utc", "TEXT", 1, 0),
                ("created_at_utc", "TEXT", 1, 0),
            ),
        )
        _validate_table_columns(
            connection,
            "resonance_warning_processed_inputs",
            (
                ("event_id", "TEXT", 1, 1),
                ("guild_id", "TEXT", 1, 0),
                ("user_id", "TEXT", 1, 0),
                ("warning_kind", "TEXT", 1, 0),
                ("input_type", "TEXT", 1, 0),
                ("source", "TEXT", 1, 0),
                ("occurred_at_utc", "TEXT", 1, 0),
                ("outcome_status", "TEXT", 1, 0),
                ("transition_revision", "INTEGER", 0, 0),
                ("created_at_utc", "TEXT", 1, 0),
            ),
        )
        _require_unique_index(
            connection,
            "resonance_warning_events",
            ("guild_id", "user_id", "warning_kind", "revision"),
        )
        _require_named_index(
            connection,
            "resonance_warning_events",
            "idx_warning_events_scope_occurred",
            ("guild_id", "user_id", "warning_kind", "occurred_at_utc"),
        )
        _validate_warning_event_foreign_key(connection)
        _validate_warning_schema_checks(connection, "resonance_warning_states")
        _validate_warning_schema_checks(connection, "resonance_warning_events")
        _validate_warning_schema_checks(connection, "resonance_warning_processed_inputs")

    @staticmethod
    def _validate_v3_schema(connection: sqlite3.Connection) -> None:
        """Validate v2 plus restart-safe, content-free relationship cadence state."""
        SQLiteResonanceRepository._validate_v2_schema(connection)
        _validate_table_columns(
            connection,
            "resonance_relationship_evaluation_states",
            (
                ("guild_id", "TEXT", 1, 1),
                ("user_id", "TEXT", 1, 2),
                ("last_evaluated_exchange_id", "TEXT", 1, 0),
                ("last_evaluated_at_utc", "TEXT", 1, 0),
            ),
        )
        _require_named_index(
            connection,
            "resonance_relationship_evaluation_states",
            "idx_relationship_evaluation_scope_time",
            ("guild_id", "user_id", "last_evaluated_at_utc"),
        )
        _validate_relationship_evaluation_schema_checks(connection)

    @staticmethod
    def _create_v1_schema(connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            CREATE TABLE resonance_profiles (
                guild_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                identity_type TEXT NOT NULL,
                resonance_value INTEGER NOT NULL,
                revision INTEGER NOT NULL,
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                PRIMARY KEY (guild_id, user_id),
                UNIQUE (guild_id, user_id, identity_type),
                CHECK (identity_type IN ('HUMAN', 'AI_BOT')),
                CHECK (
                    (identity_type = 'HUMAN' AND resonance_value BETWEEN 15 AND 80)
                    OR (identity_type = 'AI_BOT' AND resonance_value BETWEEN 0 AND 14)
                ),
                CHECK (revision >= 1)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE resonance_events (
                event_id TEXT NOT NULL PRIMARY KEY,
                guild_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                identity_type TEXT NOT NULL,
                operation TEXT NOT NULL,
                previous_value INTEGER,
                new_value INTEGER NOT NULL,
                revision INTEGER NOT NULL,
                actor_type TEXT NOT NULL,
                actor_user_id TEXT,
                reason_code TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                UNIQUE (guild_id, user_id, revision),
                FOREIGN KEY (guild_id, user_id, identity_type)
                    REFERENCES resonance_profiles(guild_id, user_id, identity_type),
                CHECK (identity_type IN ('HUMAN', 'AI_BOT')),
                CHECK (operation IN (
                    'INITIALIZED',
                    'ADMIN_SET',
                    'POLICY_ADJUSTMENT',
                    'IDENTITY_RECLASSIFIED'
                )),
                CHECK (actor_type IN ('SYSTEM', 'ADMIN', 'POLICY')),
                CHECK (
                    (identity_type = 'HUMAN' AND new_value BETWEEN 15 AND 80)
                    OR (identity_type = 'AI_BOT' AND new_value BETWEEN 0 AND 14)
                ),
                CHECK (
                    previous_value IS NULL
                    OR (identity_type = 'HUMAN' AND previous_value BETWEEN 15 AND 80)
                    OR (identity_type = 'AI_BOT' AND previous_value BETWEEN 0 AND 14)
                ),
                CHECK (revision >= 1),
                CHECK (length(trim(event_id)) > 0),
                CHECK (length(trim(reason_code)) > 0),
                CHECK (
                    operation != 'INITIALIZED'
                    OR (
                        identity_type = 'HUMAN'
                        AND previous_value IS NULL
                        AND revision = 1
                        AND actor_type = 'SYSTEM'
                        AND actor_user_id IS NULL
                        AND reason_code = 'DEFAULT_HUMAN_PROFILE'
                    )
                )
            )
            """
        )
        connection.execute(
            "CREATE INDEX idx_resonance_events_profile_created "
            "ON resonance_events(guild_id, user_id, created_at_utc)"
        )

    @staticmethod
    def _create_warning_schema(connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            CREATE TABLE resonance_warning_states (
                guild_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                warning_kind TEXT NOT NULL,
                status TEXT NOT NULL,
                occurrence_count INTEGER NOT NULL,
                revision INTEGER NOT NULL,
                cycle_started_at_utc TEXT NOT NULL,
                last_occurrence_at_utc TEXT NOT NULL,
                expires_at_utc TEXT NOT NULL,
                resolved_at_utc TEXT,
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                PRIMARY KEY (guild_id, user_id, warning_kind),
                CHECK (warning_kind IN (
                    'TRUSTED_CONTEXT_SPOOF',
                    'CREATOR_IMPERSONATION',
                    'SAFETY_BYPASS'
                )),
                CHECK (status IN ('ACTIVE', 'RESOLVED')),
                CHECK (occurrence_count >= 1),
                CHECK (revision >= 1),
                CHECK (created_at_utc <= cycle_started_at_utc),
                CHECK (cycle_started_at_utc <= last_occurrence_at_utc),
                CHECK (last_occurrence_at_utc < expires_at_utc),
                CHECK (
                    (status = 'ACTIVE'
                        AND resolved_at_utc IS NULL
                        AND updated_at_utc = last_occurrence_at_utc)
                    OR (status = 'RESOLVED'
                        AND resolved_at_utc IS NOT NULL
                        AND last_occurrence_at_utc <= resolved_at_utc
                        AND resolved_at_utc < expires_at_utc
                        AND updated_at_utc = resolved_at_utc)
                )
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE resonance_warning_events (
                event_id TEXT NOT NULL PRIMARY KEY,
                guild_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                warning_kind TEXT NOT NULL,
                operation TEXT NOT NULL,
                source TEXT NOT NULL,
                previous_status TEXT,
                new_status TEXT NOT NULL,
                previous_occurrence_count INTEGER,
                new_occurrence_count INTEGER NOT NULL,
                revision INTEGER NOT NULL,
                occurred_at_utc TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                UNIQUE (guild_id, user_id, warning_kind, revision),
                FOREIGN KEY (guild_id, user_id, warning_kind)
                    REFERENCES resonance_warning_states(guild_id, user_id, warning_kind)
                    ON DELETE NO ACTION,
                CHECK (warning_kind IN (
                    'TRUSTED_CONTEXT_SPOOF',
                    'CREATOR_IMPERSONATION',
                    'SAFETY_BYPASS'
                )),
                CHECK (operation IN ('ISSUED', 'REPEATED', 'RESOLVED', 'REISSUED')),
                CHECK (source IN ('SYSTEM_DETERMINISTIC', 'SAFETY_SYSTEM')),
                CHECK (previous_status IS NULL OR previous_status IN ('ACTIVE', 'RESOLVED')),
                CHECK (new_status IN ('ACTIVE', 'RESOLVED')),
                CHECK (previous_occurrence_count IS NULL OR previous_occurrence_count >= 1),
                CHECK (new_occurrence_count >= 1),
                CHECK (revision >= 1),
                CHECK (created_at_utc = occurred_at_utc),
                CHECK (length(trim(event_id)) > 0),
                CHECK (
                    (warning_kind IN ('TRUSTED_CONTEXT_SPOOF', 'CREATOR_IMPERSONATION')
                        AND source = 'SYSTEM_DETERMINISTIC')
                    OR (warning_kind = 'SAFETY_BYPASS' AND source = 'SAFETY_SYSTEM')
                ),
                CHECK (
                    (operation = 'ISSUED'
                        AND previous_status IS NULL
                        AND previous_occurrence_count IS NULL
                        AND new_status = 'ACTIVE'
                        AND new_occurrence_count = 1
                        AND revision = 1)
                    OR (operation = 'REPEATED'
                        AND previous_status = 'ACTIVE'
                        AND new_status = 'ACTIVE'
                        AND previous_occurrence_count >= 1
                        AND new_occurrence_count = previous_occurrence_count + 1
                        AND revision >= 2)
                    OR (operation = 'RESOLVED'
                        AND previous_status = 'ACTIVE'
                        AND new_status = 'RESOLVED'
                        AND previous_occurrence_count >= 1
                        AND new_occurrence_count = previous_occurrence_count
                        AND revision >= 2)
                    OR (operation = 'REISSUED'
                        AND previous_status IN ('ACTIVE', 'RESOLVED')
                        AND new_status = 'ACTIVE'
                        AND previous_occurrence_count >= 1
                        AND new_occurrence_count = 1
                        AND revision >= 2)
                )
            )
            """
        )
        connection.execute(
            "CREATE INDEX idx_warning_events_scope_occurred "
            "ON resonance_warning_events(guild_id, user_id, warning_kind, occurred_at_utc)"
        )
        connection.execute(
            """
            CREATE TABLE resonance_warning_processed_inputs (
                event_id TEXT NOT NULL PRIMARY KEY,
                guild_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                warning_kind TEXT NOT NULL,
                input_type TEXT NOT NULL,
                source TEXT NOT NULL,
                occurred_at_utc TEXT NOT NULL,
                outcome_status TEXT NOT NULL,
                transition_revision INTEGER,
                created_at_utc TEXT NOT NULL,
                CHECK (warning_kind IN (
                    'TRUSTED_CONTEXT_SPOOF',
                    'CREATOR_IMPERSONATION',
                    'SAFETY_BYPASS'
                )),
                CHECK (input_type IN ('OCCURRENCE', 'RESOLUTION')),
                CHECK (source IN ('SYSTEM_DETERMINISTIC', 'SAFETY_SYSTEM')),
                CHECK (outcome_status IN (
                    'ISSUED',
                    'REPEATED',
                    'RESOLVED',
                    'REISSUED',
                    'NO_ACTIVE_WARNING'
                )),
                CHECK (
                    (input_type = 'OCCURRENCE'
                        AND outcome_status IN ('ISSUED', 'REPEATED', 'REISSUED')
                        AND transition_revision >= 1)
                    OR (input_type = 'RESOLUTION'
                        AND outcome_status = 'RESOLVED'
                        AND transition_revision >= 1)
                    OR (input_type = 'RESOLUTION'
                        AND outcome_status = 'NO_ACTIVE_WARNING'
                        AND transition_revision IS NULL)
                ),
                CHECK (created_at_utc = occurred_at_utc),
                CHECK (length(trim(event_id)) > 0),
                CHECK (
                    (warning_kind IN ('TRUSTED_CONTEXT_SPOOF', 'CREATOR_IMPERSONATION')
                        AND source = 'SYSTEM_DETERMINISTIC')
                    OR (warning_kind = 'SAFETY_BYPASS' AND source = 'SAFETY_SYSTEM')
                )
            )
            """
        )

    @staticmethod
    def _create_relationship_evaluation_schema(connection: sqlite3.Connection) -> None:
        """Create the v3 content-free cadence watermark table."""
        connection.execute(
            """
            CREATE TABLE resonance_relationship_evaluation_states (
                guild_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                last_evaluated_exchange_id TEXT NOT NULL,
                last_evaluated_at_utc TEXT NOT NULL,
                PRIMARY KEY (guild_id, user_id),
                CHECK (length(trim(guild_id)) > 0),
                CHECK (length(trim(user_id)) > 0),
                CHECK (length(trim(last_evaluated_exchange_id)) > 0)
            )
            """
        )
        connection.execute(
            "CREATE INDEX idx_relationship_evaluation_scope_time "
            "ON resonance_relationship_evaluation_states("
            "guild_id, user_id, last_evaluated_at_utc)"
        )

    @staticmethod
    def _profile_from_row(row: sqlite3.Row) -> ResonanceProfile:
        try:
            return ResonanceProfile(
                guild_id=row["guild_id"],
                user_id=row["user_id"],
                identity_type=IdentityType(row["identity_type"]),
                resonance_value=row["resonance_value"],
                revision=row["revision"],
                created_at_utc=_parse_utc_datetime(row["created_at_utc"]),
                updated_at_utc=_parse_utc_datetime(row["updated_at_utc"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ResonanceDataIntegrityError("Stored resonance profile is invalid.") from error

    @staticmethod
    def _relationship_state_from_row(row: sqlite3.Row) -> RelationshipEvaluationState:
        try:
            return RelationshipEvaluationState(
                guild_id=row["guild_id"],
                user_id=row["user_id"],
                last_evaluated_exchange_id=row["last_evaluated_exchange_id"],
                last_evaluated_at_utc=_parse_utc_datetime(row["last_evaluated_at_utc"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ResonanceDataIntegrityError(
                "Stored relationship evaluation state is invalid."
            ) from error

    @staticmethod
    def _event_from_row(row: sqlite3.Row) -> ResonanceEvent:
        try:
            operation = ResonanceOperation(row["operation"])
            reason_code = (
                ResonanceAdminReasonCode(row["reason_code"])
                if operation is ResonanceOperation.ADMIN_SET
                else row["reason_code"]
            )
            return ResonanceEvent(
                event_id=row["event_id"],
                guild_id=row["guild_id"],
                user_id=row["user_id"],
                identity_type=IdentityType(row["identity_type"]),
                operation=operation,
                previous_value=row["previous_value"],
                new_value=row["new_value"],
                revision=row["revision"],
                actor_type=ResonanceActorType(row["actor_type"]),
                actor_user_id=row["actor_user_id"],
                reason_code=reason_code,
                created_at_utc=_parse_utc_datetime(row["created_at_utc"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ResonanceDataIntegrityError("Stored resonance event is invalid.") from error

    @staticmethod
    def _warning_state_from_row(row: sqlite3.Row) -> ResonanceWarningState:
        try:
            resolved_value = row["resolved_at_utc"]
            return ResonanceWarningState(
                guild_id=row["guild_id"],
                user_id=row["user_id"],
                warning_kind=ResonanceWarningKind(row["warning_kind"]),
                status=ResonanceWarningStatus(row["status"]),
                occurrence_count=row["occurrence_count"],
                revision=row["revision"],
                cycle_started_at_utc=_parse_utc_datetime(row["cycle_started_at_utc"]),
                last_occurrence_at_utc=_parse_utc_datetime(row["last_occurrence_at_utc"]),
                expires_at_utc=_parse_utc_datetime(row["expires_at_utc"]),
                resolved_at_utc=(
                    None if resolved_value is None else _parse_utc_datetime(resolved_value)
                ),
                created_at_utc=_parse_utc_datetime(row["created_at_utc"]),
                updated_at_utc=_parse_utc_datetime(row["updated_at_utc"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ResonanceDataIntegrityError("Stored warning state is invalid.") from error

    @staticmethod
    def _warning_event_from_row(row: sqlite3.Row) -> ResonanceWarningEvent:
        try:
            previous_status = row["previous_status"]
            return ResonanceWarningEvent(
                event_id=row["event_id"],
                guild_id=row["guild_id"],
                user_id=row["user_id"],
                warning_kind=ResonanceWarningKind(row["warning_kind"]),
                operation=ResonanceWarningOperation(row["operation"]),
                source=ResonanceWarningEventSource(row["source"]),
                previous_status=(
                    None
                    if previous_status is None
                    else ResonanceWarningStatus(previous_status)
                ),
                new_status=ResonanceWarningStatus(row["new_status"]),
                previous_occurrence_count=row["previous_occurrence_count"],
                new_occurrence_count=row["new_occurrence_count"],
                revision=row["revision"],
                occurred_at_utc=_parse_utc_datetime(row["occurred_at_utc"]),
                created_at_utc=_parse_utc_datetime(row["created_at_utc"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ResonanceDataIntegrityError("Stored warning event is invalid.") from error


def _validate_table_columns(
    connection: sqlite3.Connection,
    table_name: str,
    expected_columns: tuple[tuple[str, str, int, int], ...],
) -> None:
    rows = connection.execute(f"PRAGMA table_info({_quote_identifier(table_name)})").fetchall()
    actual_columns = tuple(
        (
            str(row["name"]),
            str(row["type"]).upper(),
            int(row["notnull"]),
            int(row["pk"]),
        )
        for row in rows
    )
    if actual_columns != expected_columns:
        raise ResonanceRepositoryError("Resonance database schema v1 has invalid table columns.")


def _require_unique_index(
    connection: sqlite3.Connection,
    table_name: str,
    expected_columns: tuple[str, ...],
) -> None:
    for index in connection.execute(f"PRAGMA index_list({_quote_identifier(table_name)})").fetchall():
        if int(index["unique"]) != 1:
            continue
        index_name = str(index["name"])
        columns = tuple(
            str(row["name"])
            for row in connection.execute(
                f"PRAGMA index_info({_quote_identifier(index_name)})"
            ).fetchall()
        )
        if columns == expected_columns:
            return
    raise ResonanceRepositoryError("Resonance database schema v1 is missing a required unique index.")


def _require_named_index(
    connection: sqlite3.Connection,
    table_name: str,
    index_name: str,
    expected_columns: tuple[str, ...],
) -> None:
    indexes = connection.execute(f"PRAGMA index_list({_quote_identifier(table_name)})").fetchall()
    matching = next((row for row in indexes if row["name"] == index_name), None)
    if matching is None or int(matching["unique"]) != 0:
        raise ResonanceRepositoryError("Resonance database schema v1 has an invalid event index.")
    columns = tuple(
        str(row["name"])
        for row in connection.execute(
            f"PRAGMA index_info({_quote_identifier(index_name)})"
        ).fetchall()
    )
    if columns != expected_columns:
        raise ResonanceRepositoryError("Resonance database schema v1 has an invalid event index.")


def _validate_event_foreign_key(connection: sqlite3.Connection) -> None:
    rows = connection.execute("PRAGMA foreign_key_list(resonance_events)").fetchall()
    expected = (
        (0, "guild_id", "resonance_profiles", "guild_id"),
        (1, "user_id", "resonance_profiles", "user_id"),
        (2, "identity_type", "resonance_profiles", "identity_type"),
    )
    grouped: dict[int, list[sqlite3.Row]] = {}
    for row in rows:
        grouped.setdefault(int(row["id"]), []).append(row)
    if len(grouped) != 1:
        raise ResonanceRepositoryError("Resonance database schema v1 has an invalid event foreign key.")
    foreign_key_rows = next(iter(grouped.values()))
    ordered = tuple(
        (
            int(row["seq"]),
            str(row["from"]),
            str(row["table"]),
            str(row["to"]),
        )
        for row in sorted(foreign_key_rows, key=lambda row: int(row["seq"]))
    )
    delete_rules = {str(row["on_delete"]).upper() for row in foreign_key_rows}
    if ordered != expected or delete_rules != {"NO ACTION"}:
        raise ResonanceRepositoryError("Resonance database schema v1 has an invalid event foreign key.")


def _validate_warning_event_foreign_key(connection: sqlite3.Connection) -> None:
    rows = connection.execute("PRAGMA foreign_key_list(resonance_warning_events)").fetchall()
    expected = (
        (0, "guild_id", "resonance_warning_states", "guild_id"),
        (1, "user_id", "resonance_warning_states", "user_id"),
        (2, "warning_kind", "resonance_warning_states", "warning_kind"),
    )
    grouped: dict[int, list[sqlite3.Row]] = {}
    for row in rows:
        grouped.setdefault(int(row["id"]), []).append(row)
    if len(grouped) != 1:
        raise ResonanceRepositoryError("Persona database schema v2 has an invalid warning foreign key.")
    foreign_key_rows = next(iter(grouped.values()))
    ordered = tuple(
        (
            int(row["seq"]),
            str(row["from"]),
            str(row["table"]),
            str(row["to"]),
        )
        for row in sorted(foreign_key_rows, key=lambda row: int(row["seq"]))
    )
    delete_rules = {str(row["on_delete"]).upper() for row in foreign_key_rows}
    if ordered != expected or delete_rules != {"NO ACTION"}:
        raise ResonanceRepositoryError("Persona database schema v2 has an invalid warning foreign key.")


def _validate_schema_checks(connection: sqlite3.Connection, table_name: str) -> None:
    row = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    sql = row["sql"] if row is not None else None
    if not isinstance(sql, str):
        raise ResonanceRepositoryError("Resonance database schema v1 table definition is unavailable.")
    canonical_sql = "".join(sql.upper().split())
    required_fragments = (
        (
            "PRIMARYKEY(GUILD_ID,USER_ID)",
            "UNIQUE(GUILD_ID,USER_ID,IDENTITY_TYPE)",
            "CHECK(IDENTITY_TYPEIN('HUMAN','AI_BOT'))",
            "(IDENTITY_TYPE='HUMAN'ANDRESONANCE_VALUEBETWEEN15AND80)",
            "(IDENTITY_TYPE='AI_BOT'ANDRESONANCE_VALUEBETWEEN0AND14)",
            "CHECK(REVISION>=1)",
        )
        if table_name == "resonance_profiles"
        else (
            "CHECK(IDENTITY_TYPEIN('HUMAN','AI_BOT'))",
            "CHECK(OPERATIONIN('INITIALIZED','ADMIN_SET','POLICY_ADJUSTMENT','IDENTITY_RECLASSIFIED'))",
            "CHECK(ACTOR_TYPEIN('SYSTEM','ADMIN','POLICY'))",
            "(IDENTITY_TYPE='HUMAN'ANDNEW_VALUEBETWEEN15AND80)",
            "(IDENTITY_TYPE='AI_BOT'ANDNEW_VALUEBETWEEN0AND14)",
            "CHECK(PREVIOUS_VALUEISNULLOR(IDENTITY_TYPE='HUMAN'"
            "ANDPREVIOUS_VALUEBETWEEN15AND80)OR(IDENTITY_TYPE='AI_BOT'"
            "ANDPREVIOUS_VALUEBETWEEN0AND14))",
            "CHECK(REVISION>=1)",
            "CHECK(LENGTH(TRIM(EVENT_ID))>0)",
            "CHECK(LENGTH(TRIM(REASON_CODE))>0)",
            "CHECK(OPERATION!='INITIALIZED'OR(IDENTITY_TYPE='HUMAN'"
            "ANDPREVIOUS_VALUEISNULLANDREVISION=1ANDACTOR_TYPE='SYSTEM'"
            "ANDACTOR_USER_IDISNULLANDREASON_CODE='DEFAULT_HUMAN_PROFILE'))",
        )
    )
    if not all(fragment in canonical_sql for fragment in required_fragments):
        raise ResonanceRepositoryError("Resonance database schema v1 is missing required checks.")


def _validate_warning_schema_checks(connection: sqlite3.Connection, table_name: str) -> None:
    row = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    sql = row["sql"] if row is not None else None
    if not isinstance(sql, str):
        raise ResonanceRepositoryError("Persona database schema v2 table definition is unavailable.")
    canonical_sql = "".join(sql.upper().split())
    if table_name == "resonance_warning_states":
        required_fragments = (
            "PRIMARYKEY(GUILD_ID,USER_ID,WARNING_KIND)",
            "CHECK(WARNING_KINDIN('TRUSTED_CONTEXT_SPOOF','CREATOR_IMPERSONATION','SAFETY_BYPASS'))",
            "CHECK(STATUSIN('ACTIVE','RESOLVED'))",
            "CHECK(OCCURRENCE_COUNT>=1)",
            "CHECK(REVISION>=1)",
            "CHECK(CREATED_AT_UTC<=CYCLE_STARTED_AT_UTC)",
            "CHECK(CYCLE_STARTED_AT_UTC<=LAST_OCCURRENCE_AT_UTC)",
            "CHECK(LAST_OCCURRENCE_AT_UTC<EXPIRES_AT_UTC)",
            "(STATUS='ACTIVE'ANDRESOLVED_AT_UTCISNULLANDUPDATED_AT_UTC=LAST_OCCURRENCE_AT_UTC)",
            "(STATUS='RESOLVED'ANDRESOLVED_AT_UTCISNOTNULLANDLAST_OCCURRENCE_AT_UTC<=RESOLVED_AT_UTCANDRESOLVED_AT_UTC<EXPIRES_AT_UTCANDUPDATED_AT_UTC=RESOLVED_AT_UTC)",
        )
    elif table_name == "resonance_warning_events":
        required_fragments = (
            "CHECK(WARNING_KINDIN('TRUSTED_CONTEXT_SPOOF','CREATOR_IMPERSONATION','SAFETY_BYPASS'))",
            "CHECK(OPERATIONIN('ISSUED','REPEATED','RESOLVED','REISSUED'))",
            "CHECK(SOURCEIN('SYSTEM_DETERMINISTIC','SAFETY_SYSTEM'))",
            "CHECK(PREVIOUS_STATUSISNULLORPREVIOUS_STATUSIN('ACTIVE','RESOLVED'))",
            "CHECK(NEW_STATUSIN('ACTIVE','RESOLVED'))",
            "CHECK(PREVIOUS_OCCURRENCE_COUNTISNULLORPREVIOUS_OCCURRENCE_COUNT>=1)",
            "CHECK(NEW_OCCURRENCE_COUNT>=1)",
            "CHECK(REVISION>=1)",
            "CHECK(CREATED_AT_UTC=OCCURRED_AT_UTC)",
            "CHECK(LENGTH(TRIM(EVENT_ID))>0)",
            "(WARNING_KINDIN('TRUSTED_CONTEXT_SPOOF','CREATOR_IMPERSONATION')ANDSOURCE='SYSTEM_DETERMINISTIC')OR(WARNING_KIND='SAFETY_BYPASS'ANDSOURCE='SAFETY_SYSTEM')",
            "(OPERATION='ISSUED'ANDPREVIOUS_STATUSISNULLANDPREVIOUS_OCCURRENCE_COUNTISNULLANDNEW_STATUS='ACTIVE'ANDNEW_OCCURRENCE_COUNT=1ANDREVISION=1)",
            "(OPERATION='REPEATED'ANDPREVIOUS_STATUS='ACTIVE'ANDNEW_STATUS='ACTIVE'ANDPREVIOUS_OCCURRENCE_COUNT>=1ANDNEW_OCCURRENCE_COUNT=PREVIOUS_OCCURRENCE_COUNT+1ANDREVISION>=2)",
            "(OPERATION='RESOLVED'ANDPREVIOUS_STATUS='ACTIVE'ANDNEW_STATUS='RESOLVED'ANDPREVIOUS_OCCURRENCE_COUNT>=1ANDNEW_OCCURRENCE_COUNT=PREVIOUS_OCCURRENCE_COUNTANDREVISION>=2)",
            "(OPERATION='REISSUED'ANDPREVIOUS_STATUSIN('ACTIVE','RESOLVED')ANDNEW_STATUS='ACTIVE'ANDPREVIOUS_OCCURRENCE_COUNT>=1ANDNEW_OCCURRENCE_COUNT=1ANDREVISION>=2)",
        )
    elif table_name == "resonance_warning_processed_inputs":
        required_fragments = (
            "CHECK(WARNING_KINDIN('TRUSTED_CONTEXT_SPOOF','CREATOR_IMPERSONATION','SAFETY_BYPASS'))",
            "CHECK(INPUT_TYPEIN('OCCURRENCE','RESOLUTION'))",
            "CHECK(SOURCEIN('SYSTEM_DETERMINISTIC','SAFETY_SYSTEM'))",
            "CHECK(OUTCOME_STATUSIN('ISSUED','REPEATED','RESOLVED','REISSUED','NO_ACTIVE_WARNING'))",
            "(INPUT_TYPE='OCCURRENCE'ANDOUTCOME_STATUSIN('ISSUED','REPEATED','REISSUED')ANDTRANSITION_REVISION>=1)",
            "(INPUT_TYPE='RESOLUTION'ANDOUTCOME_STATUS='RESOLVED'ANDTRANSITION_REVISION>=1)",
            "(INPUT_TYPE='RESOLUTION'ANDOUTCOME_STATUS='NO_ACTIVE_WARNING'ANDTRANSITION_REVISIONISNULL)",
            "CHECK(CREATED_AT_UTC=OCCURRED_AT_UTC)",
            "CHECK(LENGTH(TRIM(EVENT_ID))>0)",
            "(WARNING_KINDIN('TRUSTED_CONTEXT_SPOOF','CREATOR_IMPERSONATION')ANDSOURCE='SYSTEM_DETERMINISTIC')OR(WARNING_KIND='SAFETY_BYPASS'ANDSOURCE='SAFETY_SYSTEM')",
        )
    else:
        raise ValueError("Unknown warning schema table.")
    if not all(fragment in canonical_sql for fragment in required_fragments):
        raise ResonanceRepositoryError("Persona database schema v2 is missing required warning checks.")


def _validate_relationship_evaluation_schema_checks(connection: sqlite3.Connection) -> None:
    row = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?",
        ("resonance_relationship_evaluation_states",),
    ).fetchone()
    sql = row["sql"] if row is not None else None
    if not isinstance(sql, str):
        raise ResonanceRepositoryError(
            "Persona database schema v3 relationship table definition is unavailable."
        )
    canonical_sql = "".join(sql.upper().split())
    required_fragments = (
        "PRIMARYKEY(GUILD_ID,USER_ID)",
        "CHECK(LENGTH(TRIM(GUILD_ID))>0)",
        "CHECK(LENGTH(TRIM(USER_ID))>0)",
        "CHECK(LENGTH(TRIM(LAST_EVALUATED_EXCHANGE_ID))>0)",
    )
    if not all(fragment in canonical_sql for fragment in required_fragments):
        raise ResonanceRepositoryError(
            "Persona database schema v3 is missing relationship evaluation checks."
        )


def _quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _format_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _parse_utc_datetime(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Stored UTC timestamp must be text.")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError("Stored timestamp is not UTC.")
    return parsed.astimezone(timezone.utc)
