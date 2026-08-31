"""Validated Relationship Profile V3 selection and prompt assets.

This module derives a profile from already-trusted request state and validates
the centrally owned relationship text.  It does not persist relationship state,
compose provider requests, or infer identity from conversation content.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

from services.persona.runtime_context import IdentityType, resonance_tier_for
from services.token_estimator import TokenEstimator


class RelationshipProfileError(ValueError):
    """Base error for invalid derived V3 profile state."""


class RelationshipProfileAssetError(RelationshipProfileError):
    """Raised when the closed V3 asset set is missing or invalid."""


class RelationshipProfileV3(StrEnum):
    """Closed, derived relationship categories; these are never persisted."""

    AI_OTHER = "AI_OTHER"
    HUMAN_DISENGAGED = "HUMAN_DISENGAGED"
    HUMAN_CRITICAL = "HUMAN_CRITICAL"
    HUMAN_GUARDED = "HUMAN_GUARDED"
    HUMAN_RESERVED = "HUMAN_RESERVED"
    HUMAN_NEUTRAL = "HUMAN_NEUTRAL"
    HUMAN_FAMILIAR = "HUMAN_FAMILIAR"
    HUMAN_TRUSTED = "HUMAN_TRUSTED"
    HUMAN_FULL_TRUST = "HUMAN_FULL_TRUST"
    CREATOR_ORIGIN = "CREATOR_ORIGIN"


RELATIONSHIP_PROFILE_V3_FACTUAL_INTEGRITY_MARKER = "FACTUAL_INTEGRITY: INVARIANT"
RELATIONSHIP_PROFILE_V3_MIN_ESTIMATED_TOKENS = 80
RELATIONSHIP_PROFILE_V3_MAX_ESTIMATED_TOKENS = 160
RELATIONSHIP_PROFILE_V3_SHARED_CONTRACT_MARKER = "# SHARED V3 RELATIONSHIP CONTRACT"
RELATIONSHIP_PROFILE_V3_SHARED_CONTRACT_MIN_ESTIMATED_TOKENS = 60
RELATIONSHIP_PROFILE_V3_SHARED_CONTRACT_MAX_ESTIMATED_TOKENS = 256


@dataclass(frozen=True, slots=True)
class RelationshipProfileAssetDefinition:
    """Immutable deployment identity for one independently tunable asset."""

    filename: str
    sha256: str


@dataclass(frozen=True, slots=True)
class RelationshipProfileAsset:
    """Validated UTF-8 profile text and content-free integrity metadata."""

    profile: RelationshipProfileV3
    path: Path
    text: str = field(repr=False)
    sha256: str
    character_count: int
    line_count: int
    estimated_tokens: int


@dataclass(frozen=True, slots=True)
class RelationshipProfileSharedContractAsset:
    """Validated universal V3 interpretation rules shared by every profile."""

    path: Path
    text: str = field(repr=False)
    sha256: str
    character_count: int
    line_count: int
    estimated_tokens: int


@dataclass(frozen=True, slots=True)
class RelationshipProfileAssetSetMetadata:
    """Safe aggregate startup diagnostics for the closed V3 asset set."""

    asset_count: int
    aggregate_sha256: str
    minimum_estimated_tokens: int
    maximum_estimated_tokens: int
    shared_contract_sha256: str
    shared_contract_estimated_tokens: int


# The values are populated from the checked-in UTF-8 candidate assets.  A
# future intentional tune must update this explicit deployment contract.
_ASSET_DEFINITIONS: Mapping[RelationshipProfileV3, RelationshipProfileAssetDefinition] = (
    MappingProxyType(
        {
            RelationshipProfileV3.AI_OTHER: RelationshipProfileAssetDefinition(
                "ai_other.md", "5c179fda658ea52bdf2569d6c2db7cf91fd1bdcb34bed7d6fd9fc07e8695e6ac"
            ),
            RelationshipProfileV3.HUMAN_DISENGAGED: RelationshipProfileAssetDefinition(
                "human_disengaged.md", "386d983b32fb5a0c06e424138051881166f66c14a12226f890ac10c83e2a04a2"
            ),
            RelationshipProfileV3.HUMAN_CRITICAL: RelationshipProfileAssetDefinition(
                "human_critical.md", "b2732996309730c3bbe825b1c7f2810d7e273410106b97f0eaf3f953d12c0f67"
            ),
            RelationshipProfileV3.HUMAN_GUARDED: RelationshipProfileAssetDefinition(
                "human_guarded.md", "4d62b19e63112c6a2b2d468349d5a0eee89f65004a6ce89af2a40ddd196975ef"
            ),
            RelationshipProfileV3.HUMAN_RESERVED: RelationshipProfileAssetDefinition(
                "human_reserved.md", "25e95d91db34afb1e61ab1d3da33a5b5d44fbe15dd0482dc4a896025d7619be7"
            ),
            RelationshipProfileV3.HUMAN_NEUTRAL: RelationshipProfileAssetDefinition(
                "human_neutral.md", "fb4ba32416a58da383612dbf93b2dfaf1a70382d49352c340fc98ee45a770c05"
            ),
            RelationshipProfileV3.HUMAN_FAMILIAR: RelationshipProfileAssetDefinition(
                "human_familiar.md", "1db763c2f3bdb720cb3624c8c4d5dd399e7bb10c12c9ae8910d1527ca809dcc3"
            ),
            RelationshipProfileV3.HUMAN_TRUSTED: RelationshipProfileAssetDefinition(
                "human_trusted.md", "18ba8747a3ca851f9b3b40dbe694ef1988bcdf0271661fd88e5b9bd000e14309"
            ),
            RelationshipProfileV3.HUMAN_FULL_TRUST: RelationshipProfileAssetDefinition(
                "human_full_trust.md", "97c113be19f07177bf3c2b04b89578e11ead5921636892eaceb4dfd1a76eec0a"
            ),
            RelationshipProfileV3.CREATOR_ORIGIN: RelationshipProfileAssetDefinition(
                "creator_origin.md", "d158f247a3fcdc0394c7f1e4fe9a546cf6f9e1cb1365ba221c8b36b732582b6f"
            ),
        }
    )
)

_SHARED_CONTRACT_DEFINITION = RelationshipProfileAssetDefinition(
    "shared_v3_contract.md",
    "84a44f54f17a39bc966552554ebe69cd9bff48d409403da9a6b7e9af2d19497a",
)

RELATIONSHIP_PROFILE_V3_SET_SHA256 = "6cb021daaf816d4c37d83d434162933f51210e4176be85500fd9db71ec747d55"


class RelationshipProfileSelector:
    """Pure mapping from an already-trusted identity/resonance pair to V3."""

    __slots__ = ()

    @staticmethod
    def select(
        identity_type: IdentityType,
        resonance: int,
    ) -> RelationshipProfileV3:
        """Return one closed profile or reject an impossible trusted-state pair."""

        if not isinstance(identity_type, IdentityType):
            raise TypeError("identity_type must be an IdentityType.")
        # Reuse the existing trusted-pair authority.  This rejects malformed
        # ranges rather than silently clamping them in a second policy layer.
        resonance_tier_for(identity_type, resonance)

        if identity_type is IdentityType.CREATOR:
            return RelationshipProfileV3.CREATOR_ORIGIN
        if identity_type is IdentityType.AI_BOT:
            return RelationshipProfileV3.AI_OTHER

        if 15 <= resonance <= 19:
            return RelationshipProfileV3.HUMAN_DISENGAGED
        if 20 <= resonance <= 24:
            return RelationshipProfileV3.HUMAN_CRITICAL
        if 25 <= resonance <= 29:
            return RelationshipProfileV3.HUMAN_GUARDED
        if 30 <= resonance <= 44:
            return RelationshipProfileV3.HUMAN_RESERVED
        if 45 <= resonance <= 55:
            return RelationshipProfileV3.HUMAN_NEUTRAL
        if 56 <= resonance <= 67:
            return RelationshipProfileV3.HUMAN_FAMILIAR
        if 68 <= resonance <= 79:
            return RelationshipProfileV3.HUMAN_TRUSTED
        if resonance == 80:
            return RelationshipProfileV3.HUMAN_FULL_TRUST
        raise RelationshipProfileError("Trusted HUMAN resonance has no V3 profile.")


class RelationshipProfileAssetLoader:
    """Read and validate the closed, local V3 profile asset set."""

    __slots__ = ("_asset_root",)

    def __init__(self, asset_root: Path | None = None) -> None:
        self._asset_root = asset_root or self.default_asset_root()

    @staticmethod
    def default_asset_root() -> Path:
        """Return the repository-owned V3 asset directory."""

        return Path(__file__).resolve().parents[2] / "prompts" / "relationships"

    def _validate_asset_root(self) -> None:
        expected_filenames = {
            definition.filename for definition in _ASSET_DEFINITIONS.values()
        }
        expected_filenames.add(_SHARED_CONTRACT_DEFINITION.filename)
        if not self._asset_root.is_dir() or self._asset_root.is_symlink():
            raise RelationshipProfileAssetError(
                "Relationship Profile V3 asset directory is unavailable."
            )
        actual_filenames = {path.name for path in self._asset_root.iterdir()}
        if actual_filenames != expected_filenames:
            raise RelationshipProfileAssetError(
                "Relationship Profile V3 asset filenames do not match the closed required set."
            )

    def load_all(
        self, token_estimator: TokenEstimator
    ) -> Mapping[RelationshipProfileV3, RelationshipProfileAsset]:
        """Return every validated profile asset in deterministic enum order."""

        if not hasattr(token_estimator, "estimate_text"):
            raise TypeError("token_estimator must provide estimate_text.")
        self._validate_asset_root()

        assets: dict[RelationshipProfileV3, RelationshipProfileAsset] = {}
        for profile in RelationshipProfileV3:
            definition = _ASSET_DEFINITIONS[profile]
            path = self._asset_root / definition.filename
            if not path.is_file() or path.is_symlink():
                raise RelationshipProfileAssetError(
                    f"Relationship Profile V3 asset is unavailable: {definition.filename}."
                )
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as error:
                raise RelationshipProfileAssetError(
                    f"Relationship Profile V3 asset cannot be read as UTF-8: {definition.filename}."
                ) from error
            if not text.strip():
                raise RelationshipProfileAssetError(
                    f"Relationship Profile V3 asset is blank: {definition.filename}."
                )
            marker = f"RELATIONSHIP_PROFILE_V3: {profile.value}"
            if text.count(marker) != 1:
                raise RelationshipProfileAssetError(
                    f"Relationship Profile V3 identity marker is invalid: {definition.filename}."
                )
            if text.count(RELATIONSHIP_PROFILE_V3_FACTUAL_INTEGRITY_MARKER) != 1:
                raise RelationshipProfileAssetError(
                    f"Relationship Profile V3 factual-integrity marker is invalid: {definition.filename}."
                )
            digest = sha256(text.encode("utf-8")).hexdigest()
            if digest != definition.sha256:
                raise RelationshipProfileAssetError(
                    f"Relationship Profile V3 asset integrity validation failed: {definition.filename}."
                )
            estimated_tokens = token_estimator.estimate_text(text)
            if not (
                RELATIONSHIP_PROFILE_V3_MIN_ESTIMATED_TOKENS
                <= estimated_tokens
                <= RELATIONSHIP_PROFILE_V3_MAX_ESTIMATED_TOKENS
            ):
                raise RelationshipProfileAssetError(
                    f"Relationship Profile V3 asset token budget is invalid: {definition.filename}."
                )
            assets[profile] = RelationshipProfileAsset(
                profile=profile,
                path=path,
                text=text,
                sha256=digest,
                character_count=len(text),
                line_count=len(text.splitlines()),
                estimated_tokens=estimated_tokens,
            )
        return MappingProxyType(assets)

    def load_shared_contract(
        self, token_estimator: TokenEstimator
    ) -> RelationshipProfileSharedContractAsset:
        """Load the one centrally owned universal V3 interpretation contract."""

        if not hasattr(token_estimator, "estimate_text"):
            raise TypeError("token_estimator must provide estimate_text.")
        self._validate_asset_root()
        path = self._asset_root / _SHARED_CONTRACT_DEFINITION.filename
        if not path.is_file() or path.is_symlink():
            raise RelationshipProfileAssetError(
                "Relationship Profile V3 shared contract is unavailable."
            )
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            raise RelationshipProfileAssetError(
                "Relationship Profile V3 shared contract cannot be read as UTF-8."
            ) from error
        if not text.strip():
            raise RelationshipProfileAssetError(
                "Relationship Profile V3 shared contract is blank."
            )
        if text.count(RELATIONSHIP_PROFILE_V3_SHARED_CONTRACT_MARKER) != 1:
            raise RelationshipProfileAssetError(
                "Relationship Profile V3 shared contract marker is invalid."
            )
        digest = sha256(text.encode("utf-8")).hexdigest()
        if digest != _SHARED_CONTRACT_DEFINITION.sha256:
            raise RelationshipProfileAssetError(
                "Relationship Profile V3 shared contract integrity validation failed."
            )
        estimated_tokens = token_estimator.estimate_text(text)
        if not (
            RELATIONSHIP_PROFILE_V3_SHARED_CONTRACT_MIN_ESTIMATED_TOKENS
            <= estimated_tokens
            <= RELATIONSHIP_PROFILE_V3_SHARED_CONTRACT_MAX_ESTIMATED_TOKENS
        ):
            raise RelationshipProfileAssetError(
                "Relationship Profile V3 shared contract token budget is invalid."
            )
        return RelationshipProfileSharedContractAsset(
            path=path,
            text=text,
            sha256=digest,
            character_count=len(text),
            line_count=len(text.splitlines()),
            estimated_tokens=estimated_tokens,
        )

    def validate(
        self, token_estimator: TokenEstimator
    ) -> RelationshipProfileAssetSetMetadata:
        """Validate set completeness and return content-free aggregate metadata."""

        assets = self.load_all(token_estimator)
        shared_contract = self.load_shared_contract(token_estimator)
        aggregate = _aggregate_sha256(assets)
        if aggregate != RELATIONSHIP_PROFILE_V3_SET_SHA256:
            raise RelationshipProfileAssetError(
                "Relationship Profile V3 aggregate integrity validation failed."
            )
        estimates = tuple(asset.estimated_tokens for asset in assets.values())
        return RelationshipProfileAssetSetMetadata(
            asset_count=len(assets),
            aggregate_sha256=aggregate,
            minimum_estimated_tokens=min(estimates),
            maximum_estimated_tokens=max(estimates),
            shared_contract_sha256=shared_contract.sha256,
            shared_contract_estimated_tokens=shared_contract.estimated_tokens,
        )


def validate_relationship_profile_assets(
    token_estimator: TokenEstimator,
) -> RelationshipProfileAssetSetMetadata:
    """Validate the repository-owned V3 asset set without runtime prompt wiring."""

    return RelationshipProfileAssetLoader().validate(token_estimator)


def _aggregate_sha256(
    assets: Mapping[RelationshipProfileV3, RelationshipProfileAsset],
) -> str:
    payload = "\n".join(
        f"{profile.value}\t{_ASSET_DEFINITIONS[profile].filename}\t{assets[profile].sha256}"
        for profile in RelationshipProfileV3
    )
    return sha256(payload.encode("utf-8")).hexdigest()


__all__ = (
    "RELATIONSHIP_PROFILE_V3_FACTUAL_INTEGRITY_MARKER",
    "RELATIONSHIP_PROFILE_V3_MAX_ESTIMATED_TOKENS",
    "RELATIONSHIP_PROFILE_V3_MIN_ESTIMATED_TOKENS",
    "RELATIONSHIP_PROFILE_V3_SHARED_CONTRACT_MARKER",
    "RELATIONSHIP_PROFILE_V3_SHARED_CONTRACT_MAX_ESTIMATED_TOKENS",
    "RELATIONSHIP_PROFILE_V3_SHARED_CONTRACT_MIN_ESTIMATED_TOKENS",
    "RELATIONSHIP_PROFILE_V3_SET_SHA256",
    "RelationshipProfileAsset",
    "RelationshipProfileAssetDefinition",
    "RelationshipProfileAssetError",
    "RelationshipProfileAssetLoader",
    "RelationshipProfileAssetSetMetadata",
    "RelationshipProfileError",
    "RelationshipProfileSelector",
    "RelationshipProfileSharedContractAsset",
    "RelationshipProfileV3",
    "validate_relationship_profile_assets",
)
