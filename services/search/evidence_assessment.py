"""Deterministic, candidate-scoped source and page evidence assessments.

The functions here make no network calls and never treat a high-ranking domain
as relevant by itself.  They operate on bounded search titles, headings, and
passages already collected for the current request.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum
from urllib.parse import urlsplit


class OfficialSourceType(str, Enum):
    PRODUCT_PAGE = "product_page"
    SUPPORT_PAGE = "support_page"
    RELEASE_NOTE = "release_note"
    OFFICIAL_NEWS = "official_news"
    DOCUMENTATION = "documentation"
    REPOSITORY_RELEASE = "repository_release"
    OFFICIAL_SOCIAL_POST = "official_social_post"
    OTHER = "other"


@dataclass(frozen=True, slots=True)
class OfficialSourceAssessment:
    is_official: bool
    official_entity_name: str | None
    official_source_type: OfficialSourceType
    confidence: float
    reason_code: str

    def __post_init__(self) -> None:
        if type(self.is_official) is not bool:
            raise TypeError("is_official must be a bool.")
        if self.official_entity_name is not None and (
            not isinstance(self.official_entity_name, str)
            or not self.official_entity_name.strip()
        ):
            raise ValueError("official_entity_name must be non-blank or None.")
        if not isinstance(self.official_source_type, OfficialSourceType):
            raise TypeError("official_source_type must be OfficialSourceType.")
        if type(self.confidence) not in (int, float) or not 0 <= float(self.confidence) <= 1:
            raise ValueError("confidence must be between 0 and 1.")
        if not isinstance(self.reason_code, str) or not self.reason_code:
            raise ValueError("reason_code must be non-blank.")


@dataclass(frozen=True, slots=True)
class CandidatePageRelevanceAssessment:
    exact_name_match: bool
    alias_match: bool
    brand_match: bool
    family_match: bool
    model_match: bool
    title_match: bool
    heading_match: bool
    passage_match: bool
    work_title_phrase_match: bool
    relevance_score: float

    def __post_init__(self) -> None:
        for name in (
            "exact_name_match", "alias_match", "brand_match", "family_match", "model_match",
            "title_match", "heading_match", "passage_match", "work_title_phrase_match",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a bool.")
        if type(self.relevance_score) not in (int, float) or not 0 <= float(self.relevance_score) <= 1:
            raise ValueError("relevance_score must be between 0 and 1.")


# Page fetch is an evidence-gathering admission decision, not entity
# confirmation.  Keep the entity-evidence boundary separate for downstream
# resolution, which still applies its own configured confirmation threshold.
PAGE_FETCH_RELEVANCE_THRESHOLD = 0.50
MINIMUM_CANDIDATE_PAGE_RELEVANCE = 0.60


@dataclass(frozen=True, slots=True)
class _CandidateNameParts:
    brand: str | None
    family: str | None
    model_tokens: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CandidateNameTokenCounts:
    """Content-free token counts for candidate mapping diagnostics."""

    brand_token_count: int
    family_token_count: int
    model_token_count: int


@dataclass(frozen=True, slots=True)
class CandidateEvidenceComparisonDiagnostics:
    """Aggregate-safe counters for one candidate/evidence lexical comparison."""

    candidate_evidence_pair_count: int
    normalized_candidate_name_nonempty_count: int
    normalized_evidence_title_nonempty_count: int
    normalized_evidence_snippet_nonempty_count: int
    normalized_title_nonempty_count: int
    normalized_snippet_nonempty_count: int
    compact_evidence_nonempty_count: int
    compact_candidate_name_nonempty_count: int
    title_used_for_comparison_count: int
    snippet_used_for_comparison_count: int
    compact_text_used_for_comparison_count: int
    model_identity_group_count: int
    model_identity_token_count: int
    invalid_model_identity_group_count: int
    oversized_model_identity_group_count: int
    compact_model_identity_nonempty_count: int
    model_identity_full_match_count: int
    model_identity_partial_match_count: int
    candidate_token_comparison_count: int
    brand_token_comparison_count: int
    family_token_comparison_count: int
    model_token_group_evaluated_count: int
    model_token_group_matched_count: int
    compact_model_comparison_count: int
    compact_model_match_count: int
    work_title_phrase_match_count: int


_WORK_TITLE_CANDIDATE_TYPES = frozenset({
    "game_title",
    "work_title",
    "software_title",
})
_WORK_TITLE_GENERIC_TOKENS = frozenset({
    "game", "official", "online", "play", "the", "and", "for", "with",
    "edition", "version", "website", "site", "news", "guide",
})


def assess_candidate_page_relevance(
    candidate_name: str,
    *,
    aliases: tuple[str, ...] = (),
    title: str,
    headings: tuple[str, ...] = (),
    passages: tuple[str, ...] = (),
    candidate_type: object | None = None,
) -> CandidatePageRelevanceAssessment:
    """Score candidate/page relationship from direct lexical evidence only."""
    assessment, _ = assess_candidate_page_relevance_with_diagnostics(
        candidate_name,
        aliases=aliases,
        title=title,
        headings=headings,
        passages=passages,
        candidate_type=candidate_type,
    )
    return assessment


def assess_candidate_page_relevance_with_diagnostics(
    candidate_name: str,
    *,
    aliases: tuple[str, ...] = (),
    title: str,
    headings: tuple[str, ...] = (),
    passages: tuple[str, ...] = (),
    candidate_type: object | None = None,
) -> tuple[CandidatePageRelevanceAssessment, CandidateEvidenceComparisonDiagnostics]:
    """Assess one typed candidate/evidence pair and expose only safe counts."""
    candidate = _normalize(candidate_name)
    if not candidate:
        raise ValueError("candidate_name must be non-blank.")
    normalized_aliases = tuple(dict.fromkeys(
        alias for value in aliases
        if (alias := _normalize(value)) and alias != candidate
    ))
    parts = _candidate_name_parts(candidate_name)
    model_phrase = " ".join(parts.model_tokens)
    match_terms = tuple(dict.fromkeys(
        term for term in (candidate, *normalized_aliases, model_phrase)
        if term
    ))
    title_text = _normalize(title)
    heading_text = _normalize(" ".join(headings))
    passage_text = _normalize(" ".join(passages))
    combined = " ".join((title_text, heading_text, passage_text))
    compact_candidate = _compact(candidate)
    compact_evidence = _compact(combined)
    compact_model_identity = _compact(" ".join(parts.model_tokens))

    is_work_title = _candidate_type_value(candidate_type) in _WORK_TITLE_CANDIDATE_TYPES
    exact_name_match = _contains_phrase(combined, candidate)
    alias_match = any(
        (
            _is_specific_work_title_term(alias)
            if is_work_title else _is_specific_match_term(alias)
        )
        and _contains_phrase(combined, alias)
        for alias in normalized_aliases
    )
    title_model_token_match, _ = _model_token_group_matches(title_text, parts.model_tokens)
    heading_model_token_match, _ = _model_token_group_matches(heading_text, parts.model_tokens)
    passage_model_token_match, _ = _model_token_group_matches(passage_text, parts.model_tokens)
    if is_work_title:
        title_match = _work_title_matches(title_text, candidate, normalized_aliases)
        heading_match = _work_title_matches(heading_text, candidate, normalized_aliases)
        passage_match = _work_title_matches(passage_text, candidate, normalized_aliases)
        work_title_phrase_match = bool(exact_name_match or alias_match)
        brand_match = False
        family_match = False
    else:
        title_match = (
            any(_contains_phrase(title_text, term) for term in match_terms)
            or title_model_token_match
        )
        heading_match = (
            any(_contains_phrase(heading_text, term) for term in match_terms)
            or heading_model_token_match
        )
        passage_match = (
            any(_contains_phrase(passage_text, term) for term in match_terms)
            or passage_model_token_match
        )
        work_title_phrase_match = False
        brand_match = bool(parts.brand and _contains_phrase(combined, parts.brand))
        family_match = bool(parts.family and _contains_phrase(combined, parts.family))
    model_token_group_match, compact_model_match = _model_token_group_matches(
        combined, parts.model_tokens
    )
    evidence_tokens = set(_tokens(combined))
    model_identity_partial_match = bool(
        not is_work_title
        and _model_tokens_are_specific(parts.model_tokens)
        and not (model_token_group_match or compact_model_match)
        and evidence_tokens.intersection(parts.model_tokens)
    )
    model_match = bool(
        not is_work_title
        and _model_tokens_are_specific(parts.model_tokens)
        and (model_token_group_match or compact_model_match)
    )
    if is_work_title:
        if exact_name_match:
            score = 0.98
        elif alias_match:
            score = 0.86
        elif _work_title_has_distinct_token_match(combined, candidate, normalized_aliases):
            score = 0.68
        else:
            score = 0.0
    elif exact_name_match:
        score = 0.98
    elif alias_match:
        score = 0.86
    elif model_match and family_match:
        score = 0.92
    elif model_match and brand_match:
        score = 0.88
    elif model_match:
        # A complete multi-token model identifier is sufficient to decide a
        # page is worth fetching, but not to confirm the entity.
        score = 0.82
    elif not parts.model_tokens and brand_match and family_match:
        # Non-product entity names (for example a game and character) do not
        # always contain a numerical model.  They still require both terms.
        score = 0.80
    elif brand_match:
        score = 0.25
    elif family_match:
        score = 0.18
    else:
        score = 0.0
    assessment = CandidatePageRelevanceAssessment(
        exact_name_match=exact_name_match,
        alias_match=alias_match,
        brand_match=brand_match,
        family_match=family_match,
        model_match=model_match,
        title_match=title_match,
        heading_match=heading_match,
        passage_match=passage_match,
        work_title_phrase_match=work_title_phrase_match,
        relevance_score=score,
    )
    return assessment, CandidateEvidenceComparisonDiagnostics(
        candidate_evidence_pair_count=1,
        normalized_candidate_name_nonempty_count=1,
        normalized_evidence_title_nonempty_count=int(bool(title_text)),
        normalized_evidence_snippet_nonempty_count=int(bool(passage_text)),
        normalized_title_nonempty_count=int(bool(title_text)),
        normalized_snippet_nonempty_count=int(bool(passage_text)),
        compact_evidence_nonempty_count=int(bool(compact_evidence)),
        compact_candidate_name_nonempty_count=int(bool(compact_candidate)),
        title_used_for_comparison_count=int(bool(title_text)),
        snippet_used_for_comparison_count=int(bool(passage_text)),
        compact_text_used_for_comparison_count=int(
            bool(compact_candidate and compact_evidence)
        ),
        model_identity_group_count=int(bool(parts.model_tokens) and not is_work_title),
        model_identity_token_count=len(parts.model_tokens) if not is_work_title else 0,
        invalid_model_identity_group_count=int(
            bool(parts.model_tokens) and not is_work_title and not _model_tokens_are_specific(parts.model_tokens)
        ),
        oversized_model_identity_group_count=int(not is_work_title and len(parts.model_tokens) > 4),
        compact_model_identity_nonempty_count=int(not is_work_title and bool(compact_model_identity)),
        model_identity_full_match_count=int(
            not is_work_title and (model_token_group_match or compact_model_match)
        ),
        model_identity_partial_match_count=int(not is_work_title and model_identity_partial_match),
        candidate_token_comparison_count=len(_tokens(candidate)),
        brand_token_comparison_count=len(_tokens(parts.brand or "")),
        family_token_comparison_count=len(_tokens(parts.family or "")),
        model_token_group_evaluated_count=int(not is_work_title and _model_tokens_are_specific(parts.model_tokens)),
        model_token_group_matched_count=int(not is_work_title and model_token_group_match),
        compact_model_comparison_count=int(not is_work_title and _model_tokens_are_specific(parts.model_tokens)),
        compact_model_match_count=int(not is_work_title and compact_model_match),
        work_title_phrase_match_count=int(work_title_phrase_match),
    )


def candidate_name_token_counts(candidate_name: str) -> CandidateNameTokenCounts:
    """Expose only candidate token counts; never return candidate text for logs."""
    parts = _candidate_name_parts(candidate_name)
    return CandidateNameTokenCounts(
        brand_token_count=len(_tokens(parts.brand or "")),
        family_token_count=len(_tokens(parts.family or "")),
        model_token_count=len(parts.model_tokens),
    )


def assess_official_source(
    *,
    candidate_name: str,
    title: str,
    source_domain: str,
    url: str,
    declared_source_type: object,
    relevance: CandidatePageRelevanceAssessment,
    candidate_type: object | None = None,
) -> OfficialSourceAssessment:
    """Assess first-party status from source metadata and candidate relevance.

    An already configured source type remains a strong signal.  Otherwise, a
    first-party relationship must be demonstrated by a candidate or title token
    matching the registrable-domain labels; domain reputation alone is never
    enough.
    """
    source_kind = _source_type_value(declared_source_type)
    is_work_title = _candidate_type_value(candidate_type) in _WORK_TITLE_CANDIDATE_TYPES
    official_type = _infer_official_source_type(title, url, relevance)
    if is_work_title:
        # A domain that happens to contain title words (including academic
        # subdomains) is not proof of a developer, publisher, store, or work
        # announcement relationship.  Work-title first-party status needs both
        # declared first-party metadata and a first-party page signal.
        if _is_academic_domain(source_domain):
            return OfficialSourceAssessment(
                False, None, official_type, 0.0, "academic_domain_not_work_first_party"
            )
        if source_kind in {"official", "primary"} and _has_work_first_party_page_signal(
            title, url
        ):
            return OfficialSourceAssessment(
                True,
                _official_entity_name(candidate_name, title, source_domain),
                official_type,
                0.98,
                "verified_declared_work_first_party",
            )
        if source_kind in {"official", "primary"}:
            return OfficialSourceAssessment(
                False, None, official_type, 0.0,
                "declared_work_source_missing_relationship_signal",
            )
        return OfficialSourceAssessment(
            False, None, official_type, 0.0, "no_verified_work_first_party_relationship"
        )
    if source_kind in {"official", "primary", "government"}:
        return OfficialSourceAssessment(
            True, _official_entity_name(candidate_name, title, source_domain),
            official_type, 0.98, "declared_first_party_source",
        )
    if source_kind == "community":
        return OfficialSourceAssessment(
            False, None, official_type, 0.0, "declared_community_source",
        )
    if relevance.relevance_score < MINIMUM_CANDIDATE_PAGE_RELEVANCE:
        return OfficialSourceAssessment(
            False, None, official_type, 0.0, "candidate_page_relevance_below_threshold",
        )
    domain_tokens = _domain_tokens(source_domain)
    candidate_brand, _ = _candidate_brand_and_model(_normalize(candidate_name))
    title_tokens = set(_tokens(_normalize(title)))
    candidate_domain_match = bool(
        candidate_brand and candidate_brand in domain_tokens
    )
    title_domain_match = bool(domain_tokens.intersection(title_tokens))
    if candidate_domain_match:
        return OfficialSourceAssessment(
            True, candidate_brand, official_type, 0.86,
            "candidate_organization_matches_source_domain",
        )
    if title_domain_match and _has_first_party_page_signal(title, url):
        return OfficialSourceAssessment(
            True, _official_entity_name(candidate_name, title, source_domain),
            official_type, 0.80, "page_organization_matches_source_domain",
        )
    return OfficialSourceAssessment(
        False, None, official_type, 0.0, "no_first_party_relationship_signal",
    )


def source_quality_rank(
    *,
    declared_source_type: object,
    official: OfficialSourceAssessment,
) -> int:
    """Return a stable evidence-quality tier after relevance has passed."""
    if official.is_official:
        if official.official_source_type in {
            OfficialSourceType.PRODUCT_PAGE,
            OfficialSourceType.DOCUMENTATION,
            OfficialSourceType.RELEASE_NOTE,
            OfficialSourceType.REPOSITORY_RELEASE,
        }:
            return 0
        if official.official_source_type in {
            OfficialSourceType.OFFICIAL_NEWS,
            OfficialSourceType.SUPPORT_PAGE,
        }:
            return 1
        return 2
    source_kind = _source_type_value(declared_source_type)
    if source_kind in {"primary", "government", "academic"}:
        return 2
    if source_kind in {"news", "documentation"}:
        return 3
    if source_kind in {"community", "commercial"}:
        return 5
    return 4


def _infer_official_source_type(
    title: str,
    url: str,
    relevance: CandidatePageRelevanceAssessment,
) -> OfficialSourceType:
    text = _normalize(f"{title} {urlsplit(url).path}")
    if any(token in text for token in ("release note", "release-notes", "changelog")):
        return OfficialSourceType.RELEASE_NOTE
    if any(token in text for token in ("/releases/", "release tag", "release version")):
        return OfficialSourceType.REPOSITORY_RELEASE
    if any(token in text for token in ("support", "driver", "download", "help center")):
        return OfficialSourceType.SUPPORT_PAGE
    if any(token in text for token in ("documentation", "/docs/", "developer docs")):
        return OfficialSourceType.DOCUMENTATION
    if any(token in text for token in ("official social post", "social post", "posted by")):
        return OfficialSourceType.OFFICIAL_SOCIAL_POST
    if any(token in text for token in ("news", "press", "announcement", "announces")):
        return OfficialSourceType.OFFICIAL_NEWS
    if relevance.relevance_score >= MINIMUM_CANDIDATE_PAGE_RELEVANCE:
        return OfficialSourceType.PRODUCT_PAGE
    return OfficialSourceType.OTHER


def _candidate_brand_and_model(candidate: str) -> tuple[str | None, str | None]:
    parts = _candidate_name_parts(candidate)
    if parts.model_tokens:
        return parts.brand, " ".join(parts.model_tokens)
    return parts.brand, parts.family


def _candidate_name_parts(candidate: str) -> _CandidateNameParts:
    """Split a candidate into generic brand/family/model components.

    The first digit-bearing token starts the model portion.  A preceding short
    alphabetic code (``AB`` in ``AB 1234``) belongs to that model.  This is a
    lexical heuristic only: it never identifies a brand, product, or game by
    a hard-coded name.
    """
    tokens = _tokens(_normalize(candidate))
    if not tokens:
        return _CandidateNameParts(None, None, ())
    digit_index = next(
        (index for index, token in enumerate(tokens) if any(char.isdigit() for char in token)),
        None,
    )
    if digit_index is None:
        return _CandidateNameParts(
            tokens[0] if len(tokens[0]) >= 2 else None,
            " ".join(tokens[1:]) or None,
            (),
        )
    model_start = digit_index
    if digit_index > 0 and _is_short_model_prefix(tokens[digit_index - 1]):
        model_start -= 1
    brand = tokens[0] if model_start > 0 and len(tokens[0]) >= 2 else None
    family_tokens = tokens[1:model_start] if brand is not None else tokens[:model_start]
    return _CandidateNameParts(
        brand,
        " ".join(family_tokens) or None,
        _extract_model_identity_tokens(candidate),
    )


_MODEL_VARIANT_SUFFIXES = frozenset({
    "air", "edge", "flash", "lite", "max", "mini", "plus", "pro", "se",
    "super", "ti", "ultra", "xt", "xtx",
})
_MODEL_SPECIFICATION_SUFFIXES = frozenset({
    "bit", "card", "core", "cuda", "g", "gb", "gib", "ghz", "graphics",
    "hz", "memory", "mhz", "ram", "tb", "tflops", "w", "watts",
})


def _extract_model_identity_tokens(candidate_name: str) -> tuple[str, ...]:
    """Extract one bounded core model identity without product-specific rules.

    A model identity is deliberately smaller than the entire candidate name.
    It excludes organization/family words and suffixes that describe capacity,
    category, or other specifications.  This makes a page containing just the
    model identifier eligible for fetch without treating partial identifiers as
    a full match.
    """
    raw_tokens = _identity_raw_tokens(candidate_name)
    if not raw_tokens:
        return ()
    digit_positions = tuple(
        index
        for index, token in enumerate(raw_tokens)
        if any(char.isdigit() for char in token)
        and not _is_capacity_or_specification_at(raw_tokens, index)
    )
    if not digit_positions:
        return ()

    strong_positions = tuple(
        index for index in digit_positions
        if _is_model_code_token(raw_tokens[index])
    )
    if strong_positions:
        # A genuine alphanumeric model code (for example a serial-like code)
        # is more specific than an earlier product tier number.
        start = strong_positions[0]
    else:
        # If a name has a tier number followed by a later model number, the
        # latter carries the identity.  A single number remains valid.
        start = digit_positions[-1]

    identity: list[str] = []
    if start > 0 and _is_model_identity_prefix(raw_tokens[start - 1]):
        identity.append(raw_tokens[start - 1])
    identity.append(raw_tokens[start])

    index = start + 1
    while index < len(raw_tokens) and len(identity) < 4:
        token = raw_tokens[index]
        if _is_capacity_or_specification_token(token):
            break
        if token in _MODEL_VARIANT_SUFFIXES:
            identity.append(token)
            index += 1
            continue
        # A dot-separated version component may be represented as another
        # number after an alphanumeric code (for example X3.7).
        if (
            token.isdigit()
            and any(char.isalpha() for char in identity[-1])
            and len(token) <= 2
        ):
            identity.append(token)
            index += 1
            continue
        break

    return _tokens(_normalize(" ".join(identity)))


def _identity_raw_tokens(value: str) -> tuple[str, ...]:
    if not isinstance(value, str):
        return ()
    normalized = unicodedata.normalize(
        "NFKC", value.replace("\N{TRADE MARK SIGN}", "").replace("\N{REGISTERED SIGN}", "")
    ).casefold()
    return tuple(token for token in re.findall(r"[\w]+", normalized) if token)


def _is_model_code_token(token: str) -> bool:
    if _is_capacity_or_specification_token(token):
        return False
    return any(char.isalpha() for char in token) and any(char.isdigit() for char in token)


def _is_capacity_or_specification_token(token: str) -> bool:
    if token in _MODEL_SPECIFICATION_SUFFIXES:
        return True
    return bool(re.fullmatch(r"\d+(?:gb|gib|mb|tb|mhz|ghz|hz|w)", token))


def _is_capacity_or_specification_at(tokens: tuple[str, ...], index: int) -> bool:
    token = tokens[index]
    if _is_capacity_or_specification_token(token):
        return True
    return (
        token.isdigit()
        and index + 1 < len(tokens)
        and tokens[index + 1] in _MODEL_SPECIFICATION_SUFFIXES
    )


def _is_short_model_prefix(token: str) -> bool:
    return 1 <= len(token) <= 4 and token.isalpha()


def _is_model_identity_prefix(token: str) -> bool:
    """Return whether an adjacent code is part of a numeric model identity.

    Keep this narrower than ``_is_short_model_prefix``: a short two- or
    three-letter code before a number commonly forms one identifier (for
    example ``AX 1234``), whereas a four-letter family word is more likely a
    descriptive prefix than part of the model.  The rule is lexical and does
    not contain organization, product, or domain-specific names.
    """
    return 1 <= len(token) <= 3 and token.isalpha()


def _model_tokens_are_specific(tokens: tuple[str, ...]) -> bool:
    """Avoid treating a bare release number as a globally unique model."""
    if len(tokens) >= 2:
        return True
    return bool(tokens) and any(character.isalpha() for character in tokens[0])


def _is_specific_match_term(value: str) -> bool:
    """Require a multi-token phrase with a non-generic model signal."""
    tokens = _tokens(value)
    if len(tokens) == 1:
        token = tokens[0]
        return len(token) >= 3 and any(char.isalpha() for char in token) and any(
            char.isdigit() for char in token
        )
    if len(tokens) < 2:
        return False
    # A digit-bearing token is usually a compact model/version identifier.
    # Otherwise require two substantive words; this keeps a category such as
    # "graphics card" below the high-relevance threshold.
    if any(any(character.isdigit() for character in token) for token in tokens):
        return True
    generic_terms = {
        "card", "device", "game", "graphics", "model", "phone", "product",
        "software", "version",
    }
    return all(len(token) >= 3 and token not in generic_terms for token in tokens)


def _is_specific_work_title_term(value: str) -> bool:
    """Accept a complete observed work-title phrase, never a UI fragment."""
    tokens = _work_title_tokens(value)
    if len(tokens) >= 2:
        return True
    if len(tokens) == 1:
        token = tokens[0]
        return len(token) >= 4 or _contains_cjk(token)
    return False


def _work_title_matches(
    evidence_text: str,
    canonical: str,
    aliases: tuple[str, ...],
) -> bool:
    return any(
        _contains_phrase(evidence_text, term)
        or _work_title_has_distinct_token_match(evidence_text, term, ())
        for term in (canonical, *aliases)
        if _is_specific_work_title_term(term)
    )


def _work_title_has_distinct_token_match(
    evidence_text: str,
    canonical: str,
    aliases: tuple[str, ...],
) -> bool:
    evidence_tokens = set(_tokens(evidence_text))
    return any(
        len(tokens) >= 2 and set(tokens).issubset(evidence_tokens)
        for term in (canonical, *aliases)
        if (tokens := _work_title_tokens(term))
    )


def _work_title_tokens(value: str) -> tuple[str, ...]:
    return tuple(
        token for token in _tokens(_normalize(value))
        if token not in _WORK_TITLE_GENERIC_TOKENS and len(token) >= 2
    )


def _contains_cjk(value: str) -> bool:
    return any("\u4e00" <= character <= "\u9fff" for character in value)


def _has_first_party_page_signal(title: str, url: str) -> bool:
    text = _normalize(f"{title} {urlsplit(url).path}")
    return any(token in text for token in (
        "official", "product", "specification", "support", "documentation",
        "release", "announcement", "press", "/docs/", "/news/",
    ))


def _has_work_first_party_page_signal(title: str, url: str) -> bool:
    text = _normalize(f"{title} {urlsplit(url).path}")
    return any(token in text for token in (
        "official", "publisher", "developer", "game page", "store",
        "announcement", "news", "/games/", "/game/", "/store/",
        "/news/", "/announcements/",
    ))


def _is_academic_domain(domain: str) -> bool:
    normalized = domain.casefold().rstrip(".")
    labels = normalized.split(".")
    return ".edu" in normalized or any(label in {"ac", "edu"} for label in labels)


def _official_entity_name(candidate_name: str, title: str, domain: str) -> str:
    candidate_brand, _ = _candidate_brand_and_model(_normalize(candidate_name))
    if candidate_brand is not None:
        return candidate_brand
    domain_tokens = _domain_tokens(domain)
    title_tokens = _tokens(_normalize(title))
    return next((token for token in title_tokens if token in domain_tokens), domain)


def _source_type_value(value: object) -> str:
    raw = getattr(value, "value", value)
    return raw.casefold() if isinstance(raw, str) else "unknown"


def _candidate_type_value(value: object | None) -> str:
    raw = getattr(value, "value", value)
    return raw.casefold() if isinstance(raw, str) else ""


def _domain_tokens(domain: str) -> set[str]:
    labels = re.split(r"[.-]", domain.casefold().rstrip("."))
    generic_labels = {
        "www", "com", "org", "net", "io", "dev", "app", "co", "news",
        "media", "review", "reviews", "blog", "support", "help", "docs",
        "developer", "official", "store", "mobile", "tech", "press", "forum", "example",
    }
    return {
        label for label in labels
        if len(label) >= 2 and label not in generic_labels
    }


def _tokens(value: str) -> tuple[str, ...]:
    return tuple(token for token in re.findall(r"[\w]+", value.casefold()) if token)


def _normalize(value: str) -> str:
    if not isinstance(value, str):
        return ""
    # Remove trademark glyphs before NFKC: some compatibility mappings expand
    # them to ordinary letters.  Remaining punctuation is a separator so
    # spelling variants such as ``Model-X`` and ``Model X`` compare equally.
    normalized = unicodedata.normalize(
        "NFKC", value.replace("\N{TRADE MARK SIGN}", "").replace("\N{REGISTERED SIGN}", "")
    )
    normalized = re.sub(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", " ", normalized)
    normalized = re.sub(r"[^\w]+", " ", normalized.casefold(), flags=re.UNICODE)
    return " ".join(normalized.split())


def _compact(value: str) -> str:
    """Return the alphanumeric form used for punctuation/spacing model variants."""
    return "".join(character for character in _normalize(value) if character.isalnum())


def _contains_phrase(haystack: str, needle: str) -> bool:
    return bool(needle) and f" {needle} " in f" {haystack} "


def _model_token_group_matches(
    normalized_evidence_text: str,
    model_tokens: tuple[str, ...],
) -> tuple[bool, bool]:
    """Compare a model tuple as a token group and compact identifier.

    The tuple remains a tuple throughout; it is never converted to a string
    representation such as ``"('ax', '1234')"``.  This accepts spelling
    variants like ``AX 1234``, ``AX-1234``, and ``AX1234`` while rejecting a
    partial model such as ``AX 1200``.
    """
    if not _model_tokens_are_specific(model_tokens) or not normalized_evidence_text:
        return False, False
    evidence_tokens = set(_tokens(normalized_evidence_text))
    token_group_match = all(token in evidence_tokens for token in model_tokens)
    compact_model = _compact(" ".join(model_tokens))
    compact_match = bool(compact_model and compact_model in _compact(normalized_evidence_text))
    return token_group_match, compact_match
