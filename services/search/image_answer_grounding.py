"""Fail-closed grounding for the final answer of image research.

The final vision model is allowed to phrase an answer naturally, but each
factual line must first declare the evidence class that supports it.  This
module validates that declaration against the request-local final bundle and
removes unsupported lines before they can reach Discord.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from enum import Enum

from .entity_models import (
    ConsistencyLevel,
    EntityResolutionResult,
    EntityResolutionStatus,
    FinalImageResearchBundle,
)
from .models import SearchEvidenceBundle
from .page_models import PageEvidenceBundle, QualityLevel
from .source_selector import is_low_utility_image_source
from .visual_evidence_models import VisualEvidenceReport


class ClaimEvidenceKind(str, Enum):
    # Keep the legacy generic tag parseable for older final-answer prompts, but
    # new prompts must choose a concrete directly-visible evidence category.
    DIRECTLY_VISIBLE = "directly_visible"
    DIRECTLY_VISIBLE_TEXT = "directly_visible_text"
    DIRECTLY_VISIBLE_OBJECT = "directly_visible_object"
    DIRECTLY_VISIBLE_FEATURE = "directly_visible_feature"
    DIRECTLY_VISIBLE_UI = "directly_visible_ui"
    SNIPPET_SUPPORTED = "snippet_supported"
    PAGE_SUPPORTED = "page_supported"
    INFERRED = "inferred"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True, slots=True)
class ImageAnswerGroundingResult:
    text: str
    allowed_citation_source_ids: frozenset[int]
    retained_claim_count: int
    dropped_unsupported_claim_count: int
    downgraded_inferred_claim_count: int
    claim_kind_counts: tuple[tuple[str, int], ...]
    final_answer_scope: str
    temporal_claim_dropped_count: int
    inference_claim_dropped_count: int
    citation_entailment_failure_count: int
    ambient_fact_claim_rejected_count: int


_CLAIM_TAG = re.compile(
    r"^\s*(?:[-*]\s*)?\["
    r"(directly_visible|directly_visible_text|directly_visible_object|"
    r"directly_visible_feature|directly_visible_ui|snippet_supported|"
    r"page_supported|inferred|unsupported)"
    r"(?:\s*:\s*([^\]]+))?\]\s*(.*)$",
    re.IGNORECASE,
)
_PASSAGE_CITATION = re.compile(r"\[(\d+):p(\d+)\]")
_SNIPPET_CITATION = re.compile(r"\[(\d+)\]")
_NAMED_CITATION = re.compile(
    r"\[(?:source|\u4f86\u6e90)\s*[:\uff1a]\s*(\d+)(?::p(\d+))?\]",
    re.IGNORECASE,
)
_ANY_CITATION = re.compile(
    r"\[(?:\d+(?::p\d+)?|(?:source|\u4f86\u6e90)\s*[:\uff1a]\s*\d+(?::p\d+)?)\]",
    re.IGNORECASE,
)

# A release, operation, test-state, or official-UI conclusion is not a visual
# text-reading claim.  It needs a reliable full-page passage that explicitly
# supports the corresponding status category.
_RELEASE_TERMS = (
    "officially released", "official release", "released", "launch", "launched",
    "publicly available", "正式推出", "已推出", "上市", "正式發布", "已發布",
)
_OPERATION_TERMS = (
    "public operation", "publicly operating", "in operation", "live service",
    "公開營運", "正式營運", "已營運",
)
_TEST_STATE_TERMS = (
    "not a test", "non-test", "production version", "official final version",
    "非測試版本", "正式版本", "官方正式版本",
)
_OFFICIAL_UI_TERMS = (
    "official interface", "official ui", "官方正式介面", "官方介面",
)
_VERSION_OR_TEMPORAL_TERMS = (
    "version update", "version", "update", "latest version", "release date",
    "launch date", "current status", "上市日期", "發布日期", "最新版本", "版本更新",
    "目前狀態", "何時推出", "何時發布", "目前",
)
_PROBABLE_CONFIRMED_TERMS = (
    "confirmed", "definitive", "officially confirmed", "可確認", "可以確認", "確定",
    "官方正式版本", "官方確認",
)
_UNCERTAINTY_TERMS = ("可能", "看起來", "推測", "或許", "likely", "appears", "may ")


# Keep the user-facing safety boundary independent of prompt wording.  These
# are deliberately broad status categories, not product- or game-specific
# names.  Unicode escapes avoid source-encoding ambiguity on deployment hosts.
_STATUS_CLAIM_CATEGORIES: tuple[tuple[str, ...], ...] = (
    (
        "officially released", "official release", "was released", "released",
        "launch date", "launched", "publicly available",
        "\u5df2\u767c\u5e03", "\u5df2\u63a8\u51fa", "\u5df2\u4e0a\u5e02",
        "\u6b63\u5f0f\u767c\u5e03", "\u6b63\u5f0f\u63a8\u51fa", "\u6b63\u5f0f\u4e0a\u5e02",
        "\u5c1a\u672a\u767c\u5e03", "\u5c1a\u672a\u63a8\u51fa", "\u5c1a\u672a\u4e0a\u5e02",
        "\u767c\u552e\u65e5\u671f", "\u4e0a\u5e02\u65e5\u671f",
    ),
    (
        "public operation", "publicly operating", "in operation", "live service",
        "\u6b63\u5f0f\u71df\u904b", "\u516c\u958b\u71df\u904b", "\u5df2\u71df\u904b",
    ),
    (
        "not a test", "non-test", "production version", "official final version",
        "\u6e2c\u8a66\u7248", "\u6e2c\u8a66\u968e\u6bb5", "\u9810\u89bd\u7248",
        "\u6b63\u5f0f\u7248", "\u975e\u6e2c\u8a66",
    ),
    ("official interface", "official ui", "\u5b98\u65b9\u4ecb\u9762"),
)
_NON_VISUAL_RELATION_TERMS = (
    "developer", "developed", "publisher", "published by", "company",
    "studio", "created by", "made by", "operated by",
    "\u958b\u767c", "\u767c\u884c", "\u88fd\u4f5c", "\u516c\u53f8",
    "\u5718\u968a", "\u96b8\u5c6c",
)
_DIRECTLY_VISIBLE_KINDS = frozenset({
    ClaimEvidenceKind.DIRECTLY_VISIBLE,
    ClaimEvidenceKind.DIRECTLY_VISIBLE_TEXT,
    ClaimEvidenceKind.DIRECTLY_VISIBLE_OBJECT,
    ClaimEvidenceKind.DIRECTLY_VISIBLE_FEATURE,
    ClaimEvidenceKind.DIRECTLY_VISIBLE_UI,
})
_TEXT_VISUAL_ASSERTION_TERMS = (
    "\u53ef\u8fa8\u8b58\u7684\u6587\u5b57",
    "\u6a19\u984c\u986f\u793a",
    "\u5b57\u5e55",
    "\u540d\u7a31\u5beb\u8457",
    "\u578b\u865f",
    "readable text",
    "title shows",
    "subtitle",
    "caption",
    "name reads",
    "model number",
)
_SEARCH_LIMITATION_NOTICE_TERMS = (
    "\u672a\u53d6\u5f97\u5b8c\u6574\u9801\u9762\u6b63\u6587",
    "\u53ea\u53d6\u5f97\u90e8\u5206\u7db2\u9801\u6bb5\u843d",
    "\u50c5\u80fd\u6839\u64da\u641c\u5c0b\u6458\u8981",
    "\u8acb\u4ee5\u4f86\u6e90\u5167\u5bb9\u70ba\u6e96",
    "full page bodies were not available",
    "only search snippets",
)


class ImageAnswerGrounder:
    """Validate tagged final-answer claims without an additional model call."""

    def ground(
        self,
        text: str,
        final_bundle: FinalImageResearchBundle,
        evidence_bundle: SearchEvidenceBundle | PageEvidenceBundle | None,
        *,
        scope: str = "general",
        allow_inferred_claims: bool = False,
    ) -> ImageAnswerGroundingResult:
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        if not isinstance(final_bundle, FinalImageResearchBundle):
            raise TypeError("final_bundle must be FinalImageResearchBundle.")
        if scope not in {"general", "identification_only"}:
            raise ValueError("scope is invalid.")
        allowed_ids = eligible_image_citation_source_ids(evidence_bundle, final_bundle)
        direct_text = _normalize(" ".join(_directly_visible_text_facts(final_bundle)))
        if scope == "identification_only":
            return _identification_only_result(
                final_bundle,
                direct_text,
            )
        page_passages = _allowed_page_passages(evidence_bundle, allowed_ids)
        snippet_texts = _allowed_snippet_texts(evidence_bundle, allowed_ids)
        retained: list[str] = []
        kinds: Counter[str] = Counter()
        dropped = 0
        downgraded = 0
        temporal_dropped = 0
        inference_dropped = 0
        citation_entailment_failures = 0
        ambient_fact_rejections = 0

        for raw_line in text.splitlines():
            if not raw_line.strip():
                continue
            parsed = _parse_claim(raw_line)
            if parsed is None:
                # An unclassified factual line is fail-closed.  The fallback
                # below still gives a useful direct-text answer when possible.
                dropped += 1
                continue
            kind, reference, body = parsed
            if kind is ClaimEvidenceKind.UNSUPPORTED:
                dropped += 1
                continue
            body = _normalize_named_citations(body)
            # Evidence limitations are program-owned notices.  They are only
            # appended later when the *retained* claims actually use search
            # evidence, never accepted from model prose.
            if _contains_search_limitation_notice(body):
                dropped += 1
                continue
            if not direct_text and _contains_text_visual_assertion(body):
                dropped += 1
                citation_entailment_failures += 1
                continue
            if kind in _DIRECTLY_VISIBLE_KINDS:
                body = _ANY_CITATION.sub("", body).strip()
                evidence_text = _normalize(" ".join(
                    _directly_visible_facts_for_kind(final_bundle, kind)
                ))
                if not body or not _has_direct_visible_overlap(body, evidence_text):
                    dropped += 1
                    citation_entailment_failures += 1
                    continue
                if _contains_status_claim(body):
                    dropped += 1
                    temporal_dropped += 1
                    continue
                if _contains_non_visual_relation(body):
                    dropped += 1
                    citation_entailment_failures += 1
                    continue
            elif kind is ClaimEvidenceKind.SNIPPET_SUPPORTED:
                source_ids = _snippet_references(reference, body)
                if not source_ids or not set(source_ids).issubset(snippet_texts):
                    dropped += 1
                    continue
                if _contains_status_claim(body):
                    dropped += 1
                    temporal_dropped += 1
                    continue
                if not _citation_entails_claim(body, tuple(snippet_texts[item] for item in source_ids)):
                    dropped += 1
                    citation_entailment_failures += 1
                    continue
                body = _append_missing_snippet_citation(body, source_ids[0])
            elif kind is ClaimEvidenceKind.PAGE_SUPPORTED:
                passage_ids = _page_references(reference, body)
                if not passage_ids or not set(passage_ids).issubset(page_passages):
                    dropped += 1
                    continue
                if _contains_status_claim(body) and not _status_claim_is_page_supported(
                    body, passage_ids, page_passages
                ):
                    dropped += 1
                    temporal_dropped += 1
                    continue
                if not _citation_entails_claim(body, tuple(page_passages[item] for item in passage_ids)):
                    dropped += 1
                    citation_entailment_failures += 1
                    continue
                body = _append_missing_page_citation(body, passage_ids[0])
            else:  # inferred
                body = _ANY_CITATION.sub("", body).strip()
                if not allow_inferred_claims or not body or _contains_status_claim(body):
                    dropped += 1
                    inference_dropped += 1
                    continue
                if not _has_uncertainty_language(body):
                    body = f"\u63a8\u6e2c\uff1a{body}"
                    downgraded += 1

            if (
                final_bundle.resolution_status is EntityResolutionStatus.PROBABLE
                and _has_probable_confirmed_tone(body)
            ):
                dropped += 1
                continue
            retained.append(f"- {body}")
            kinds[kind.value] += 1

        if not retained:
            fallback, fallback_kind = _safe_direct_fallback(final_bundle, direct_text)
            retained.append(fallback)
            if fallback_kind is not None:
                kinds[fallback_kind.value] += 1
        if final_bundle.resolution_status is EntityResolutionStatus.PROBABLE:
            retained.insert(0, _probable_notice())
        return ImageAnswerGroundingResult(
            text="\n".join(retained),
            allowed_citation_source_ids=allowed_ids,
            retained_claim_count=sum(kinds.values()),
            dropped_unsupported_claim_count=dropped,
            downgraded_inferred_claim_count=downgraded,
            claim_kind_counts=tuple(sorted(kinds.items())),
            final_answer_scope=scope,
            temporal_claim_dropped_count=temporal_dropped,
            inference_claim_dropped_count=inference_dropped,
            citation_entailment_failure_count=citation_entailment_failures,
            ambient_fact_claim_rejected_count=ambient_fact_rejections,
        )


def build_snippet_only_final_bundle(
    report: VisualEvidenceReport,
    resolution: EntityResolutionResult,
) -> FinalImageResearchBundle:
    """Create a request-local grounding bundle when only snippets are available.

    This deliberately carries visual facts and resolver candidates only.  It has
    no page passages or citation sources, so a snippet-only turn cannot be
    mistaken for page-confirmed evidence.
    """
    if not isinstance(report, VisualEvidenceReport):
        raise TypeError("report must be VisualEvidenceReport.")
    if not isinstance(resolution, EntityResolutionResult):
        raise TypeError("resolution must be EntityResolutionResult.")
    direct_facts = tuple(dict.fromkeys(
        item.normalized_text.strip()
        for item in report.visible_text_items
        if item.directly_visible and item.normalized_text.strip()
    ))
    object_facts = tuple(dict.fromkeys(
        item.visible_description.strip()
        for item in report.object_clues
        if item.directly_visible and item.visible_description.strip()
    ))
    feature_facts = tuple(dict.fromkeys(
        item.description.strip()
        for item in report.distinctive_features
        if item.description.strip()
    ))
    candidates: list[str] = []
    for ranked in resolution.ranked_candidates:
        candidates.extend((ranked.candidate.canonical_name, *ranked.candidate.aliases))
    if resolution.confirmed_candidate is not None:
        candidates.insert(0, resolution.confirmed_candidate.canonical_name)
    candidate_summaries = tuple(dict.fromkeys(value for value in candidates if value.strip()))
    limitations = tuple(dict.fromkeys(
        (*report.uncertainty_notes, *resolution.unresolved_reasons)
    ))
    return FinalImageResearchBundle(
        visual_evidence_summary=report.evidence_summary,
        directly_visible_facts=direct_facts,
        unresolved_visual_items=(),
        resolution_status=resolution.status,
        confirmed_entity_name=(
            resolution.confirmed_candidate.canonical_name
            if resolution.confirmed_candidate is not None else None
        ),
        candidate_summaries=candidate_summaries,
        consistency_level=ConsistencyLevel.NONE,
        supporting_passages=(),
        contradicting_passages=(),
        limitations=limitations,
        citation_sources=(),
        directly_visible_text_facts=direct_facts,
        directly_visible_object_facts=object_facts,
        directly_visible_feature_facts=feature_facts,
    )


def _identification_only_result(
    bundle: FinalImageResearchBundle,
    direct_text: str,
) -> ImageAnswerGroundingResult:
    """Return a deterministic identity-only answer instead of model prose.

    A snippet-consensus result without adequate page evidence may establish a
    likely identity, but it must not manufacture a release, test, or version
    status while the user only asked what the image depicts.
    """
    entity_name = _directly_visible_candidate(bundle, direct_text)
    visible_identity = entity_name or _first_direct_fact(bundle)
    lines: list[str] = []
    if visible_identity:
        prefix = (
            "\u9019\u5f35\u5716\u7247\u770b\u8d77\u4f86\u662f"
            if bundle.resolution_status is EntityResolutionStatus.PROBABLE
            else "\u9019\u5f35\u5716\u7247\u662f"
        )
        lines.append(f"{prefix} {visible_identity}\u3002")
        lines.append(
            f"\u5716\u7247\u4e2d\u53ef\u76f4\u63a5\u770b\u5230\u53ef\u8fa8\u8b58\u7684\u6a19\u984c\u6587\u5b57\uff1a{visible_identity}\u3002"
        )
    else:
        lines.append(_no_text_identification_fallback(bundle))
    return ImageAnswerGroundingResult(
        text="\n".join(lines),
        allowed_citation_source_ids=frozenset(),
        retained_claim_count=1 if visible_identity else 0,
        dropped_unsupported_claim_count=0,
        downgraded_inferred_claim_count=0,
        claim_kind_counts=(
            ((ClaimEvidenceKind.DIRECTLY_VISIBLE_TEXT.value, 1),)
            if visible_identity else ()
        ),
        final_answer_scope="identification_only",
        temporal_claim_dropped_count=0,
        inference_claim_dropped_count=0,
        citation_entailment_failure_count=0,
        ambient_fact_claim_rejected_count=0,
    )


def _first_direct_fact(bundle: FinalImageResearchBundle) -> str | None:
    return next((fact for fact in _directly_visible_text_facts(bundle) if fact.strip()), None)


def eligible_image_citation_source_ids(
    evidence_bundle: SearchEvidenceBundle | PageEvidenceBundle | None,
    final_bundle: FinalImageResearchBundle | None = None,
) -> frozenset[int]:
    """Return only reliable, request-listed sources eligible for image claims."""
    if evidence_bundle is None:
        return frozenset()
    if isinstance(evidence_bundle, PageEvidenceBundle):
        final_ids = (
            {source.citation_source_id for source in final_bundle.citation_sources}
            if final_bundle is not None else {source.citation_source_id for source in evidence_bundle.sources}
        )
        return frozenset(
            source.citation_source_id
            for source in evidence_bundle.sources
            if source.citation_source_id in final_ids
            and source.quality_level in {QualityLevel.MEDIUM, QualityLevel.HIGH}
            and not is_low_utility_image_source(source.source_domain)
        )
    return frozenset(
        item.citation_id
        for item in evidence_bundle.items
        if not is_low_utility_image_source(item.source_domain)
    )


def _parse_claim(line: str) -> tuple[ClaimEvidenceKind, str | None, str] | None:
    match = _CLAIM_TAG.match(line)
    if match is None:
        return None
    try:
        kind = ClaimEvidenceKind(match.group(1).casefold())
    except ValueError:
        return None
    return kind, match.group(2), match.group(3).strip()


def _normalize_named_citations(value: str) -> str:
    def replace(match: re.Match[str]) -> str:
        source_id, passage_number = match.groups()
        return (
            f"[{source_id}:p{passage_number}]"
            if passage_number is not None else f"[{source_id}]"
        )

    return _NAMED_CITATION.sub(replace, value)


def _allowed_page_passages(
    evidence_bundle: SearchEvidenceBundle | PageEvidenceBundle | None,
    allowed_ids: frozenset[int],
) -> dict[str, str]:
    if not isinstance(evidence_bundle, PageEvidenceBundle):
        return {}
    return {
        passage.passage_id: passage.text
        for passage in evidence_bundle.passages
        if passage.citation_source_id in allowed_ids
    }


def _allowed_snippet_texts(
    evidence_bundle: SearchEvidenceBundle | PageEvidenceBundle | None,
    allowed_ids: frozenset[int],
) -> dict[int, str]:
    if not isinstance(evidence_bundle, SearchEvidenceBundle):
        return {}
    return {
        item.citation_id: " ".join((item.title, item.snippet))
        for item in evidence_bundle.items
        if item.citation_id in allowed_ids
    }


def _snippet_references(reference: str | None, body: str) -> tuple[int, ...]:
    values = tuple(int(value) for value in _SNIPPET_CITATION.findall(body))
    if values:
        return tuple(dict.fromkeys(values))
    if reference is not None and reference.strip().isdigit():
        return (int(reference.strip()),)
    return ()


def _page_references(reference: str | None, body: str) -> tuple[str, ...]:
    values = tuple(f"{source}:p{passage}" for source, passage in _PASSAGE_CITATION.findall(body))
    if values:
        return tuple(dict.fromkeys(values))
    if reference is not None and re.fullmatch(r"\d+:p\d+", reference.strip()):
        return (reference.strip(),)
    return ()


def _append_missing_snippet_citation(body: str, source_id: int) -> str:
    return body if _SNIPPET_CITATION.search(body) else f"{body} [{source_id}]"


def _append_missing_page_citation(body: str, passage_id: str) -> str:
    return body if _PASSAGE_CITATION.search(body) else f"{body} [{passage_id}]"


def _has_direct_visible_overlap(body: str, direct_text: str) -> bool:
    if not direct_text:
        return False
    body_tokens = set(_meaningful_tokens(body))
    direct_tokens = set(_meaningful_tokens(direct_text))
    return bool(body_tokens.intersection(direct_tokens))


def _directly_visible_text_facts(bundle: FinalImageResearchBundle) -> tuple[str, ...]:
    """Return direct text only; objects/features must never masquerade as text."""
    if bundle.directly_visible_text_facts:
        return bundle.directly_visible_text_facts
    # Older request-local bundles predate the typed collections.  Their only
    # production writer populated ``directly_visible_facts`` from text items,
    # so retain that compatibility path without changing no-text new bundles.
    return bundle.directly_visible_facts


def _directly_visible_facts_for_kind(
    bundle: FinalImageResearchBundle,
    kind: ClaimEvidenceKind,
) -> tuple[str, ...]:
    if kind in {
        ClaimEvidenceKind.DIRECTLY_VISIBLE,
        ClaimEvidenceKind.DIRECTLY_VISIBLE_TEXT,
    }:
        return _directly_visible_text_facts(bundle)
    if kind is ClaimEvidenceKind.DIRECTLY_VISIBLE_OBJECT:
        return bundle.directly_visible_object_facts
    if kind is ClaimEvidenceKind.DIRECTLY_VISIBLE_FEATURE:
        return bundle.directly_visible_feature_facts
    if kind is ClaimEvidenceKind.DIRECTLY_VISIBLE_UI:
        return bundle.directly_visible_ui_facts
    return ()


def _contains_text_visual_assertion(value: str) -> bool:
    normalized = _normalize(value)
    return any(term in normalized for term in _TEXT_VISUAL_ASSERTION_TERMS)


def _contains_search_limitation_notice(value: str) -> bool:
    normalized = _normalize(value)
    return any(term in normalized for term in _SEARCH_LIMITATION_NOTICE_TERMS)


def _status_claim_is_page_supported(
    body: str,
    passage_ids: tuple[str, ...],
    passages: dict[str, str],
) -> bool:
    normalized_body = _normalize(body)
    normalized_pages = " ".join(_normalize(passages[item]) for item in passage_ids)
    for terms in _STATUS_CLAIM_CATEGORIES:
        if (
            any(term in normalized_body for term in terms)
            and not any(term in normalized_pages for term in terms)
        ):
            return False
    return True


def _contains_status_claim(value: str) -> bool:
    normalized = _normalize(value)
    return any(
        term in normalized
        for terms in _STATUS_CLAIM_CATEGORIES
        for term in terms
    )


def _contains_non_visual_relation(value: str) -> bool:
    normalized = _normalize(value)
    return any(term in normalized for term in _NON_VISUAL_RELATION_TERMS)


def _citation_entails_claim(body: str, evidence_texts: tuple[str, ...]) -> bool:
    """Require a citation to share meaningful factual vocabulary with its claim."""
    claim = _ANY_CITATION.sub("", body)
    claim_tokens = set(_meaningful_tokens(claim))
    if not claim_tokens:
        return False
    evidence_tokens = set(_meaningful_tokens(" ".join(evidence_texts)))
    shared_count = len(claim_tokens.intersection(evidence_tokens))
    # A concise named relationship may have only one distinctive token; a
    # longer claim must demonstrate at least two overlaps.
    return shared_count >= 2 or (len(claim_tokens) <= 2 and shared_count == 1)


def _has_probable_confirmed_tone(value: str) -> bool:
    normalized = _normalize(value)
    return any(term in normalized for term in _PROBABLE_CONFIRMED_TERMS)


def _has_uncertainty_language(value: str) -> bool:
    normalized = _normalize(value)
    return any(term in normalized for term in _UNCERTAINTY_TERMS)


def _safe_direct_fallback(
    bundle: FinalImageResearchBundle,
    direct_text: str,
) -> tuple[str, ClaimEvidenceKind | None]:
    candidate = _directly_visible_candidate(bundle, direct_text)
    if candidate is not None:
        if bundle.resolution_status is EntityResolutionStatus.PROBABLE:
            return (
                f"- \u5f9e\u5716\u7247\u53ef\u76f4\u63a5\u8b80\u5230\u7684\u6a19\u984c\u5224\u65b7\uff0c\u9019\u770b\u8d77\u4f86\u662f {candidate}\u3002",
                ClaimEvidenceKind.DIRECTLY_VISIBLE_TEXT,
            )
        return (
            f"- \u5716\u7247\u4e2d\u53ef\u76f4\u63a5\u8b80\u5230\u7684\u4f5c\u54c1\u6a19\u984c\u662f {candidate}\u3002",
            ClaimEvidenceKind.DIRECTLY_VISIBLE_TEXT,
        )
    return _no_text_identification_fallback(bundle), None


def _no_text_identification_fallback(bundle: FinalImageResearchBundle) -> str:
    """Return a neutral identity response when the image contained no text."""
    if bundle.resolution_status is EntityResolutionStatus.AMBIGUOUS:
        return (
            "\u76ee\u524d\u6709\u4e00\u4e9b\u53ef\u80fd\u5019\u9078\uff0c\u4f46\u8b49\u64da\u4e0d\u8db3\uff0c"
            "\u7121\u6cd5\u53ef\u9760\u78ba\u8a8d\u5716\u7247\u4e2d\u5be6\u9ad4\u7684\u8eab\u5206\u3002"
        )
    return "\u76ee\u524d\u7121\u6cd5\u53d6\u5f97\u8db3\u5920\u8b49\u64da\uff0c\u7121\u6cd5\u53ef\u9760\u78ba\u8a8d\u5716\u7247\u4e2d\u7684\u5be6\u9ad4\u3002"


def _directly_visible_candidate(
    bundle: FinalImageResearchBundle,
    direct_text: str,
) -> str | None:
    for candidate in (bundle.confirmed_entity_name, *bundle.candidate_summaries):
        if not candidate:
            continue
        candidate_tokens = set(_meaningful_tokens(candidate))
        if candidate_tokens and candidate_tokens.issubset(set(_meaningful_tokens(direct_text))):
            return candidate
    return None


def _meaningful_tokens(value: str) -> tuple[str, ...]:
    ignored = {"the", "this", "that", "image", "game", "official", "version", "圖片"}
    return tuple(
        token for token in re.findall(r"[\w]+", _normalize(value))
        if len(token) >= 2 and token not in ignored
    )


def _normalize(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    normalized = re.sub(r"[^\w]+", " ", normalized, flags=re.UNICODE)
    return " ".join(normalized.split())


def _probable_notice() -> str:
    return "- \u76ee\u524d\u70ba\u9ad8\u53ef\u80fd\u6027\u8fa8\u8b58\uff0c\u4e26\u975e\u5b98\u65b9\u78ba\u8a8d\u3002"
