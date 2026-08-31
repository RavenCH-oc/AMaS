"""One bounded Qwen call that turns current image pixels into strict JSON evidence."""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import date
from typing import Protocol

from services.config_loader import VisualExtractionSettings
from services.image_input import ImageInput
from services.llm.base import LLMProvider, LLMProviderError, LLMRequest
from services.llm.content import ImageContent, ImageSource, MultimodalMessage, TextContent
from services.llm.provider_errors import (
    ProviderCallNotAttemptedError,
    ProviderTimeoutError,
)
from services.usage.models import LLMResult

from .visual_evidence_models import (
    DistinctiveVisualFeature,
    REGION_HINTS,
    VisualDateClue,
    VisualEvidenceReport,
    VisualEvidenceStatus,
    VisualObjectClue,
    VisualTextItem,
)
from .image_research_usage import (
    ImageResearchExecutionContext,
    ImageResearchUsageRecorder,
)


logger = logging.getLogger(__name__)


VISUAL_EVIDENCE_SYSTEM_PROMPT = """# 圖片證據提取任務

你現在不是在回答使用者問題，也不是在辨識最終產品身份。你的唯一任務是從本次
圖片中提取直接可見、可驗證的視覺證據：清楚文字、品牌或標誌旁文字、型號或版本
字串、日期、新聞標題、軟體介面名稱、錯誤碼、零件布局、接口位置、顏色形狀和
有辨識度的可見特徵，以及圖片之間的直接差異。

嚴格規則：不回答「這是什麼」；不根據一般知識猜產品；不使用過往 assistant
回答補完圖片；不修正模糊文字；不提供價格、發布日期、規格或歷史；每項線索要有
0 到 1 的 confidence；只有直接看見的內容可 directly_visible=true；不可根據網路
知識推論。輸出只能是一個符合指定 schema 的 JSON object，沒有 Markdown、解釋或
隱藏推理。"""

VISUAL_EVIDENCE_SYSTEM_PROMPT += """

# Concise extraction rules

Return only direct evidence needed for entity identification or external search.
Prefer a valid, complete JSON object over additional detail. Do not repeat the
same visible text. Use short phrases for objects and distinctive features.
Keep uncertainty_notes to at most 1 short item. Each text, description, hint,
or note must be concise (at most 240 characters). When a complete brand and
model are directly visible, prioritize them and omit unrelated background text.
Never describe background details that do not help identify or search for the
entity. Output JSON only; do not use Markdown or commentary.
The "status" field must be exactly one of: "sufficient", "partial", or
"insufficient". Use lowercase only.

# Array shape requirements

visible_text_items MUST be an array of objects. A valid text item is:
"visible_text_items": [
  {
    "text": "ExampleBrand Model X100",
    "normalized_text": "ExampleBrand Model X100",
    "confidence": 0.99,
    "source_image_index": 0,
    "region_hint": "top_right",
    "directly_visible": true,
    "searchable": true
  }
]

Do not output either of these invalid forms:
"visible_text_items": ["ExampleBrand Model X100"]
"visible_text_items": [["ExampleBrand Model X100", 0.99]]

object_clues, distinctive_features, and date_clues MUST each be arrays of
objects. visible_brand_candidates, visible_model_candidates,
visible_version_candidates, and uncertainty_notes MUST each be arrays of
strings. Do not shorten object arrays into string arrays. Do not use
tuple-like arrays. Every object must include all required fields. Use empty
arrays when no item exists.

uncertainty_notes MUST always be a JSON array of strings. Valid:
"uncertainty_notes": []
"uncertainty_notes": ["small text is unclear"]
Invalid:
"uncertainty_notes": "small text is unclear"
"uncertainty_notes": null
This also applies in minimal extraction mode: use at most one array item, never
a single string.

Each object_clues item must contain every field, for example:
{
  "category": "graphics_card",
  "visible_description": "dual-fan desktop graphics card",
  "confidence": 0.96,
  "source_image_index": 0,
  "region_hint": "center",
  "directly_visible": true
}
Each distinctive_features item must be complete, for example:
{
  "feature_type": "cooler_design",
  "description": "dual-fan shroud",
  "confidence": 0.91,
  "source_image_index": 0,
  "region_hint": "center"
}
Each date_clues item must be complete, for example:
{
  "raw_text": "2026-01-01",
  "parsed_date": "2026-01-01",
  "confidence": 0.88,
  "source_image_index": 0,
  "directly_visible": true
}
Do not output a partial object: omit the item instead. Use an empty array when
no complete item exists.

region_hint is an auxiliary location label and MUST be exactly one of:
"top_left", "top_right", "center", "bottom_left", "bottom_right",
"full_image", or "unknown". Do not use "top", "bottom", "middle",
"upper_left", "upper_right", "lower_left", "lower_right", "top_center",
"bottom_center", "center_left", or "center_right".

只保留辨識或搜尋需要的直接可見證據，並優先完成合法、完整的 JSON。
不得重複相同文字；物件與特徵請使用短語。uncertainty_notes 最多 1 項，
每一項文字、描述、候選提示或備註最多 240 字元。若已可見完整品牌與型號，
優先保留它們，不要列出無關的背景文字或細節。只輸出 JSON，不要 Markdown。
"""

VISUAL_EVIDENCE_SYSTEM_PROMPT += """

# Minimal evidence budget

Use the smallest complete JSON that supports search. Limits are strict:
- visible_text_items: at most 6
- object_clues: at most 2
- distinctive_features: at most 2
- date_clues: at most 1
- visible_brand_candidates: at most 3
- visible_model_candidates: at most 3
- visible_version_candidates: at most 2
- evidence_summary: at most one short sentence
- uncertainty_notes: zero or one short sentence

Prioritize a central large title, logo, work name, brand, model, or version.
Ignore small UI labels, corner settings, repeated elements, and background
details. If the image is a login, title, startup, or text-rich screen, use a
minimal extraction: the main visible name plus only one or two short visual
features. Do not write a complete UI description.
"""

ULTRA_COMPACT_VISUAL_EVIDENCE_SYSTEM_PROMPT = """Return JSON only. This is a
retry after an incomplete response. Output exactly these keys: status,
visible_text_items, object_clues, distinctive_features, date_clues,
visible_brand_candidates, visible_model_candidates, visible_version_candidates,
evidence_summary, uncertainty_notes. Use status sufficient, partial, or
insufficient in lowercase. Keep visible_text_items to 1-3 directly visible,
searchable title/logo/brand/model strings; all other arrays must be empty unless
strictly necessary. At most one object clue and one feature. Keep candidate
arrays to directly visible text only. Every text item is an object with text,
confidence, source_image_index, region_hint, directly_visible, and optional
normalized_text/searchable. region_hint is top_left, top_right, center,
bottom_left, bottom_right, full_image, or unknown. Use source_image_index 0 for
the first image. uncertainty_notes MUST be [] or a one-item string array, never
a string or null. Use empty arrays, one short evidence_summary sentence, and at
most one short uncertainty note. No Markdown, explanation, or reasoning."""

_ROOT_KEYS = frozenset({
    "status", "visible_text_items", "object_clues", "distinctive_features", "date_clues",
    "visible_brand_candidates", "visible_model_candidates", "visible_version_candidates",
    "evidence_summary", "uncertainty_notes",
})
_TEXT_KEYS = frozenset({"text", "confidence", "source_image_index", "region_hint", "directly_visible"})
_TEXT_OPTIONAL_KEYS = frozenset({"normalized_text", "searchable"})
_OBJECT_KEYS = frozenset({"category", "visible_description", "confidence", "source_image_index", "region_hint", "directly_visible"})
_FEATURE_KEYS = frozenset({"feature_type", "description", "confidence", "source_image_index", "region_hint"})
_DATE_KEYS = frozenset({"raw_text", "parsed_date", "confidence", "source_image_index", "directly_visible"})

_MAX_VISIBLE_TEXT_ITEMS = 6
_MAX_OBJECT_CLUES = 2
_MAX_DISTINCTIVE_FEATURES = 2
_MAX_DATE_CLUES = 1
_MAX_BRAND_CANDIDATES = 3
_MAX_MODEL_CANDIDATES = 3
_MAX_VERSION_CANDIDATES = 2
_MAX_DIRECT_TEXT_CHARS = 160
_MAX_OBJECT_CATEGORY_CHARS = 80
_MAX_OBJECT_DESCRIPTION_CHARS = 160
_MAX_FEATURE_TYPE_CHARS = 80
_MAX_FEATURE_DESCRIPTION_CHARS = 160
_MAX_CANDIDATE_HINT_CHARS = 160
_MAX_EVIDENCE_SUMMARY_CHARS = 240
_MAX_UNCERTAINTY_NOTES = 1
_MAX_UNCERTAINTY_NOTE_CHARS = 160
_STATUS_NORMALIZATIONS = {
    "sufficient": "sufficient",
    "SUFFICIENT": "sufficient",
    "Sufficient": "sufficient",
    "partial": "partial",
    "PARTIAL": "partial",
    "Partial": "partial",
    "insufficient": "insufficient",
    "INSUFFICIENT": "insufficient",
    "Insufficient": "insufficient",
}
_REGION_HINT_NORMALIZATIONS = {
    "upper_left": "top_left",
    "upper_right": "top_right",
    "lower_left": "bottom_left",
    "lower_right": "bottom_right",
    "middle": "center",
    "centre": "center",
    "entire_image": "full_image",
    "whole_image": "full_image",
}


@dataclass(frozen=True, slots=True)
class VisualExtractionDiagnostics:
    """Content-free state for tracing a strict visual-evidence parse failure."""

    normalization_applied: bool = False
    parse_attempted: bool = False
    json_parse_success: bool = False
    schema_validation_success: bool = False
    domain_validation_success: bool = False
    schema_error_path: str | None = None
    schema_error_validator: str | None = None
    schema_error_message_safe: str | None = None
    top_level_keys: tuple[str, ...] = ()
    missing_required_key_count: int = 0
    extra_key_count: int = 0
    raw_status_value: str | None = None
    normalized_status_value: str | None = None
    uncertainty_notes_normalization_count: int = 0
    visible_text_items_container_type: str | None = None
    visible_text_items_first_item_type: str | None = None
    object_clues_first_item_type: str | None = None
    distinctive_features_first_item_type: str | None = None
    date_clues_first_item_type: str | None = None
    raw_region_hint_category: str | None = None
    normalized_region_hint: str | None = None
    region_hint_normalization_count: int = 0
    schema_missing_property: str | None = None
    rejected_collection_name: str | None = None
    rejected_item_index: int | None = None
    object_clues_input_count: int = 0
    object_clues_accepted_count: int = 0
    object_clues_rejected_count: int = 0
    distinctive_features_input_count: int = 0
    distinctive_features_accepted_count: int = 0
    distinctive_features_rejected_count: int = 0
    date_clues_input_count: int = 0
    date_clues_accepted_count: int = 0
    date_clues_rejected_count: int = 0
    searchable_text_count: int = 0
    candidate_count: int = 0
    query_count: int = 0


class _ValidationIssue(ValueError):
    def __init__(
        self, path: str, validator: str, safe_message: str, *,
        missing_property: str | None = None,
    ) -> None:
        super().__init__(safe_message)
        self.path = path
        self.validator = validator
        self.safe_message = safe_message
        self.missing_property = missing_property


class VisualEvidenceExtractionError(RuntimeError):
    """The image-research flow must stop, rather than guess, after this error."""

    error_category = "provider_error"

    def __init__(
        self,
        message: str,
        *,
        diagnostics: VisualExtractionDiagnostics | None = None,
    ) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics or VisualExtractionDiagnostics()


class VisualExtractionInsufficientEvidenceError(VisualEvidenceExtractionError):
    error_category = "insufficient_visual_evidence"


class VisualExtractionOutputTruncatedError(VisualEvidenceExtractionError):
    """Qwen reached its output limit; no partial JSON is ever repaired or parsed."""

    error_category = "output_truncated"


class VisualExtractionSchemaInvalidError(VisualEvidenceExtractionError):
    error_category = "schema_invalid"


class VisualExtractionJSONSyntaxInvalidError(VisualExtractionSchemaInvalidError):
    error_category = "json_syntax_invalid"


class VisualExtractionDomainValidationError(VisualExtractionSchemaInvalidError):
    error_category = "domain_validation_invalid"


class VisualExtractionReportConstructionError(VisualExtractionSchemaInvalidError):
    error_category = "report_construction_failed"


class VisualExtractionProviderTimeoutError(VisualEvidenceExtractionError):
    error_category = "provider_timeout"


class VisualExtractionProviderError(VisualEvidenceExtractionError):
    error_category = "provider_error"


class VisualEvidenceExtractor(Protocol):
    async def extract(
        self, *, images: tuple[ImageInput, ...], request_id: str,
        reply_image_count: int = 0,
    ) -> tuple[VisualEvidenceReport, LLMResult]: ...


class QwenVisualEvidenceExtractor:
    """Use one injected Qwen provider call; the provider itself owns transport safety."""

    def __init__(
        self,
        provider: LLMProvider,
        settings: VisualExtractionSettings,
        *,
        generate: Callable[[LLMProvider, LLMRequest], Awaitable[LLMResult]] | None = None,
        usage_recorder: ImageResearchUsageRecorder | None = None,
    ) -> None:
        self._provider = provider
        self._settings = settings
        self._generate = generate or _direct_generate
        self._usage_recorder = usage_recorder

    async def extract(
        self, *, images: tuple[ImageInput, ...], request_id: str,
        reply_image_count: int = 0,
        execution_context: ImageResearchExecutionContext | None = None,
    ) -> tuple[VisualEvidenceReport, LLMResult]:
        if not images:
            raise VisualExtractionInsufficientEvidenceError(
                "Visual evidence extraction needs image input."
            )
        if type(reply_image_count) is not int or not 0 <= reply_image_count <= len(images):
            raise ValueError("reply_image_count must be within the supplied image range.")
        extraction_mode = "minimal" if len(images) == 1 else "full"
        retry_invoked = False
        retry_reason = "none"
        request = self._build_request(
            images=images,
            reply_image_count=reply_image_count,
            extraction_mode=extraction_mode,
        )
        try:
            result = await self._generate_once(
                request,
                request_id=request_id,
                extraction_mode=extraction_mode,
                retry_invoked=False,
                retry_reason=retry_reason,
            )
        except Exception as error:
            await self._record_usage_failure(
                execution_context, image_count=len(images), operation_index=1, error=error
            )
            raise
        if _is_output_truncated(result.finish_reason):
            # Never parse or repair partial JSON. One smaller retry is safer
            # than raising the cap or allowing an incomplete result downstream.
            retry_invoked = True
            retry_reason = "output_truncated"
            self._log_response_metadata(
                request_id=request_id,
                result=result,
                diagnostics=VisualExtractionDiagnostics(),
                error_category=VisualExtractionOutputTruncatedError.error_category,
                extraction_mode=extraction_mode,
                retry_invoked=True,
                retry_reason=retry_reason,
            )
            await self._record_usage_success(
                execution_context, image_count=len(images), operation_index=1,
                result=result,
            )
            extraction_mode = "retry_ultra_compact"
            request = self._build_request(
                images=images,
                reply_image_count=reply_image_count,
                extraction_mode=extraction_mode,
            )
            try:
                result = await self._generate_once(
                    request,
                    request_id=request_id,
                    extraction_mode=extraction_mode,
                    retry_invoked=True,
                    retry_reason=retry_reason,
                )
            except Exception as error:
                await self._record_usage_failure(
                    execution_context, image_count=len(images), operation_index=2, error=error
                )
                raise
            if _is_output_truncated(result.finish_reason):
                diagnostics = VisualExtractionDiagnostics()
                self._log_response_metadata(
                    request_id=request_id,
                    result=result,
                    diagnostics=diagnostics,
                    error_category=VisualExtractionOutputTruncatedError.error_category,
                    extraction_mode=extraction_mode,
                    retry_invoked=True,
                    retry_reason=retry_reason,
                )
                await self._record_usage_success(
                    execution_context, image_count=len(images), operation_index=2,
                    result=result,
                )
                raise VisualExtractionOutputTruncatedError(
                    "Visual evidence output was truncated by the provider.",
                    diagnostics=diagnostics,
                )
        try:
            report, diagnostics = _parse_visual_evidence_json_detailed(
                result.text, image_count=len(images), settings=self._settings
            )
        except VisualEvidenceExtractionError as error:
            self._log_response_metadata(
                request_id=request_id,
                result=result,
                diagnostics=error.diagnostics,
                error_category=getattr(error, "error_category", "provider_error"),
                extraction_mode=extraction_mode,
                retry_invoked=retry_invoked,
                retry_reason=retry_reason,
            )
            await self._record_usage_success(
                execution_context,
                image_count=len(images),
                operation_index=2 if retry_invoked else 1,
                result=result,
            )
            raise
        except Exception as error:
            diagnostics = VisualExtractionDiagnostics(parse_attempted=True)
            self._log_response_metadata(
                request_id=request_id,
                result=result,
                diagnostics=diagnostics,
                error_category=VisualExtractionProviderError.error_category,
                extraction_mode=extraction_mode,
                retry_invoked=retry_invoked,
                retry_reason=retry_reason,
            )
            await self._record_usage_success(
                execution_context,
                image_count=len(images),
                operation_index=2 if retry_invoked else 1,
                result=result,
            )
            raise VisualExtractionProviderError(
                "Visual evidence extraction failed.", diagnostics=diagnostics
            ) from error
        self._log_response_metadata(
            request_id=request_id,
            result=result,
            diagnostics=diagnostics,
            error_category=None,
            extraction_mode=extraction_mode,
            retry_invoked=retry_invoked,
            retry_reason=retry_reason,
            report=report,
        )
        await self._record_usage_success(
            execution_context,
            image_count=len(images),
            operation_index=2 if retry_invoked else 1,
            result=result,
            visible_text_count=len(report.visible_text_items),
        )
        logger.info(
            "Visual evidence extracted request_id=%s image_count=%d status=%s "
            "visible_text_count=%d object_count=%d feature_count=%d.",
            request_id, len(images), report.status.value, len(report.visible_text_items),
            len(report.object_clues), len(report.distinctive_features),
        )
        return report, result

    async def _record_usage_success(
        self,
        context: ImageResearchExecutionContext | None,
        *,
        image_count: int,
        operation_index: int,
        result: LLMResult,
        visible_text_count: int = 0,
    ) -> None:
        if self._usage_recorder is None or context is None:
            return
        await self._usage_recorder.record(
            context=context,
            operation_type="visual_evidence_extraction",
            provider_name="qwen_vision",
            operation_index=operation_index,
            image_count=image_count,
            visible_text_count=visible_text_count,
            result=result,
        )

    async def _record_usage_failure(
        self,
        context: ImageResearchExecutionContext | None,
        *,
        image_count: int,
        operation_index: int,
        error: BaseException,
    ) -> None:
        if self._usage_recorder is None or context is None:
            return
        # A circuit-open guard prevented an outbound Qwen request.  It must
        # not consume an internal-operation identity or create a usage event.
        if isinstance(error, ProviderCallNotAttemptedError):
            return
        category = (
            "provider_timeout"
            if isinstance(error, (ProviderTimeoutError, VisualExtractionProviderTimeoutError))
            else "provider_error"
        )
        await self._usage_recorder.record(
            context=context,
            operation_type="visual_evidence_extraction",
            provider_name="qwen_vision",
            operation_index=operation_index,
            image_count=image_count,
            outcome="timeout" if category == "provider_timeout" else "provider_error",
            error_category=category,
        )

    def _build_request(
        self,
        *,
        images: tuple[ImageInput, ...],
        reply_image_count: int,
        extraction_mode: str,
    ) -> LLMRequest:
        if extraction_mode not in {"full", "minimal", "retry_ultra_compact"}:
            raise ValueError("extraction_mode is invalid.")
        ultra_compact = extraction_mode == "retry_ultra_compact"
        instruction = (
            "Return the smallest valid JSON result: only the clearest searchable "
            "title, logo, work name, brand, model, or version, plus at most one "
            "short visual clue. Ignore UI labels and background details."
            if ultra_compact else
            "Extract only direct visual evidence from these images in fixed order. "
            "Image indices start at zero. JSON schema keys: status, "
            "visible_text_items, object_clues, distinctive_features, date_clues, "
            "visible_brand_candidates, visible_model_candidates, "
            "visible_version_candidates, evidence_summary, uncertainty_notes. "
            "Keep arrays within the stated schema limits. For a login, title, "
            "startup, or text-rich image, use minimal extraction focused on the "
            "central title or logo rather than a full UI description."
        )
        return LLMRequest(
            system_prompt=(
                ULTRA_COMPACT_VISUAL_EVIDENCE_SYSTEM_PROMPT
                if ultra_compact else VISUAL_EVIDENCE_SYSTEM_PROMPT
            ),
            conversation_messages=(),
            user_message=MultimodalMessage(
                role="user",
                parts=(
                    TextContent(instruction),
                    *(
                        ImageContent(
                            image,
                            source=(
                                ImageSource.REPLIED_MESSAGE
                                if index < reply_image_count
                                else ImageSource.CURRENT_MESSAGE
                            ),
                        )
                        for index, image in enumerate(images)
                    ),
                ),
            ),
            # Provider-specific settings remain bounded and unchanged.
            model_config={
                "output_token_limit": self._settings.max_output_tokens,
                "request_timeout_seconds": self._settings.timeout_seconds,
            },
        )

    async def _generate_once(
        self,
        request: LLMRequest,
        *,
        request_id: str,
        extraction_mode: str,
        retry_invoked: bool,
        retry_reason: str,
    ) -> LLMResult:
        try:
            return await self._generate(self._provider, request)
        except ProviderCallNotAttemptedError:
            # This is raised by a local guard such as an open circuit before
            # any Qwen request is sent.  Preserve it for accounting.
            raise
        except ProviderTimeoutError as error:
            self._log_response_metadata(
                request_id=request_id,
                result=None,
                diagnostics=VisualExtractionDiagnostics(),
                error_category=VisualExtractionProviderTimeoutError.error_category,
                extraction_mode=extraction_mode,
                retry_invoked=retry_invoked,
                retry_reason=retry_reason,
            )
            raise VisualExtractionProviderTimeoutError(
                "Visual evidence provider timed out."
            ) from error
        except LLMProviderError as error:
            self._log_response_metadata(
                request_id=request_id,
                result=None,
                diagnostics=VisualExtractionDiagnostics(),
                error_category=VisualExtractionProviderError.error_category,
                extraction_mode=extraction_mode,
                retry_invoked=retry_invoked,
                retry_reason=retry_reason,
            )
            raise VisualExtractionProviderError(
                "Visual evidence provider failed."
            ) from error

    def _log_response_metadata(
        self,
        *,
        request_id: str,
        result: LLMResult | None,
        diagnostics: VisualExtractionDiagnostics,
        error_category: str | None,
        extraction_mode: str,
        retry_invoked: bool,
        retry_reason: str,
        report: VisualEvidenceReport | None = None,
    ) -> None:
        usage = result.usage if result is not None else None
        logger.info(
            "Visual evidence response request_id=%s finish_reason=%s "
            "configured_max_output_tokens=%d output_tokens=%s "
            "response_character_count=%d normalization_applied=%s "
            "parse_attempted=%s json_parse_success=%s schema_validation_success=%s "
            "domain_validation_success=%s schema_error_path=%s "
            "schema_error_validator=%s schema_error_message_safe=%s "
            "top_level_keys=%s missing_required_key_count=%d extra_key_count=%d "
            "raw_status_value=%s normalized_status_value=%s "
            "uncertainty_notes_normalization_count=%d "
            "visible_text_items_container_type=%s "
            "visible_text_items_first_item_type=%s object_clues_first_item_type=%s "
            "distinctive_features_first_item_type=%s date_clues_first_item_type=%s "
            "raw_region_hint_category=%s normalized_region_hint=%s "
            "region_hint_normalization_count=%d "
            "schema_missing_property=%s rejected_collection_name=%s rejected_item_index=%s "
            "object_clues_input_count=%d object_clues_accepted_count=%d object_clues_rejected_count=%d "
            "distinctive_features_input_count=%d distinctive_features_accepted_count=%d "
            "distinctive_features_rejected_count=%d date_clues_input_count=%d "
            "date_clues_accepted_count=%d date_clues_rejected_count=%d "
            "searchable_text_count=%d candidate_count=%d query_count=%d "
            "extraction_mode=%s prioritized_visible_text_count=%d "
            "discarded_low_priority_text_count=%d retry_invoked=%s retry_reason=%s "
            "error_category=%s",
            request_id,
            result.finish_reason if result is not None else None,
            self._settings.max_output_tokens,
            usage.output_tokens if usage is not None else None,
            len(result.text) if result is not None else 0,
            diagnostics.normalization_applied,
            diagnostics.parse_attempted,
            diagnostics.json_parse_success,
            diagnostics.schema_validation_success,
            diagnostics.domain_validation_success,
            diagnostics.schema_error_path,
            diagnostics.schema_error_validator,
            diagnostics.schema_error_message_safe,
            "|".join(diagnostics.top_level_keys) or None,
            diagnostics.missing_required_key_count,
            diagnostics.extra_key_count,
            diagnostics.raw_status_value,
            diagnostics.normalized_status_value,
            diagnostics.uncertainty_notes_normalization_count,
            diagnostics.visible_text_items_container_type,
            diagnostics.visible_text_items_first_item_type,
            diagnostics.object_clues_first_item_type,
            diagnostics.distinctive_features_first_item_type,
            diagnostics.date_clues_first_item_type,
            diagnostics.raw_region_hint_category,
            diagnostics.normalized_region_hint,
            diagnostics.region_hint_normalization_count,
            diagnostics.schema_missing_property,
            diagnostics.rejected_collection_name,
            diagnostics.rejected_item_index,
            diagnostics.object_clues_input_count,
            diagnostics.object_clues_accepted_count,
            diagnostics.object_clues_rejected_count,
            diagnostics.distinctive_features_input_count,
            diagnostics.distinctive_features_accepted_count,
            diagnostics.distinctive_features_rejected_count,
            diagnostics.date_clues_input_count,
            diagnostics.date_clues_accepted_count,
            diagnostics.date_clues_rejected_count,
            diagnostics.searchable_text_count,
            diagnostics.candidate_count,
            diagnostics.query_count,
            extraction_mode,
            len(report.visible_text_items) if report is not None else 0,
            0,
            retry_invoked,
            retry_reason,
            error_category,
        )


async def _direct_generate(provider: LLMProvider, request: LLMRequest) -> LLMResult:
    return await provider.generate_request(request)


def parse_visual_evidence_json(
    payload: str, *, image_count: int, settings: VisualExtractionSettings
) -> VisualEvidenceReport:
    """Parse strict visual evidence JSON without any free-text fallback."""
    report, _ = _parse_visual_evidence_json_detailed(
        payload, image_count=image_count, settings=settings
    )
    return report


def _parse_visual_evidence_json_detailed(
    payload: str, *, image_count: int, settings: VisualExtractionSettings
) -> tuple[VisualEvidenceReport, VisualExtractionDiagnostics]:
    """Run the six explicit, non-repairing output-validation stages."""
    normalized_payload, normalization_applied = _normalize_complete_json_fence(payload)
    diagnostics = VisualExtractionDiagnostics(
        normalization_applied=normalization_applied,
        parse_attempted=True,
    )
    try:
        value = json.loads(normalized_payload)
    except (TypeError, json.JSONDecodeError) as error:
        raise VisualExtractionJSONSyntaxInvalidError(
            "Qwen visual evidence output was not valid JSON.",
            diagnostics=replace(
                diagnostics,
                schema_error_path="<root>",
                schema_error_validator="json_parse",
                schema_error_message_safe="invalid_json_syntax",
            ),
        ) from error
    diagnostics = replace(diagnostics, json_parse_success=True)
    if not isinstance(value, dict):
        raise VisualExtractionSchemaInvalidError(
            "Qwen visual evidence JSON schema is invalid.",
            diagnostics=replace(
                diagnostics,
                schema_error_path="<root>",
                schema_error_validator="type",
                schema_error_message_safe="object_required",
            ),
        )

    raw_status = value.get("status")
    normalized_status = _normalize_status(raw_status)
    diagnostics = replace(
        diagnostics,
        raw_status_value=_safe_status_value(raw_status),
        normalized_status_value=_safe_status_value(normalized_status),
        visible_text_items_container_type=_safe_json_type(value.get("visible_text_items")),
        visible_text_items_first_item_type=_safe_first_item_type(value.get("visible_text_items")),
        object_clues_first_item_type=_safe_first_item_type(value.get("object_clues")),
        distinctive_features_first_item_type=_safe_first_item_type(value.get("distinctive_features")),
        date_clues_first_item_type=_safe_first_item_type(value.get("date_clues")),
    )
    if normalized_status != raw_status:
        value["status"] = normalized_status
        diagnostics = replace(diagnostics, normalization_applied=True)

    uncertainty_notes_normalization_count = _normalize_uncertainty_notes(value)
    if uncertainty_notes_normalization_count:
        diagnostics = replace(
            diagnostics,
            normalization_applied=True,
            uncertainty_notes_normalization_count=uncertainty_notes_normalization_count,
        )

    region_category, normalized_region_hint, region_normalization_count = (
        _normalize_region_hints(value)
    )

    diagnostics = replace(
        diagnostics,
        top_level_keys=_safe_top_level_keys(value),
        missing_required_key_count=len(_ROOT_KEYS - set(value)),
        extra_key_count=len(set(value) - _ROOT_KEYS),
        raw_region_hint_category=region_category,
        normalized_region_hint=normalized_region_hint,
        region_hint_normalization_count=region_normalization_count,
    )
    try:
        _validate_schema(value)
    except _ValidationIssue as error:
        raise VisualExtractionSchemaInvalidError(
            "Qwen visual evidence JSON schema is invalid.",
            diagnostics=_with_validation_issue(diagnostics, error),
        ) from error
    diagnostics = replace(diagnostics, schema_validation_success=True)

    auxiliary = _filter_auxiliary_evidence(value)
    diagnostics = replace(
        diagnostics,
        object_clues_input_count=auxiliary.object_clues.input_count,
        object_clues_accepted_count=auxiliary.object_clues.accepted_count,
        object_clues_rejected_count=auxiliary.object_clues.rejected_count,
        distinctive_features_input_count=auxiliary.distinctive_features.input_count,
        distinctive_features_accepted_count=auxiliary.distinctive_features.accepted_count,
        distinctive_features_rejected_count=auxiliary.distinctive_features.rejected_count,
        date_clues_input_count=auxiliary.date_clues.input_count,
        date_clues_accepted_count=auxiliary.date_clues.accepted_count,
        date_clues_rejected_count=auxiliary.date_clues.rejected_count,
    )
    if auxiliary.first_issue is not None:
        diagnostics = replace(
            _with_validation_issue(diagnostics, auxiliary.first_issue),
            rejected_collection_name=auxiliary.first_rejected_collection,
            rejected_item_index=auxiliary.first_rejected_item_index,
        )

    try:
        _validate_domain(value, image_count=image_count, settings=settings)
    except _ValidationIssue as error:
        raise VisualExtractionDomainValidationError(
            "Qwen visual evidence JSON violates visual-evidence domain rules.",
            diagnostics=_with_validation_issue(diagnostics, error),
        ) from error
    diagnostics = replace(diagnostics, domain_validation_success=True)

    try:
        report = _construct_report(value, image_count=image_count, settings=settings)
    except Exception as error:
        raise VisualExtractionReportConstructionError(
            "Visual evidence report construction failed.",
            diagnostics=replace(
                diagnostics,
                schema_error_path="<report>",
                schema_error_validator="construction",
                schema_error_message_safe="report_construction_failed",
            ),
        ) from error
    return report, replace(
        diagnostics, searchable_text_count=len(report.searchable_text_items)
    )


def _normalize_complete_json_fence(payload: str) -> tuple[str, bool]:
    """Apply the only permitted transformations; never repair partial JSON."""
    if not isinstance(payload, str):
        return payload, False
    normalized = payload.strip()
    applied = normalized != payload
    first_line, separator, remainder = normalized.partition("\n")
    if (
        separator
        and first_line.strip().casefold() == "```json"
        and normalized.endswith("```")
    ):
        normalized = remainder[:-3].strip()
        applied = True
    return normalized, applied


def _normalize_status(value: object) -> object:
    """Apply only the explicitly permitted status spellings, never a free mapping."""
    if not isinstance(value, str):
        return value
    return _STATUS_NORMALIZATIONS.get(value, value)


def _normalize_uncertainty_notes(value: dict[str, object]) -> int:
    """Normalize only the documented scalar/null shorthand before schema checks.

    A missing key remains missing so the required-property validation stays
    strict.  Objects, numbers, and booleans are intentionally untouched.
    """
    if "uncertainty_notes" not in value:
        return 0
    notes = value["uncertainty_notes"]
    if isinstance(notes, str):
        stripped = notes.strip()
        value["uncertainty_notes"] = [stripped] if stripped else []
        return 1
    if notes is None:
        value["uncertainty_notes"] = []
        return 1
    return 0


def _safe_status_value(value: object) -> str | None:
    """Status is logged only when it is a short, printable enum-like value."""
    if value is None:
        return None
    if not isinstance(value, str):
        return "<non_string>"
    if len(value) > 32 or not value.isascii() or not value.isalpha():
        return "<unsafe_status_value>"
    return value


def _safe_json_type(value: object) -> str:
    """Return a fixed JSON-type label without serializing untrusted values."""
    if value is None:
        return "null"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    if isinstance(value, str):
        return "string"
    if type(value) is bool:
        return "boolean"
    if type(value) in (int, float):
        return "number"
    return "other"


def _safe_first_item_type(value: object) -> str:
    if not isinstance(value, list):
        return "not_array"
    if not value:
        return "empty"
    return _safe_json_type(value[0])


def _normalize_region_hints(value: dict[str, object]) -> tuple[str | None, str | None, int]:
    """Normalize only safe aliases; any supplied invalid label degrades to unknown."""
    first_category: str | None = None
    first_normalized: str | None = None
    normalization_count = 0
    for key in ("visible_text_items", "object_clues", "distinctive_features"):
        items = value.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict) or "region_hint" not in item:
                continue
            raw = item["region_hint"]
            normalized, category = _normalize_region_hint(raw)
            if first_category is None:
                first_category = category
                first_normalized = normalized
            if normalized != raw:
                item["region_hint"] = normalized
                normalization_count += 1
    return first_category, first_normalized, normalization_count


def _normalize_region_hint(value: object) -> tuple[str, str]:
    if isinstance(value, str) and value in REGION_HINTS:
        return value, "valid"
    if isinstance(value, str) and value in _REGION_HINT_NORMALIZATIONS:
        return _REGION_HINT_NORMALIZATIONS[value], "alias"
    if isinstance(value, str):
        return "unknown", "unknown"
    return "unknown", "non_string"


def _safe_top_level_keys(value: dict[str, object]) -> tuple[str, ...]:
    """Never log an untrusted property name from the model output."""
    return tuple(sorted(key if key in _ROOT_KEYS else "<extra>" for key in value))


def _with_validation_issue(
    diagnostics: VisualExtractionDiagnostics, error: _ValidationIssue
) -> VisualExtractionDiagnostics:
    return replace(
        diagnostics,
        schema_error_path=error.path,
        schema_error_validator=error.validator,
        schema_error_message_safe=error.safe_message,
        schema_missing_property=error.missing_property,
    )


def _validate_schema(value: dict[str, object]) -> None:
    _validate_fields(value, _ROOT_KEYS, "<root>")
    _validate_string(value["status"], "status", "status", allow_empty=False)
    if value["status"] not in {status.value for status in VisualEvidenceStatus}:
        raise _ValidationIssue("status", "enum", "value_not_allowed")

    _validate_text_items(value["visible_text_items"])
    for key in (
        "visible_brand_candidates",
        "visible_model_candidates",
        "visible_version_candidates",
        "uncertainty_notes",
    ):
        _validate_string_array(value[key], key, allow_empty_items=False)
    _validate_string(
        value["evidence_summary"], "evidence_summary", "evidence_summary", allow_empty=True,
        maximum=_MAX_EVIDENCE_SUMMARY_CHARS,
    )


def _validate_fields(
    value: object,
    required: frozenset[str],
    path: str,
    *,
    optional: frozenset[str] = frozenset(),
) -> dict[str, object]:
    if not isinstance(value, dict):
        raise _ValidationIssue(path, "type", "object_required")
    keys = set(value)
    missing = required - keys
    if missing:
        raise _ValidationIssue(
            path,
            "required",
            "required_property_missing",
            missing_property=sorted(missing)[0],
        )
    if keys - required - optional:
        raise _ValidationIssue(path, "additionalProperties", "additional_properties_not_allowed")
    return value


def _validate_text_items(value: object) -> None:
    items = _validate_array(value, "visible_text_items")
    for index, item in enumerate(items):
        path = f"visible_text_items.{index}"
        object_value = _validate_fields(item, _TEXT_KEYS, path, optional=_TEXT_OPTIONAL_KEYS)
        _validate_string(object_value["text"], f"{path}.text", "text", maximum=_MAX_DIRECT_TEXT_CHARS)
        _validate_confidence(object_value["confidence"], f"{path}.confidence")
        _validate_source_index_type(object_value["source_image_index"], f"{path}.source_image_index")
        _validate_region_hint(object_value["region_hint"], f"{path}.region_hint")
        _validate_bool(object_value["directly_visible"], f"{path}.directly_visible")
        if "normalized_text" in object_value:
            _validate_string(
                object_value["normalized_text"], f"{path}.normalized_text", "normalized_text",
                maximum=_MAX_DIRECT_TEXT_CHARS,
            )
        if "searchable" in object_value:
            _validate_bool(object_value["searchable"], f"{path}.searchable")


def _validate_object_clues(value: object) -> None:
    items = _validate_array(value, "object_clues")
    for index, item in enumerate(items):
        _validate_object_clue_item(item, f"object_clues.{index}")


def _validate_features(value: object) -> None:
    items = _validate_array(value, "distinctive_features")
    for index, item in enumerate(items):
        _validate_feature_item(item, f"distinctive_features.{index}")


def _validate_dates(value: object) -> None:
    items = _validate_array(value, "date_clues")
    for index, item in enumerate(items):
        _validate_date_item(item, f"date_clues.{index}")


def _validate_object_clue_item(value: object, path: str) -> None:
    object_value = _validate_fields(value, _OBJECT_KEYS, path)
    _validate_string(object_value["category"], f"{path}.category", "category", maximum=_MAX_OBJECT_CATEGORY_CHARS)
    _validate_string(object_value["visible_description"], f"{path}.visible_description", "visible_description", maximum=_MAX_OBJECT_DESCRIPTION_CHARS)
    _validate_confidence(object_value["confidence"], f"{path}.confidence")
    _validate_source_index_type(object_value["source_image_index"], f"{path}.source_image_index")
    _validate_region_hint(object_value["region_hint"], f"{path}.region_hint")
    _validate_bool(object_value["directly_visible"], f"{path}.directly_visible")


def _validate_feature_item(value: object, path: str) -> None:
    object_value = _validate_fields(value, _FEATURE_KEYS, path)
    _validate_string(object_value["feature_type"], f"{path}.feature_type", "feature_type", maximum=_MAX_FEATURE_TYPE_CHARS)
    _validate_string(object_value["description"], f"{path}.description", "description", maximum=_MAX_FEATURE_DESCRIPTION_CHARS)
    _validate_confidence(object_value["confidence"], f"{path}.confidence")
    _validate_source_index_type(object_value["source_image_index"], f"{path}.source_image_index")
    _validate_region_hint(object_value["region_hint"], f"{path}.region_hint")


def _validate_date_item(value: object, path: str) -> None:
    object_value = _validate_fields(value, _DATE_KEYS, path)
    _validate_string(object_value["raw_text"], f"{path}.raw_text", "raw_text", maximum=160)
    parsed = object_value["parsed_date"]
    if parsed is not None:
        _validate_string(parsed, f"{path}.parsed_date", "parsed_date", maximum=32)
        try:
            date.fromisoformat(parsed.strip())
        except ValueError as error:
            raise _ValidationIssue(f"{path}.parsed_date", "format", "date_format_invalid") from error
    _validate_confidence(object_value["confidence"], f"{path}.confidence")
    _validate_source_index_type(object_value["source_image_index"], f"{path}.source_image_index")
    _validate_bool(object_value["directly_visible"], f"{path}.directly_visible")


@dataclass(frozen=True, slots=True)
class _AuxiliaryCollectionCounts:
    input_count: int
    accepted_count: int
    rejected_count: int


@dataclass(frozen=True, slots=True)
class _AuxiliaryValidationResult:
    object_clues: _AuxiliaryCollectionCounts
    distinctive_features: _AuxiliaryCollectionCounts
    date_clues: _AuxiliaryCollectionCounts
    first_issue: _ValidationIssue | None
    first_rejected_collection: str | None
    first_rejected_item_index: int | None


def _filter_auxiliary_evidence(value: dict[str, object]) -> _AuxiliaryValidationResult:
    """Keep valid auxiliary evidence item-by-item without inventing missing fields."""
    counts: dict[str, _AuxiliaryCollectionCounts] = {}
    first_issue: _ValidationIssue | None = None
    first_collection: str | None = None
    first_index: int | None = None
    validators = {
        "object_clues": _validate_object_clue_item,
        "distinctive_features": _validate_feature_item,
        "date_clues": _validate_date_item,
    }
    for collection, validator in validators.items():
        raw_items = value[collection]
        if not isinstance(raw_items, list):
            issue = _ValidationIssue(collection, "type", "array_required")
            value[collection] = []
            counts[collection] = _AuxiliaryCollectionCounts(0, 0, 1)
            if first_issue is None:
                first_issue, first_collection, first_index = issue, collection, None
            continue
        accepted: list[object] = []
        rejected_count = 0
        for index, item in enumerate(raw_items):
            try:
                validator(item, f"{collection}.{index}")
            except _ValidationIssue as issue:
                rejected_count += 1
                if first_issue is None:
                    first_issue, first_collection, first_index = issue, collection, index
                continue
            accepted.append(item)
        value[collection] = accepted
        counts[collection] = _AuxiliaryCollectionCounts(
            len(raw_items), len(accepted), rejected_count
        )
    return _AuxiliaryValidationResult(
        counts["object_clues"],
        counts["distinctive_features"],
        counts["date_clues"],
        first_issue,
        first_collection,
        first_index,
    )


def _validate_array(value: object, path: str) -> list[object]:
    if not isinstance(value, list):
        raise _ValidationIssue(path, "type", "array_required")
    return value


def _validate_string_array(value: object, path: str, *, allow_empty_items: bool) -> None:
    for index, item in enumerate(_validate_array(value, path)):
        _validate_string(
            item, f"{path}.{index}", "item", allow_empty=allow_empty_items,
            maximum=_MAX_UNCERTAINTY_NOTE_CHARS if path == "uncertainty_notes" else _MAX_CANDIDATE_HINT_CHARS,
        )


def _validate_string(
    value: object, path: str, _name: str, *, allow_empty: bool = False, maximum: int = _MAX_CANDIDATE_HINT_CHARS
) -> None:
    if not isinstance(value, str):
        raise _ValidationIssue(path, "type", "string_required")
    if not allow_empty and not value.strip():
        raise _ValidationIssue(path, "minLength", "non_blank_string_required")
    if len(value.strip()) > maximum:
        raise _ValidationIssue(path, "maxLength", "string_too_long")


def _validate_confidence(value: object, path: str) -> None:
    if type(value) not in (int, float):
        raise _ValidationIssue(path, "type", "number_required")
    if not 0 <= float(value) <= 1:
        raise _ValidationIssue(path, "range", "confidence_out_of_range")


def _validate_source_index_type(value: object, path: str) -> None:
    if type(value) is not int:
        raise _ValidationIssue(path, "type", "integer_required")


def _validate_region_hint(value: object, path: str) -> None:
    if not isinstance(value, str):
        raise _ValidationIssue(path, "type", "string_required")
    if value not in REGION_HINTS:
        raise _ValidationIssue(path, "enum", "value_not_allowed")


def _validate_bool(value: object, path: str) -> None:
    if type(value) is not bool:
        raise _ValidationIssue(path, "type", "boolean_required")


def _validate_domain(
    value: dict[str, object], *, image_count: int, settings: VisualExtractionSettings
) -> None:
    if image_count <= 0:
        raise _ValidationIssue("image_count", "domain_range", "image_count_must_be_positive")
    limits = {
        "visible_text_items": min(settings.max_visible_text_items, _MAX_VISIBLE_TEXT_ITEMS),
        "object_clues": min(settings.max_object_clues, _MAX_OBJECT_CLUES),
        "distinctive_features": min(
            settings.max_distinctive_features, _MAX_DISTINCTIVE_FEATURES
        ),
        "date_clues": _MAX_DATE_CLUES,
        "visible_brand_candidates": min(
            settings.max_candidate_hints, _MAX_BRAND_CANDIDATES
        ),
        "visible_model_candidates": min(
            settings.max_candidate_hints, _MAX_MODEL_CANDIDATES
        ),
        "visible_version_candidates": min(
            settings.max_candidate_hints, _MAX_VERSION_CANDIDATES
        ),
        "uncertainty_notes": _MAX_UNCERTAINTY_NOTES,
    }
    for key, maximum in limits.items():
        entries = value[key]
        assert isinstance(entries, list)
        if len(entries) > maximum:
            raise _ValidationIssue(key, "domain_max_items", "item_count_exceeds_limit")

    for key in ("visible_text_items", "object_clues", "distinctive_features", "date_clues"):
        entries = value[key]
        assert isinstance(entries, list)
        for index, entry in enumerate(entries):
            assert isinstance(entry, dict)
            source_image_index = entry["source_image_index"]
            assert type(source_image_index) is int
            if not 0 <= source_image_index < image_count:
                raise _ValidationIssue(
                    f"{key}.{index}.source_image_index",
                    "domain_range",
                    "source_image_index_out_of_range",
                )

    direct_texts = value["visible_text_items"]
    assert isinstance(direct_texts, list)
    directly_visible_texts = [
        item["text"].strip().casefold()
        for item in direct_texts
        if isinstance(item, dict) and item["directly_visible"] is True
    ]
    searchable_direct_texts = [
        item["text"].strip().casefold()
        for item in direct_texts
        if isinstance(item, dict)
        and item["directly_visible"] is True
        and float(item["confidence"]) >= settings.minimum_searchable_confidence
    ]
    for index, item in enumerate(direct_texts):
        assert isinstance(item, dict)
        if item.get("searchable") is True and (
            item["directly_visible"] is not True
            or float(item["confidence"]) < settings.minimum_searchable_confidence
        ):
            raise _ValidationIssue(
                f"visible_text_items.{index}.searchable",
                "domain_rule",
                "searchable_requires_direct_high_confidence",
            )

    for key in (
        "visible_brand_candidates",
        "visible_model_candidates",
        "visible_version_candidates",
    ):
        candidates = value[key]
        assert isinstance(candidates, list)
        for index, candidate in enumerate(candidates):
            assert isinstance(candidate, str)
            if not any(candidate.strip().casefold() in text for text in directly_visible_texts):
                raise _ValidationIssue(
                    f"{key}.{index}",
                    "domain_rule",
                    "candidate_must_be_directly_visible",
                )
    if value["status"] == VisualEvidenceStatus.SUFFICIENT.value and not searchable_direct_texts:
        raise _ValidationIssue(
            "status", "domain_rule", "sufficient_requires_searchable_direct_evidence"
        )


def _construct_report(
    value: dict[str, object], *, image_count: int, settings: VisualExtractionSettings
) -> VisualEvidenceReport:
    status = VisualEvidenceStatus(_str(value["status"], "status"))
    texts = tuple(
        _parse_text(
            item, image_count=image_count,
            minimum_searchable=settings.minimum_searchable_confidence,
        )
        for item in _array(value["visible_text_items"], "visible_text_items")
    )
    objects = tuple(
        _parse_object(item, image_count=image_count)
        for item in _array(value["object_clues"], "object_clues")
    )
    features = tuple(
        _parse_feature(item, image_count=image_count)
        for item in _array(value["distinctive_features"], "distinctive_features")
    )
    dates = tuple(
        _parse_date(item, image_count=image_count)
        for item in _array(value["date_clues"], "date_clues")
    )
    brands = _strings(
        value["visible_brand_candidates"],
        "visible_brand_candidates",
        min(settings.max_candidate_hints, _MAX_BRAND_CANDIDATES),
    )
    models = _strings(
        value["visible_model_candidates"],
        "visible_model_candidates",
        min(settings.max_candidate_hints, _MAX_MODEL_CANDIDATES),
    )
    versions = _strings(
        value["visible_version_candidates"],
        "visible_version_candidates",
        min(settings.max_candidate_hints, _MAX_VERSION_CANDIDATES),
    )
    summary = _bounded_str(
        value["evidence_summary"], "evidence_summary", _MAX_EVIDENCE_SUMMARY_CHARS, allow_empty=True
    )
    notes = _strings(
        value["uncertainty_notes"], "uncertainty_notes", _MAX_UNCERTAINTY_NOTES,
        allow_empty=True, maximum_item_chars=_MAX_UNCERTAINTY_NOTE_CHARS,
    )
    return VisualEvidenceReport(
        status=status, visible_text_items=texts, object_clues=objects,
        distinctive_features=features, date_clues=dates,
        visible_brand_candidates=brands, visible_model_candidates=models,
        visible_version_candidates=versions, image_count=image_count,
        evidence_summary=summary, uncertainty_notes=notes, generated_at_utc=_utc_now(),
    )


def _parse_text(value: object, *, image_count: int, minimum_searchable: float) -> VisualTextItem:
    item = _object(value, _TEXT_KEYS, optional=_TEXT_OPTIONAL_KEYS)
    text = _bounded_str(item["text"], "text", _MAX_DIRECT_TEXT_CHARS)
    confidence = _number(item["confidence"], "confidence")
    direct = _bool(item["directly_visible"], "directly_visible")
    return VisualTextItem(
        text=text, normalized_text=_normalize_text(text), confidence=confidence,
        source_image_index=_index(item["source_image_index"], image_count),
        region_hint=_bounded_str(item["region_hint"], "region_hint", 32), directly_visible=direct,
        searchable=direct and confidence >= minimum_searchable,
    )


def _parse_object(value: object, *, image_count: int) -> VisualObjectClue:
    item = _object(value, _OBJECT_KEYS)
    return VisualObjectClue(
        category=_bounded_str(item["category"], "category", _MAX_OBJECT_CATEGORY_CHARS),
        visible_description=_bounded_str(
            item["visible_description"], "visible_description", _MAX_OBJECT_DESCRIPTION_CHARS
        ),
        confidence=_number(item["confidence"], "confidence"), source_image_index=_index(item["source_image_index"], image_count),
        region_hint=_bounded_str(item["region_hint"], "region_hint", 32), directly_visible=_bool(item["directly_visible"], "directly_visible"),
    )


def _parse_feature(value: object, *, image_count: int) -> DistinctiveVisualFeature:
    item = _object(value, _FEATURE_KEYS)
    return DistinctiveVisualFeature(
        feature_type=_bounded_str(item["feature_type"], "feature_type", _MAX_FEATURE_TYPE_CHARS),
        description=_bounded_str(item["description"], "description", _MAX_FEATURE_DESCRIPTION_CHARS),
        confidence=_number(item["confidence"], "confidence"), source_image_index=_index(item["source_image_index"], image_count),
        region_hint=_bounded_str(item["region_hint"], "region_hint", 32),
    )


def _parse_date(value: object, *, image_count: int) -> VisualDateClue:
    item = _object(value, _DATE_KEYS)
    raw_date = item["parsed_date"]
    parsed = None if raw_date is None else date.fromisoformat(_bounded_str(raw_date, "parsed_date", 32))
    return VisualDateClue(
        raw_text=_bounded_str(item["raw_text"], "raw_text", 160), parsed_date=parsed,
        confidence=_number(item["confidence"], "confidence"), source_image_index=_index(item["source_image_index"], image_count),
        directly_visible=_bool(item["directly_visible"], "directly_visible"),
    )


def _object(
    value: object, keys: frozenset[str], *, optional: frozenset[str] = frozenset()
) -> dict[str, object]:
    if not isinstance(value, dict) or not keys <= set(value) <= keys | optional:
        raise ValueError("Unexpected JSON object fields.")
    return value


def _array(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array.")
    return value


def _strings(
    value: object,
    name: str,
    maximum: int,
    *,
    allow_empty: bool = False,
    maximum_item_chars: int = _MAX_CANDIDATE_HINT_CHARS,
) -> tuple[str, ...]:
    values = _array(value, name)
    if len(values) > maximum or any(
        not isinstance(item, str)
        or len(item.strip()) > maximum_item_chars
        or (not allow_empty and not item.strip())
        for item in values
    ):
        raise ValueError(f"{name} contains invalid strings.")
    return tuple(item.strip() for item in values if item.strip())


def _str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-blank.")
    return value.strip()


def _bounded_str(
    value: object, name: str, maximum: int, *, allow_empty: bool = False
) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string.")
    normalized = value.strip()
    if (not allow_empty and not normalized) or len(normalized) > maximum:
        raise ValueError(f"{name} is invalid.")
    return normalized


def _bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be boolean.")
    return value


def _number(value: object, name: str) -> float:
    if type(value) not in (int, float) or not 0 <= float(value) <= 1:
        raise ValueError(f"{name} must be a score.")
    return float(value)


def _index(value: object, image_count: int) -> int:
    if type(value) is not int or not 0 <= value < image_count:
        raise ValueError("source_image_index is outside the current images.")
    return value


def _normalize_text(value: str) -> str:
    return " ".join(value.split())


def _utc_now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc)


def _is_output_truncated(finish_reason: str | None) -> bool:
    return isinstance(finish_reason, str) and finish_reason.casefold() == "length"
