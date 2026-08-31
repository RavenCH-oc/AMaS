"""Guard-independent, content-free status projection for `/search_status`."""

from dataclasses import dataclass

from services.config_loader import SearchSettings
from services.observability.health_registry import ImageResearchHealth, PageFetchHealth, SearchHealth


@dataclass(frozen=True, slots=True)
class SearchStatus:
    enabled: bool
    policy_initialized: bool
    automatic_detection_enabled: bool
    explicit_command_enabled: bool
    image_clue_extraction_enabled: bool
    provider_configured: bool
    fake_provider_active: bool
    max_query_count: int
    last_mode: str
    last_failure_category: str | None
    provider_name: str | None = None
    provider_initialized: bool = False
    recent_success_count: int = 0
    recent_failure_count: int = 0
    page_fetch_enabled: bool = False
    page_fetch_allowed_content_types: tuple[str, ...] = ()
    page_fetch_max_pages: int = 0
    page_fetch_max_concurrent: int = 0
    page_fetch_recent_success_count: int = 0
    page_fetch_recent_failure_count: int = 0
    page_fetch_blocked_url_count: int = 0
    page_fetch_unsupported_content_count: int = 0
    page_fetch_injection_risk_count: int = 0
    image_research_enabled: bool = False
    image_research_initialized: bool = False
    image_research_max_candidates: int = 0
    image_research_minimum_confirmation_threshold: float | None = None
    image_research_confirmed_count: int = 0
    image_research_ambiguous_count: int = 0
    image_research_insufficient_count: int = 0
    image_research_last_success: bool = False
    image_research_last_failure_category: str | None = None


class AdminSearchHandler:
    """Expose configuration and finite health metadata only; no query data."""

    def __init__(self, settings: SearchSettings) -> None:
        self._settings = settings

    def status(
        self, health: SearchHealth, page_fetch: PageFetchHealth | None = None,
        image_research: ImageResearchHealth | None = None,
    ) -> SearchStatus:
        settings = self._settings.page_fetch
        return SearchStatus(
            enabled=self._settings.enabled,
            policy_initialized=health.policy_initialized,
            automatic_detection_enabled=(
                self._settings.policy.automatic_detection_enabled
            ),
            explicit_command_enabled=health.explicit_command_enabled,
            image_clue_extraction_enabled=health.image_clue_extraction_enabled,
            provider_configured=health.provider_configured,
            fake_provider_active=health.fake_provider_active,
            max_query_count=self._settings.policy.max_query_count,
            last_mode=health.last_search_mode or "none",
            last_failure_category=(
                health.last_error_category.value
                if health.last_error_category is not None else None
            ),
            provider_name=health.provider_name,
            provider_initialized=health.provider_initialized,
            recent_success_count=health.recent_success_count,
            recent_failure_count=health.recent_failure_count,
            page_fetch_enabled=bool(settings and settings.enabled),
            page_fetch_allowed_content_types=(
                tuple(sorted(settings.allowed_content_types)) if settings is not None else ()
            ),
            page_fetch_max_pages=(settings.max_pages_per_request if settings is not None else 0),
            page_fetch_max_concurrent=(settings.max_concurrent if settings is not None else 0),
            page_fetch_recent_success_count=(page_fetch.recent_success_count if page_fetch else 0),
            page_fetch_recent_failure_count=(page_fetch.recent_failure_count if page_fetch else 0),
            page_fetch_blocked_url_count=(page_fetch.recent_blocked_url_count if page_fetch else 0),
            page_fetch_unsupported_content_count=(page_fetch.recent_unsupported_content_count if page_fetch else 0),
            page_fetch_injection_risk_count=(page_fetch.prompt_injection_pages_detected if page_fetch else 0),
            image_research_enabled=bool(self._settings.image_research and self._settings.image_research.enabled),
            image_research_initialized=(image_research.initialized if image_research else False),
            image_research_max_candidates=(
                self._settings.image_research.entity_resolution.max_candidates
                if self._settings.image_research is not None else 0
            ),
            image_research_minimum_confirmation_threshold=(
                self._settings.image_research.entity_resolution.minimum_confirmed_score
                if self._settings.image_research is not None else None
            ),
            image_research_confirmed_count=(image_research.confirmed_count if image_research else 0),
            image_research_ambiguous_count=(image_research.ambiguous_count if image_research else 0),
            image_research_insufficient_count=(image_research.insufficient_count if image_research else 0),
            image_research_last_success=bool(image_research and image_research.last_success_at_utc),
            image_research_last_failure_category=(
                image_research.last_error_category.value
                if image_research and image_research.last_error_category is not None else None
            ),
        )
