"""Safe, content-free failures emitted by the Brave Web Search adapter."""


class SearchProviderError(RuntimeError):
    """Base class.  Error text must never contain credentials or response bodies."""

    error_category = "provider_error"

    def __init__(
        self,
        message: str,
        *,
        error_category: str | None = None,
        http_status: int | None = None,
        response_content_type: str | None = None,
        response_body_present: bool = False,
        json_parse_success: bool = False,
        provider_error_code: str | None = None,
        expected_web_results_present: bool = False,
    ) -> None:
        super().__init__(message)
        self.error_category = error_category or self.error_category
        self.http_status = http_status
        self.response_content_type = response_content_type
        self.response_body_present = response_body_present
        self.json_parse_success = json_parse_success
        self.provider_error_code = provider_error_code
        self.expected_web_results_present = expected_web_results_present


class SearchAuthenticationError(SearchProviderError):
    error_category = "http_error"


class SearchPermissionError(SearchProviderError):
    error_category = "http_error"


class SearchRateLimitError(SearchProviderError):
    error_category = "rate_limited"


class SearchTimeoutError(SearchProviderError):
    error_category = "http_error"


class SearchConnectionError(SearchProviderError):
    error_category = "http_error"


class SearchBadRequestError(SearchProviderError):
    error_category = "http_error"


class SearchServerError(SearchProviderError):
    error_category = "http_error"


class SearchInvalidResponseError(SearchProviderError):
    """A successful HTTP response that cannot be safely used as web results."""

    error_category = "unknown_response_shape"


class SearchEmptyResponseError(SearchProviderError):
    error_category = "empty_response"
