"""Standardized API error classes for all services."""


class APIError(RuntimeError):
    """Base API error with service name, HTTP status code, and detail message."""

    def __init__(self, service: str, status_code: int, detail: str):
        self.service = service
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"[{service}] HTTP {status_code}: {detail}")


class APITransientError(APIError):
    """Retryable API error (e.g. 429, 500, 502, 503, 504)."""
    pass


class APIPermanentError(APIError):
    """Non-retryable API error (e.g. 400, 401, 403, 404)."""
    pass
