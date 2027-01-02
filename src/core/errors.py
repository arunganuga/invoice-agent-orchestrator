class AppError(Exception):
    error_code: str = "APP_ERROR"

    def __init__(self, message: str) -> None:
        super().__init__(message)


class ThreadNotFoundError(AppError):
    error_code = "THREAD_NOT_FOUND"

    def __init__(self, thread_id: str) -> None:
        self.thread_id = thread_id
        super().__init__(f"Thread '{thread_id}' not found")


class InvalidTransitionError(AppError):
    error_code = "INVALID_TRANSITION"


class ValidationInputError(AppError):
    error_code = "VALIDATION_ERROR"


class UpstreamUnavailableError(AppError):
    error_code = "UPSTREAM_UNAVAILABLE"

    def __init__(self, service: str, detail: str = "") -> None:
        self.service = service
        message = f"Upstream service '{service}' is unavailable"
        if detail:
            message = f"{message}: {detail}"
        super().__init__(message)


class ExtractionFailedError(AppError):
    error_code = "EXTRACTION_FAILED"


class ToolAuthorizationError(AppError):
    error_code = "TOOL_UNAUTHORIZED"


class ToolTimeoutError(AppError):
    error_code = "TOOL_TIMEOUT"
