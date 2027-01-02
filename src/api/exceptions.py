import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from src.core.errors import (
    AppError,
    ExtractionFailedError,
    InvalidTransitionError,
    ThreadNotFoundError,
    ToolAuthorizationError,
    ToolTimeoutError,
    UpstreamUnavailableError,
    ValidationInputError,
)
from src.core.observability import get_request_id

logger = logging.getLogger(__name__)

_ERROR_STATUS_MAP: dict[type[AppError], int] = {
    ToolAuthorizationError: 403,
    ThreadNotFoundError: 404,
    InvalidTransitionError: 409,
    ValidationInputError: 422,
    ExtractionFailedError: 502,
    UpstreamUnavailableError: 503,
    ToolTimeoutError: 504,
}


def _error_payload(detail: str, error_code: str) -> dict[str, str]:
    return {
        "detail": detail,
        "error_code": error_code,
        "request_id": get_request_id(),
    }


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        status_code = _ERROR_STATUS_MAP.get(type(exc), 500)
        if status_code >= 500:
            logger.error(
                "Domain upstream error (%s) on %s %s: %s",
                exc.error_code,
                request.method,
                request.url.path,
                exc,
            )
        return JSONResponse(
            status_code=status_code,
            content=_error_payload(str(exc), exc.error_code),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content=_error_payload("Internal server error", "INTERNAL_ERROR"),
        )
