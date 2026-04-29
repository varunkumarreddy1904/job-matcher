import logging
from typing import Any

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.exceptions import AppError, ModelNotLoadedError, ParseError
from app.core.logging import request_id_var

logger = logging.getLogger(__name__)


def _body(error_code: str, message: str, details: dict[str, Any]) -> dict[str, Any]:
    return {
        "error_code": error_code,
        "message": message,
        "request_id": request_id_var.get(),
        "details": details,
    }


async def parse_error_handler(request: Request, exc: ParseError) -> JSONResponse:
    logger.error("ParseError: %s", exc.message)
    return JSONResponse(status_code=422, content=_body(exc.error_code, exc.message, exc.details))


async def model_not_loaded_handler(request: Request, exc: ModelNotLoadedError) -> JSONResponse:
    logger.error("ModelNotLoadedError: %s", exc.message)
    return JSONResponse(status_code=503, content=_body(exc.error_code, exc.message, exc.details))


async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    logger.error("AppError [%s]: %s", exc.error_code, exc.message)
    return JSONResponse(status_code=400, content=_body(exc.error_code, exc.message, exc.details))


async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content=_body("validation_failed", "Request validation failed", {"errors": exc.errors()}),
    )


async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception")
    return JSONResponse(
        status_code=500,
        content=_body("internal_error", "An unexpected error occurred", {}),
    )
