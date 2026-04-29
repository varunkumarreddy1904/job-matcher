from typing import Any


class AppError(Exception):
    def __init__(self, error_code: str, message: str, details: dict[str, Any] | None = None) -> None:
        self.error_code = error_code
        self.message = message
        self.details: dict[str, Any] = details or {}
        super().__init__(message)


class ParseError(AppError):
    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__("parse_error", message, details)


class ModelNotLoadedError(AppError):
    def __init__(self, message: str = "ML model is not loaded") -> None:
        super().__init__("model_not_loaded", message)


class ValidationError(AppError):
    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__("validation_failed", message, details)
