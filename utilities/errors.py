from __future__ import annotations


class AppError(Exception):
    """Base application error carrying a safe, user-facing message."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str, *, status_code: int | None = None, code: str | None = None):
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class ConflictError(AppError):
    status_code = 409
    code = "conflict"


class ValidationError(AppError):
    status_code = 400
    code = "validation_error"


class InvalidModelError(ValidationError):
    code = "invalid_model"


class LLMError(AppError):
    status_code = 502
    code = "llm_error"


class MissingAPIKeyError(LLMError):
    status_code = 400
    code = "missing_api_key"


class InvalidAPIKeyError(LLMError):
    status_code = 401
    code = "invalid_api_key"


class RateLimitError(LLMError):
    status_code = 429
    code = "rate_limit"


class LLMTimeoutError(LLMError):
    status_code = 504
    code = "timeout"


class ModelUnavailableError(LLMError):
    status_code = 503
    code = "model_unavailable"


def map_groq_error(exc: Exception) -> LLMError:
    """Map provider/network exceptions to safe user-facing LLMError instances."""
    if isinstance(exc, LLMError):
        return exc

    name = type(exc).__name__.lower()
    text = str(exc).lower()
    status = getattr(exc, "status_code", None)

    if status == 401 or "authenticationerror" in name or "invalid api key" in text or "api_key" in text and "invalid" in text:
        return InvalidAPIKeyError("Groq API key is invalid or unauthorized. Please check GROQ_API_KEY in your .env file.")
    if status == 429 or "ratelimiterror" in name or "rate limit" in text or "too many requests" in text:
        return RateLimitError("Groq rate limit reached. Please wait a moment and try again.")
    if "timeout" in name or isinstance(exc, TimeoutError) or "timed out" in text:
        return LLMTimeoutError("The request to Groq timed out. Please try again.")
    if status == 404 or "model_not_found" in text or "does not exist" in text or "decommissioned" in text or "unavailable" in text:
        return ModelUnavailableError("The selected model is currently unavailable on Groq. Please choose another model.")
    if status == 503 or "service unavailable" in text or "overloaded" in text:
        return ModelUnavailableError("Groq is temporarily unavailable. Please try again shortly.")
    return LLMError("Failed to generate a response from the language model. Please try again.")


def is_retryable_llm_error(exc: Exception) -> bool:
    mapped = map_groq_error(exc)
    return isinstance(mapped, (RateLimitError, LLMTimeoutError))
