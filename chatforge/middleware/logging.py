"""Built-in logging and timing middleware."""

from __future__ import annotations

import logging
from typing import Any, Optional

from ..providers.base import CompletionResponse
from .base import Middleware, MiddlewareContext

logger = logging.getLogger("chatforge")


class LoggingMiddleware(Middleware):
    """Log each completion request and its outcome.

    Args:
        log_content: Whether to include message/response text in logs. Disable
            in production when handling sensitive data.
        level: Numeric logging level (defaults to ``logging.INFO``).
    """

    def __init__(
        self, *, log_content: bool = False, level: int = logging.INFO
    ) -> None:
        self.log_content = log_content
        self.level = level

    def before(self, messages: Any, context: MiddlewareContext) -> None:
        logger.log(
            self.level,
            "request provider=%s model=%s messages=%d",
            context.provider_name,
            context.model,
            context.message_count,
        )
        if self.log_content:
            logger.log(self.level, "request messages=%r", messages)

    def after(
        self, messages: Any, response: CompletionResponse, context: MiddlewareContext
    ) -> CompletionResponse:
        logger.log(
            self.level,
            "response model=%s tokens=%d elapsed=%.1fms",
            response.model,
            response.total_tokens,
            context.elapsed_ms,
        )
        return response


class TimingMiddleware(Middleware):
    """Attach elapsed time to each response's ``metadata``-like raw payload."""

    def after(
        self, messages: Any, response: CompletionResponse, context: MiddlewareContext
    ) -> CompletionResponse:
        response.usage.setdefault("elapsed_ms", round(context.elapsed_ms, 2))
        return response
