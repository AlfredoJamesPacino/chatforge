"""Middleware pipeline primitives."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

from ..providers.base import CompletionResponse


@dataclass
class MiddlewareContext:
    """Per-request context shared across middleware hooks."""

    provider_name: str
    model: str
    message_count: int
    extras: Dict[str, Any] = field(default_factory=dict)
    start_time: float = field(default_factory=time.time)

    @property
    def elapsed_ms(self) -> float:
        """Milliseconds elapsed since the context was created."""
        return (time.time() - self.start_time) * 1000


# Handler signature: takes messages + context, returns a completion.
Handler = Callable[[Any, MiddlewareContext], CompletionResponse]


class Middleware:
    """Base class for request/response middleware.

    Subclass and override :meth:`before` and/or :meth:`after` to observe or
    transform completion calls.
    """

    def before(self, messages: Any, context: MiddlewareContext) -> None:
        """Called immediately before the provider handles the request."""

    def after(
        self, messages: Any, response: CompletionResponse, context: MiddlewareContext
    ) -> CompletionResponse:
        """Called after the provider returns; may replace the response."""
        return response


def build_pipeline(
    handler: Handler, middlewares: List[Middleware]
) -> Handler:
    """Wrap ``handler`` with the given middleware chain.

    ``before`` hooks run in order; ``after`` hooks run in reverse order, giving
    an "onion" model similar to web frameworks.
    """

    def wrapped(messages: Any, context: MiddlewareContext) -> CompletionResponse:
        for middleware in middlewares:
            middleware.before(messages, context)
        response = handler(messages, context)
        for middleware in reversed(middlewares):
            response = middleware.after(messages, response, context)
        return response

    return wrapped
