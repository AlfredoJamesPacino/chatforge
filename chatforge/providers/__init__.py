"""Model provider abstractions and implementations."""

from .base import BaseProvider, CompletionResponse, ProviderError
from .mock import MockProvider

__all__ = ["BaseProvider", "CompletionResponse", "MockProvider", "ProviderError"]

# OpenAIProvider is exported lazily to avoid importing optional dependencies.
try:
    from .openai import OpenAIProvider

    __all__.append("OpenAIProvider")
except ImportError:  # pragma: no cover - depends on optional install
    pass
