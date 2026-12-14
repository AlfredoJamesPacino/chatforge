"""Abstract base class every model provider implements."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Union

from ..core.message import Message


class ProviderError(RuntimeError):
    """Raised when a provider fails to produce a completion."""


@dataclass
class CompletionResponse:
    """The result of a completion request.

    Attributes:
        content: Generated text.
        model: Identifier of the model that produced the response.
        usage: Token accounting, expected keys ``prompt_tokens``,
            ``completion_tokens`` and ``total_tokens``.
        raw: Provider-specific raw payload for advanced use cases.
        created_at: Unix timestamp of the response.
    """

    content: str
    model: str = "unknown"
    usage: Dict[str, int] = field(default_factory=dict)
    raw: Any = None
    created_at: float = field(default_factory=time.time)

    @property
    def total_tokens(self) -> int:
        """Total tokens reported by the provider, or 0 when unavailable."""
        return int(self.usage.get("total_tokens", 0))

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dictionary."""
        return {
            "content": self.content,
            "model": self.model,
            "usage": dict(self.usage),
            "created_at": self.created_at,
        }


class BaseProvider(ABC):
    """Interface contract for all chat model providers.

    Subclasses only need to implement :meth:`complete` and, optionally,
    :meth:`stream`. Everything else (middleware hooks, conversation helpers)
    is shared.
    """

    def __init__(self, *, model: str = "default", **kwargs: Any) -> None:
        self.model = model
        self.config: Dict[str, Any] = dict(kwargs)

    @property
    def name(self) -> str:
        """Human-readable provider name, e.g. ``MockProvider``."""
        return type(self).__name__

    @abstractmethod
    def complete(
        self,
        messages: Union[List[Message], List[Dict[str, Any]]],
        *,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        """Generate a single completion for a list of messages."""

    def stream(
        self,
        messages: Union[List[Message], List[Dict[str, Any]]],
        *,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Iterator[str]:
        """Yield completion text incrementally.

        Providers that do not support streaming fall back to yielding the full
        :meth:`complete` result as one chunk.
        """
        yield self.complete(
            messages, temperature=temperature, max_tokens=max_tokens, **kwargs
        ).content

    @staticmethod
    def _normalize(
        messages: Union[List[Message], List[Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        """Convert ``Message`` objects (or dicts) into plain dictionaries."""
        normalized: List[Dict[str, Any]] = []
        for message in messages:
            if isinstance(message, Message):
                normalized.append(message.to_dict(include_metadata=False))
            elif isinstance(message, dict):
                normalized.append(dict(message))
            else:
                raise TypeError(
                    f"messages must contain Message or dict, got {type(message).__name__}"
                )
        return normalized

    def __repr__(self) -> str:
        return f"{self.name}(model={self.model!r})"
