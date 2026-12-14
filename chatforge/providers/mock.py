"""Deterministic offline provider for tests and demos.

MockProvider makes the entire framework usable with zero configuration and no
API key. That is intentional: a reviewer cloning this repository can run every
example immediately.
"""

from __future__ import annotations

import random
from typing import Any, Dict, Iterator, List, Optional, Union

from ..core.message import Message
from .base import BaseProvider, CompletionResponse


class MockProvider(BaseProvider):
    """A deterministic, offline LLM provider for development and demos.

    Args:
        responses: Optional fixed sequence of reply strings. When exhausted,
            the provider cycles back to the first entry.
        model: Model name reported in responses.
        latency: Simulated delay per completion, in seconds (default 0).

    Example:
        >>> provider = MockProvider(responses=["Hi there!"])
        >>> provider.complete([Message.user("hello")]).content
        'Hi there!'
    """

    def __init__(
        self,
        responses: Optional[List[str]] = None,
        *,
        model: str = "mock-1",
        latency: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(model=model, **kwargs)
        self.responses = list(responses) if responses else None
        self.latency = max(0.0, float(latency))
        self._cursor = 0
        self.call_count = 0

    def complete(
        self,
        messages: Union[List[Message], List[Dict[str, Any]]],
        *,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        """Return a deterministic reply built from the conversation."""
        if self.latency:
            import time

            time.sleep(self.latency)

        normalized = self._normalize(messages)
        self.call_count += 1

        if self.responses:
            content = self.responses[self._cursor % len(self.responses)]
            self._cursor += 1
        else:
            content = self._generate(normalized)

        if max_tokens is not None and max_tokens > 0:
            # Cheap word-boundary truncation to honour max_tokens approximately.
            words = content.split()
            content = " ".join(words[: max_tokens * 2])

        prompt_chars = sum(len(str(m.get("content", ""))) for m in normalized)
        prompt_tokens = -(-prompt_chars // 4)
        completion_tokens = -(-len(content) // 4)
        return CompletionResponse(
            content=content,
            model=self.model,
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            raw={"echo_messages": len(normalized)},
        )

    def stream(
        self,
        messages: Union[List[Message], List[Dict[str, Any]]],
        *,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Iterator[str]:
        """Stream the reply word-by-word, mimicking real token streaming."""
        response = self.complete(
            messages, temperature=temperature, max_tokens=max_tokens, **kwargs
        )
        for word in response.content.split(" "):
            yield word if word == "" else word + " "

    @staticmethod
    def _generate(messages: List[Dict[str, Any]]) -> str:
        """Build a deterministic reply echoing the last user message."""
        last_user = ""
        for message in reversed(messages):
            if message.get("role") == "user":
                last_user = str(message.get("content", ""))
                break

        if not last_user:
            return "I'm a mock assistant. Send me a message and I'll echo it back."

        # Deterministic: no randomness in the default reply.
        seed = sum(ord(c) for c in last_user)
        suffix = random.Random(seed).choice(
            ["Looks good!", "Got it.", "Thanks for sharing.", "Understood."]
        )
        return f"[mock:{seed % 1000}] You said: {last_user} — {suffix}"
