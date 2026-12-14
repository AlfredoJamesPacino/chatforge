"""Conversation state management.

A :class:`Conversation` owns an ordered list of :class:`Message` objects and
provides helpers for common operations: appending turns, estimating token
usage, truncating history to fit a context window, and serialization.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, Iterable, Iterator, List, Optional

from .message import Message, Role


def estimate_tokens(text: str) -> int:
    """Approximate the number of tokens in ``text``.

    This is a deliberately simple heuristic (~4 characters per token for
    English). It is good enough for budget checks and window trimming; it is
    *not* a substitute for a provider-specific tokenizer.

    Args:
        text: Input text.

    Returns:
        A non-negative integer estimate.
    """
    if not text:
        return 0
    return max(1, -(-len(text) // 4))  # ceil(len / 4)


class Conversation:
    """An ordered, mutable sequence of chat messages.

    Args:
        system: Optional system prompt, inserted as the first message.
        id: Stable identifier; generated as a UUID4 hex string when omitted.
        metadata: Arbitrary data associated with the conversation.

    Example:
        >>> conv = Conversation(system="Be concise.")
        >>> conv.add_user("What is 2+2?")
        >>> conv.add_assistant("4")
        >>> len(conv)
        3
    """

    def __init__(
        self,
        system: Optional[str] = None,
        *,
        id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.id = id or uuid.uuid4().hex
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self._messages: List[Message] = []
        if system is not None:
            self._messages.append(Message.system(system))

    # ---- sequence protocol -------------------------------------------------
    def __len__(self) -> int:
        return len(self._messages)

    def __iter__(self) -> Iterator[Message]:
        return iter(self._messages)

    def __getitem__(self, index: int) -> Message:
        return self._messages[index]

    @property
    def messages(self) -> List[Message]:
        """A shallow copy of the message list (defensive against mutation)."""
        return list(self._messages)

    # ---- mutation ----------------------------------------------------------
    def add(self, message: Message) -> "Conversation":
        """Append a message and return ``self`` for chaining."""
        if not isinstance(message, Message):
            raise TypeError(f"expected Message, got {type(message).__name__}")
        self._messages.append(message)
        return self

    def add_user(self, content: str, **kwargs: Any) -> "Conversation":
        """Append a user message."""
        return self.add(Message.user(content, **kwargs))

    def add_assistant(self, content: str, **kwargs: Any) -> "Conversation":
        """Append an assistant message."""
        return self.add(Message.assistant(content, **kwargs))

    def extend(self, messages: Iterable[Message]) -> "Conversation":
        """Append several messages."""
        for message in messages:
            self.add(message)
        return self

    def clear(self, *, keep_system: bool = True) -> "Conversation":
        """Remove messages, optionally preserving the leading system message."""
        if keep_system and self._messages and self._messages[0].role == Role.SYSTEM:
            self._messages = [self._messages[0]]
        else:
            self._messages = []
        return self

    # ---- queries -----------------------------------------------------------
    @property
    def last_message(self) -> Optional[Message]:
        """The most recent message, or ``None`` if empty."""
        return self._messages[-1] if self._messages else None

    def by_role(self, role: Role) -> List[Message]:
        """Return all messages authored by ``role``."""
        return [m for m in self._messages if m.role == role]

    def token_count(self) -> int:
        """Estimate total tokens across all messages, including a small overhead."""
        total = sum(estimate_tokens(m.content) for m in self._messages)
        total += len(self._messages) * 4  # per-message framing overhead
        return total

    def trim(self, max_tokens: int, *, keep_system: bool = True) -> "Conversation":
        """Trim oldest non-system messages until under ``max_tokens``.

        Args:
            max_tokens: Token budget.
            keep_system: Preserve the leading system message regardless of cost.

        Returns:
            ``self``, mutated in place.

        Note:
            If a single kept message already exceeds the budget, it is retained
            so the conversation never becomes empty unexpectedly.
        """
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        while self.token_count() > max_tokens and len(self._messages) > 0:
            first_is_system = (
                keep_system
                and self._messages
                and self._messages[0].role == Role.SYSTEM
            )
            if first_is_system and len(self._messages) == 1:
                break
            drop_index = 1 if first_is_system else 0
            self._messages.pop(drop_index)
        return self

    # ---- serialization -----------------------------------------------------
    def to_list(self, *, include_metadata: bool = False) -> List[Dict[str, Any]]:
        """Serialize all messages to provider-ready dictionaries."""
        return [m.to_dict(include_metadata=include_metadata) for m in self._messages]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the whole conversation (including metadata) to a dict."""
        return {
            "id": self.id,
            "metadata": dict(self.metadata),
            "messages": [m.to_dict(include_metadata=True) for m in self._messages],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Conversation":
        """Rebuild a conversation produced by :meth:`to_dict`."""
        messages = data.get("messages", [])
        first = messages[0] if messages else {}
        system = first.get("content") if first.get("role") == Role.SYSTEM.value else None

        conv = cls(system=system, id=data.get("id"), metadata=data.get("metadata"))
        start = 1 if system is not None else 0
        for raw in messages[start:]:
            conv.add(Message(
                role=raw["role"],
                content=raw["content"],
                name=raw.get("name"),
                metadata=dict(raw.get("metadata", {})),
                created_at=raw.get("created_at", 0.0),
            ))
        return conv

    def __repr__(self) -> str:
        return f"Conversation(id={self.id!r}, messages={len(self._messages)})"
