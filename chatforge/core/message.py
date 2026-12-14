"""Message data models.

A :class:`Message` is the atomic unit of a conversation. Messages are
immutable-by-convention dataclasses that serialize cleanly to the wire format
expected by most LLM providers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


class Role(str, Enum):
    """The author of a message.

    Subclasses ``str`` so roles compare equal to their string values and can be
    passed directly to JSON serializers without conversion.
    """

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class Message:
    """A single message in a conversation.

    Args:
        role: Who produced the message.
        content: Textual content of the message.
        name: Optional speaker name (used for multi-agent / tool messages).
        metadata: Arbitrary structured data attached to the message, e.g.
            token counts, tool call payloads, or retrieval context.
        created_at: Unix timestamp; defaults to the time of construction.

    Example:
        >>> msg = Message(Role.USER, "Hello")
        >>> msg.to_dict()["role"]
        'user'
    """

    role: Role
    content: str
    name: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if isinstance(self.role, str):
            # dataclass(frozen=True) requires object.__setattr__ for assignment.
            object.__setattr__(self, "role", Role(self.role))
        if not isinstance(self.content, str):
            raise TypeError(f"content must be str, got {type(self.content).__name__}")

    def to_dict(self, *, include_metadata: bool = True) -> Dict[str, Any]:
        """Serialize to the provider wire format.

        Args:
            include_metadata: When ``False``, drop the ``metadata`` key. Useful
                for providers that reject unknown fields.
        """
        data: Dict[str, Any] = {"role": self.role.value, "content": self.content}
        if self.name is not None:
            data["name"] = self.name
        if include_metadata and self.metadata:
            data["metadata"] = dict(self.metadata)
        return data

    @classmethod
    def system(cls, content: str, **kwargs: Any) -> "Message":
        """Convenience constructor for a system message."""
        return cls(Role.SYSTEM, content, **kwargs)

    @classmethod
    def user(cls, content: str, **kwargs: Any) -> "Message":
        """Convenience constructor for a user message."""
        return cls(Role.USER, content, **kwargs)

    @classmethod
    def assistant(cls, content: str, **kwargs: Any) -> "Message":
        """Convenience constructor for an assistant message."""
        return cls(Role.ASSISTANT, content, **kwargs)

    @classmethod
    def tool(cls, content: str, **kwargs: Any) -> "Message":
        """Convenience constructor for a tool result message."""
        return cls(Role.TOOL, content, **kwargs)
