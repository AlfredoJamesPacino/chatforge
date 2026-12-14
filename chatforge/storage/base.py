"""Storage interface for conversations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

from ..core.conversation import Conversation


class ConversationStore(ABC):
    """Abstract persistence layer for :class:`Conversation` objects."""

    @abstractmethod
    def save(self, conversation: Conversation) -> None:
        """Persist a conversation (create or update)."""

    @abstractmethod
    def load(self, conversation_id: str) -> Optional[Conversation]:
        """Return a conversation by id, or ``None`` when absent."""

    @abstractmethod
    def list(self) -> List[str]:
        """Return the ids of all stored conversations."""

    @abstractmethod
    def delete(self, conversation_id: str) -> bool:
        """Delete a conversation; return ``True`` if one was removed."""
