"""ChatForge - A lightweight, production-ready LLM application framework.

ChatForge provides clean abstractions for building LLM-powered applications:
pluggable model providers, prompt templates, conversation management,
middleware, persistent storage, and a ready-to-use REST API.

Quick start:
    >>> from chatforge import Conversation, MockProvider
    >>> conv = Conversation(system="You are a helpful assistant.")
    >>> conv.add_user("Hello!")
    >>> reply = MockProvider().complete(conv.messages)
    >>> print(reply.content)
"""

from __future__ import annotations

from .client import ChatClient
from .core.conversation import Conversation
from .core.message import Message, Role
from .providers.base import BaseProvider, CompletionResponse, ProviderError
from .providers.mock import MockProvider

__version__ = "0.1.0"

__all__ = [
    "BaseProvider",
    "ChatClient",
    "CompletionResponse",
    "Conversation",
    "Message",
    "MockProvider",
    "ProviderError",
    "Role",
    "__version__",
]
