"""High-level client tying providers, middleware, and conversations together."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from .core.conversation import Conversation
from .core.message import Message
from .middleware.base import Middleware, MiddlewareContext, build_pipeline
from .providers.base import BaseProvider, CompletionResponse


class ChatClient:
    """A stateful client that manages conversations on top of a provider.

    Args:
        provider: The model provider to use.
        middlewares: Optional middleware chain applied to every completion.

    Example:
        >>> from chatforge import MockProvider
        >>> client = ChatClient(MockProvider(responses=["Hello!"]))
        >>> reply = client.ask("Hi")
        >>> reply.content
        'Hello!'
    """

    def __init__(
        self,
        provider: BaseProvider,
        *,
        middlewares: Optional[List[Middleware]] = None,
    ) -> None:
        if not isinstance(provider, BaseProvider):
            raise TypeError("provider must be a BaseProvider instance")
        self.provider = provider
        self.middlewares: List[Middleware] = list(middlewares or [])
        self._conversations: Dict[str, Conversation] = {}

    def add_middleware(self, middleware: Middleware) -> "ChatClient":
        """Append a middleware to the chain."""
        self.middlewares.append(middleware)
        return self

    def conversation(
        self, *, system: Optional[str] = None, id: Optional[str] = None
    ) -> Conversation:
        """Create and register a new conversation."""
        conv = Conversation(system=system, id=id)
        self._conversations[conv.id] = conv
        return conv

    def get_conversation(self, conversation_id: str) -> Optional[Conversation]:
        """Look up a previously registered conversation."""
        return self._conversations.get(conversation_id)

    def ask(
        self,
        message: str,
        *,
        conversation: Optional[Conversation] = None,
        system: Optional[str] = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        """Append ``message`` to a conversation and generate a reply.

        The assistant reply is appended back to the conversation so subsequent
        calls continue the same thread.
        """
        conv = conversation or self.conversation(system=system)
        conv.add_user(message)
        response = self.complete(conv, **kwargs)
        conv.add_assistant(response.content, metadata={"model": response.model})
        return response

    def complete(
        self,
        messages: Union[Conversation, List[Message], List[Dict[str, Any]]],
        **kwargs: Any,
    ) -> CompletionResponse:
        """Run a completion through the middleware pipeline."""
        if isinstance(messages, Conversation):
            wire: Any = messages.to_list()
            message_count = len(messages)
        elif isinstance(messages, list):
            wire = messages
            message_count = len(messages)
        else:
            raise TypeError("messages must be a Conversation or a list")

        context = MiddlewareContext(
            provider_name=self.provider.name,
            model=self.provider.model,
            message_count=message_count,
        )

        def handler(msgs: Any, _ctx: MiddlewareContext) -> CompletionResponse:
            return self.provider.complete(msgs, **kwargs)

        pipeline = build_pipeline(handler, self.middlewares)
        return pipeline(wire, context)

    def __repr__(self) -> str:
        return f"ChatClient(provider={self.provider!r}, middlewares={len(self.middlewares)})"
