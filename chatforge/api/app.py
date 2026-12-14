"""FastAPI application factory.

The API is optional: ``chatforge`` works without FastAPI installed. Callers who
want the HTTP layer can ``pip install chatforge[api]`` and use
:func:`create_app`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..client import ChatClient
from ..providers.base import BaseProvider
from ..storage.base import ConversationStore

# Models are defined at module level (not inside create_app) so FastAPI can
# resolve them as request bodies across all versions.
try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover - API layer is optional
    _HAS_FASTAPI = False

    class BaseModel:  # type: ignore[no-redef]
        pass

    def Field(*args: Any, **kwargs: Any) -> Any:  # type: ignore[no-redef]
        return None


if _HAS_FASTAPI:

    class ChatRequest(BaseModel):
        message: str = Field(..., min_length=1, description="User message")
        conversation_id: Optional[str] = Field(
            None, description="Existing conversation id to continue"
        )
        system: Optional[str] = Field(None, description="System prompt for new chats")
        temperature: float = Field(0.7, ge=0.0, le=2.0)

    class ChatResponse(BaseModel):
        reply: str
        model: str
        conversation_id: str
        usage: Dict[str, int]


def create_app(
    provider: Optional[BaseProvider] = None,
    *,
    store: Optional[ConversationStore] = None,
) -> Any:
    """Build and return a FastAPI application.

    Args:
        provider: Provider backing completions. Defaults to ``MockProvider``.
        store: Optional conversation store. When given, chat endpoints persist
            conversations automatically.

    Returns:
        A configured ``fastapi.FastAPI`` instance.

    Raises:
        ImportError: If FastAPI is not installed.
    """
    if not _HAS_FASTAPI:  # pragma: no cover
        raise ImportError(
            "The REST API requires FastAPI. Install with: pip install 'chatforge[api]'"
        )

    from ..providers.mock import MockProvider

    provider = provider or MockProvider()
    client = ChatClient(provider)

    app = FastAPI(
        title="ChatForge API",
        description="A minimal, provider-agnostic LLM chat API.",
        version="0.1.0",
    )

    @app.get("/health")
    def health() -> Dict[str, str]:
        """Liveness probe."""
        return {"status": "ok", "provider": provider.name}

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        """Send a message and receive a reply, continuing a conversation if given."""
        if request.conversation_id:
            conv = client.get_conversation(request.conversation_id)
            if conv is None and store is not None:
                stored = store.load(request.conversation_id)
                if stored is not None:
                    conv = stored
                    client._conversations[conv.id] = conv
            if conv is None:
                raise HTTPException(status_code=404, detail="Conversation not found")
        else:
            conv = client.conversation(system=request.system)

        response = client.ask(
            request.message, conversation=conv, temperature=request.temperature
        )
        if store is not None:
            store.save(conv)
        return ChatResponse(
            reply=response.content,
            model=response.model,
            conversation_id=conv.id,
            usage=response.usage,
        )

    @app.get("/conversations", response_model=List[str])
    def list_conversations() -> List[str]:
        """List known conversation ids."""
        return list(client._conversations)

    return app
