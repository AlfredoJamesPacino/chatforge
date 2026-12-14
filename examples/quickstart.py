"""Quickstart example - runs with no API key.

Run from the repository root:
    python examples/quickstart.py
"""

import sys
from pathlib import Path

# Allow running this file directly, even before `pip install -e .`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chatforge import ChatClient, Conversation, MockProvider  # noqa: E402
from chatforge.middleware import TimingMiddleware
from chatforge.prompts import PromptTemplate
from chatforge.storage import SQLiteStore


def main() -> None:
    # 1. Prompt templating
    greeting = PromptTemplate("You are a {{ role }} assistant. Be {{ tone }}.")
    system_prompt = greeting.format(role="travel", tone="concise")
    print(f"System prompt: {system_prompt}\n")

    # 2. A client with middleware
    client = ChatClient(
        MockProvider(responses=["Paris!", "It's called the Eiffel Tower."]),
        middlewares=[TimingMiddleware()],
    )

    conv = client.conversation(system=system_prompt)

    # 3. Multi-turn chat
    for question in ["Capital of France?", "What's the famous tower there?"]:
        response = client.ask(question, conversation=conv)
        print(f"You: {question}")
        print(f"Bot: {response.content}  ({response.total_tokens} tokens)\n")

    # 4. Persist and reload
    store = SQLiteStore(":memory:")
    store.save(conv)
    restored = store.load(conv.id)
    print(f"Persisted {len(restored)} messages, conversation id: {conv.id[:8]}...")


if __name__ == "__main__":
    main()
