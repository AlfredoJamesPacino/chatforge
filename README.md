# ChatForge

> A lightweight, production-ready framework for building LLM applications in Python.

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-passing-green.svg)](tests/)

ChatForge is a clean, composable toolkit for building applications on top of large language models. It gives you the abstractions you actually need — pluggable model providers, prompt templates, conversation state, middleware, persistence, and a ready-to-use REST API — without the bloat.

**Design goal:** zero required dependencies. The core runs on the Python standard library alone, so anyone can clone this repo and run every example with **no API key and no install step**.

---

## Table of Contents

- [Why ChatForge?](#why-chatforge)
- [Architecture](#architecture)
- [Features](#features)
- [Quick Start](#quick-start)
- [Usage Examples](#usage-examples)
- [REST API](#rest-api)
- [CLI](#cli)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Design Decisions](#design-decisions)
- [Roadmap](#roadmap)
- [License](#license)

---

## Why ChatForge?

Most LLM toy projects are a single script with an API call hard-coded in the middle. ChatForge takes the engineering seriously:

- **Provider-agnostic** — swap OpenAI for a mock, a local model, or your own provider by implementing one method.
- **Testable by design** — a deterministic `MockProvider` means the whole codebase is unit-testable offline with zero network calls.
- **Composable** — middleware, storage, and templates are independent layers you opt into.
- **Production-minded** — typed API, defensive serialization, error types, and honest token budgeting.

It is deliberately small enough to read end-to-end in an afternoon, but structured the way a real service would be.

---

## Architecture

```
                       ┌─────────────────────────────────────┐
                       │            ChatClient                │
                       │  (conversation state + orchestration)│
                       └───────────────┬─────────────────────┘
                                       │
        ┌──────────────┐               │               ┌──────────────────┐
        │PromptTemplate│─────► messages│               │  Middleware      │
        └──────────────┘               │               │ (logging/timing) │
                                       ▼               └────────┬─────────┘
                       ┌───────────────────────────────────────▼───────┐
                       │              BaseProvider                     │
                       │         complete() / stream()                 │
                       └───────┬───────────────────────┬───────────────┘
                               │                       │
                   ┌───────────▼──────────┐  ┌─────────▼──────────┐
                   │    MockProvider      │  │  OpenAIProvider    │
                   │ (offline, no key)    │  │ (urllib, no SDK)   │
                   └──────────────────────┘  └────────────────────┘
                               │
                       ┌───────▼────────┐
                       │ ConversationStore│
                       │  (SQLite)       │
                       └────────────────┘

   Optional HTTP layer:  FastAPI app ──► ChatClient
```

Layers are decoupled: the HTTP API, CLI, and direct Python usage all funnel through the same `ChatClient` and provider interface.

---

## Features

| Layer | What you get |
|-------|--------------|
| **Core** | Immutable `Message` model with role/serialization helpers; `Conversation` with token estimation, history trimming, and round-trip serialization |
| **Providers** | Abstract `BaseProvider`; deterministic `MockProvider` for offline work; `OpenAIProvider` using only `urllib` (works with any OpenAI-compatible endpoint) |
| **Client** | `ChatClient` for multi-turn chat with automatic turn management and middleware support |
| **Prompts** | `PromptTemplate` with `{{ variable }}` substitution, strict validation, and file loading |
| **Middleware** | Onion-model pipeline with built-in logging and timing middleware |
| **Storage** | `ConversationStore` interface and a `SQLiteStore` implementation (standard library `sqlite3`) |
| **API** | Optional FastAPI app with `/health`, `/chat`, and `/conversations` endpoints |
| **CLI** | `chatforge chat` and a guided `chatforge demo` |

---

## Quick Start

```bash
git clone https://github.com/AlfredoJamesPacino/chatforge.git
cd chatforge

# No install needed for the core/demo — just Python 3.9+
python -m chatforge demo

# Or run the guided example
python examples/quickstart.py
```

Expected output (deterministic, no network):

```
== ChatForge demo ==

1) Template : Summarize the water cycle in one sentence.
2) Reply    : [mock:...] You said: What is ChatForge? — Got it.
   Tokens   : 24
3) Storage  : True
4) Pipeline : pong {'elapsed_ms': 0.01}

Done. No API key required.
```

To use the real OpenAI API or install with extras:

```bash
pip install -e '.[api,dev]'
export OPENAI_API_KEY=sk-...        # or copy .env.example -> .env
```

---

## Usage Examples

### 1. Multi-turn chat with a provider

```python
from chatforge import ChatClient, MockProvider

client = ChatClient(MockProvider())
conv = client.conversation(system="You are a concise assistant.")

print(client.ask("What is Python?", conversation=conv).content)
print(client.ask("Give me an example.", conversation=conv).content)
# The assistant replies are appended to `conv` automatically.
```

### 2. Swap in the real OpenAI API

```python
from chatforge import ChatClient
from chatforge.providers.openai import OpenAIProvider

client = ChatClient(OpenAIProvider(model="gpt-4o-mini"))
reply = client.ask("Explain async/await in one paragraph.")
print(reply.content, reply.total_tokens)
```

Works with any OpenAI-compatible endpoint (vLLM, Ollama, etc.):

```python
OpenAIProvider(base_url="http://localhost:11434/v1", api_key="ollama")
```

### 3. Prompt templates

```python
from chatforge.prompts import PromptTemplate

t = PromptTemplate("Translate '{{ text }}' into {{ lang }}.")
print(t.format(text="Good morning", lang="Japanese"))
# Missing variables raise TemplateError instead of silently rendering empty.
```

### 4. Middleware pipeline

```python
from chatforge import ChatClient, MockProvider
from chatforge.middleware import LoggingMiddleware, TimingMiddleware

client = ChatClient(
    MockProvider(),
    middlewares=[LoggingMiddleware(), TimingMiddleware()],
)
client.ask("hi")  # logs request/response and attaches elapsed_ms to usage
```

### 5. Persistence

```python
from chatforge import Conversation
from chatforge.storage import SQLiteStore

store = SQLiteStore("chats.db")
conv = Conversation(system="Remember me.")
conv.add_user("My favorite color is blue.")
store.save(conv)

restored = store.load(conv.id)
print([m.content for m in restored])
```

---

## REST API

```python
from chatforge.api import create_app

app = create_app()  # uses MockProvider by default
# uvicorn module:app --reload
```

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Liveness probe with active provider name |
| `POST` | `/chat` | Send a message; optionally continue a conversation by id |
| `GET` | `/conversations` | List in-memory conversation ids |

Example request:

```bash
curl -X POST http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message": "Hello!", "system": "Be brief."}'
```

```json
{
  "reply": "[mock:...] You said: Hello! — Understood.",
  "model": "mock-1",
  "conversation_id": "3f2a...",
  "usage": {"prompt_tokens": 6, "completion_tokens": 12, "total_tokens": 18}
}
```

---

## CLI

```bash
python -m chatforge demo                       # guided feature walkthrough
python -m chatforge chat "Hello there"         # single mock chat
python -m chatforge chat "Hi" --provider openai --model gpt-4o-mini
python -m chatforge --version
```

---

## Project Structure

```
chatforge/
├── chatforge/
│   ├── __init__.py          # public API re-exports
│   ├── __main__.py          # python -m chatforge
│   ├── cli.py               # argparse CLI + demo
│   ├── client.py            # ChatClient orchestration
│   ├── core/
│   │   ├── message.py       # Message, Role
│   │   └── conversation.py  # Conversation, token estimate, trimming
│   ├── providers/
│   │   ├── base.py          # BaseProvider, CompletionResponse, ProviderError
│   │   ├── mock.py          # deterministic offline provider
│   │   └── openai.py        # OpenAI / compatible provider (urllib only)
│   ├── prompts/
│   │   └── template.py      # PromptTemplate
│   ├── middleware/
│   │   ├── base.py          # Middleware, pipeline builder
│   │   └── logging.py       # logging + timing middleware
│   ├── storage/
│   │   ├── base.py          # ConversationStore ABC
│   │   └── sqlite.py        # SQLiteStore
│   └── api/
│       └── app.py           # FastAPI factory
├── examples/
│   └── quickstart.py
├── tests/
│   ├── test_conversation.py
│   ├── test_providers.py
│   └── test_storage_and_prompts.py
├── pyproject.toml
├── requirements.txt
├── .env.example
├── LICENSE
└── README.md
```

---

## Testing

```bash
pip install -e '.[dev]'
pytest
```

The suite covers message/conversation models, serialization round-trips, both providers, the client, middleware ordering, templating, and storage. Everything runs offline against `MockProvider` and an in-memory SQLite database — no keys, no network, no flakiness.

---

## Design Decisions

A few intentional choices, in case you're curious about the "why":

- **No hard dependencies.** The core uses only the standard library. `OpenAIProvider` uses `urllib` rather than the official SDK, and the FastAPI layer is an optional extra. This keeps the install surface tiny and makes the project trivial to run anywhere.
- **Deterministic mock.** The default provider produces repeatable output, so demos and tests never depend on a live model. This is what makes "clone and run" actually true.
- **Frozen messages.** `Message` is a frozen dataclass, preventing accidental mutation of conversation history.
- **Honest token estimates.** Token counting is documented as a heuristic, not a precise tokenizer. The code says what it does instead of overpromising.
- **Layered, not nested.** Providers, middleware, storage, and templates don't import each other; `ChatClient` is the only composition point. Adding a new provider or store is a single-file change.

---

## Roadmap

- [ ] Streaming-aware middleware hooks
- [ ] Async provider interface (`acomplete` / `astream`)
- [ ] Additional providers (Anthropic, Ollama native)
- [ ] Redis / PostgreSQL stores
- [ ] Tool-calling / function-calling abstractions
- [ ] Token budget-aware conversation summarization

---

## License

[MIT](LICENSE) — free to use, modify, and distribute.

---

*Built as a clean-room demonstration of LLM application engineering. Questions and contributions welcome.*
