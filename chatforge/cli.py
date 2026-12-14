"""Command-line interface for ChatForge."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional, Sequence

from . import __version__, ChatClient
from .providers.mock import MockProvider
from .providers.base import BaseProvider


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser."""
    parser = argparse.ArgumentParser(
        prog="chatforge",
        description="ChatForge - a lightweight LLM application framework",
    )
    parser.add_argument("--version", action="version", version=f"chatforge {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    chat = subparsers.add_parser("chat", help="Chat with a provider (mock by default)")
    chat.add_argument("message", nargs="?", help="A single message to send")
    chat.add_argument("--system", help="System prompt")
    chat.add_argument(
        "--provider",
        choices=["mock", "openai"],
        default="mock",
        help="Provider to use (default: mock, no API key needed)",
    )
    chat.add_argument("--model", help="Model identifier")

    subparsers.add_parser("demo", help="Run a guided demo of the framework")
    return parser


def _make_provider(args: argparse.Namespace) -> BaseProvider:
    """Instantiate the provider selected on the command line."""
    if args.provider == "openai":
        from .providers.openai import OpenAIProvider

        return OpenAIProvider(model=args.model or "gpt-4o-mini")
    return MockProvider(model=args.model or "mock-1")


def run_demo() -> None:
    """Print a short, deterministic demonstration of core features."""
    from .core.conversation import Conversation
    from .middleware import LoggingMiddleware, TimingMiddleware
    from .prompts import PromptTemplate

    print("== ChatForge demo ==\n")

    # 1. Prompt templates
    template = PromptTemplate("Summarize {{ topic }} in one sentence.")
    print("1) Template :", template.format(topic="the water cycle"))

    # 2. Conversation + client
    client = ChatClient(MockProvider(), middlewares=[TimingMiddleware()])
    response = client.ask("What is ChatForge?", system="Be helpful.")
    print("2) Reply    :", response.content)
    print("   Tokens   :", response.total_tokens)

    # 3. Persistence round-trip
    from .storage import SQLiteStore

    store = SQLiteStore(":memory:")
    conv = Conversation(system="Remember this.")
    store.save(conv)
    print("3) Storage  :", store.load(conv.id) is not None)

    # 4. Middleware pipeline
    client2 = ChatClient(MockProvider(responses=["pong"]))
    client2.add_middleware(TimingMiddleware())
    result = client2.ask("ping")
    print("4) Pipeline :", result.content, result.usage)

    print("\nDone. No API key required.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point. Returns an exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        run_demo()
        return 0

    if args.command == "chat":
        message = args.message or "Hello!"
        client = ChatClient(_make_provider(args))
        response = client.ask(message, system=args.system)
        print(response.content)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
