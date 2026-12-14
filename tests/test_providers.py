"""Tests for providers and the high-level client."""

import pytest

from chatforge import ChatClient, Conversation, Message, MockProvider
from chatforge.middleware.base import Middleware, MiddlewareContext
from chatforge.middleware import TimingMiddleware
from chatforge.providers.base import CompletionResponse


def test_mock_provider_fixed_responses():
    provider = MockProvider(responses=["a", "b"])
    assert provider.complete([Message.user("x")]).content == "a"
    assert provider.complete([Message.user("x")]).content == "b"
    assert provider.complete([Message.user("x")]).content == "a"  # cycles


def test_mock_provider_default_is_deterministic():
    p1 = MockProvider()
    p2 = MockProvider()
    msgs = [Message.user("hello")]
    assert p1.complete(msgs).content == p2.complete(msgs).content


def test_mock_streaming_yields_text():
    provider = MockProvider(responses=["one two three"])
    chunks = list(provider.stream([Message.user("hi")]))
    assert "".join(chunks).strip() == "one two three"


def test_client_ask_appends_both_turns():
    client = ChatClient(MockProvider(responses=["hi back"]))
    conv = client.conversation(system="sys")
    response = client.ask("hello", conversation=conv)
    assert response.content == "hi back"
    assert [m.role.value for m in conv] == ["system", "user", "assistant"]


def test_middleware_runs_before_and_after():
    calls = []

    class Spy(Middleware):
        def before(self, messages, context):
            calls.append("before")

        def after(self, messages, response, context):
            calls.append("after")
            response.usage["spied"] = 1
            return response

    client = ChatClient(MockProvider(), middlewares=[Spy()])
    result = client.ask("x")
    assert calls == ["before", "after"]
    assert result.usage["spied"] == 1


def test_timing_middleware_adds_elapsed():
    client = ChatClient(MockProvider(), middlewares=[TimingMiddleware()])
    result = client.ask("x")
    assert "elapsed_ms" in result.usage


def test_client_rejects_invalid_provider():
    with pytest.raises(TypeError):
        ChatClient("not a provider")  # type: ignore[arg-type]
