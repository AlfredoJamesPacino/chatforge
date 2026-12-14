"""Tests for core conversation and message models."""

import pytest

from chatforge.core.conversation import Conversation, estimate_tokens
from chatforge.core.message import Message, Role


def test_message_roles_and_serialization():
    msg = Message.user("hello")
    assert msg.role == Role.USER
    assert msg.to_dict() == {"role": "user", "content": "hello"}
    assert str(Role.ASSISTANT) == "assistant"


def test_message_rejects_non_string_content():
    with pytest.raises(TypeError):
        Message.user(123)  # type: ignore[arg-type]


def test_conversation_stores_system_first():
    conv = Conversation(system="be nice")
    conv.add_user("hi").add_assistant("hello")
    assert [m.role for m in conv] == [Role.SYSTEM, Role.USER, Role.ASSISTANT]
    assert len(conv) == 3


def test_round_trip_serialization():
    conv = Conversation(system="sys", metadata={"lang": "zh"})
    conv.add_user("你好").add_assistant("世界")
    restored = Conversation.from_dict(conv.to_dict())
    assert restored.id == conv.id
    assert [m.content for m in restored] == [m.content for m in conv]
    assert restored.metadata == {"lang": "zh"}


def test_trim_preserves_system_message():
    conv = Conversation(system="sys")
    for i in range(10):
        conv.add_user(f"message number {i} with some length")
    conv.trim(max_tokens=20)
    assert conv[0].role == Role.SYSTEM
    assert conv.token_count() <= 40  # trim is best-effort


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
