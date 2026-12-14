"""Tests for storage and prompt templating."""

import pytest

from chatforge import Conversation
from chatforge.prompts import PromptTemplate, TemplateError
from chatforge.storage import SQLiteStore


def test_template_format():
    t = PromptTemplate("Hello {{ name }}, welcome to {{ place }}!")
    assert t.format(name="Ana", place="Paris") == "Hello Ana, welcome to Paris!"


def test_template_missing_variable_raises():
    t = PromptTemplate("Hi {{ name }}")
    with pytest.raises(TemplateError):
        t.format()


def test_template_safe_format_keeps_unknown():
    t = PromptTemplate("Hi {{ name }} / {{ missing }}")
    assert t.safe_format(name="Ana") == "Hi Ana / {{ missing }}"


def test_sqlite_store_round_trip():
    store = SQLiteStore(":memory:")
    conv = Conversation(system="sys")
    conv.add_user("hello")
    store.save(conv)
    loaded = store.load(conv.id)
    assert loaded is not None
    assert [m.content for m in loaded] == [m.content for m in conv]


def test_sqlite_store_list_and_delete():
    store = SQLiteStore(":memory:")
    c1, c2 = Conversation(), Conversation()
    store.save(c1)
    store.save(c2)
    assert set(store.list()) == {c1.id, c2.id}
    assert store.delete(c1.id) is True
    assert store.delete(c1.id) is False
    assert store.load(c1.id) is None
