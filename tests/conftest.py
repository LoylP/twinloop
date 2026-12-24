"""Shared fakes. The autouse fixture makes any real network connection fail loudly."""

from __future__ import annotations

import json
import socket
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from twinloop.config import Secrets, Settings

API_KEY = "sk-or-test-secret-value"
HF_TOKEN = "hf_test_secret_value"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("tests must not use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    for name in ("OPENROUTER_API_KEY", "HF_TOKEN", "HF_USERNAME", "AGENT_CODE_URL"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        secrets=Secrets(API_KEY, HF_TOKEN),
        hf_username="tester",
        agent_code_url="https://example.com/code",
        root=tmp_path,
    )


def reply(text: str, cost: float = 0.001, **usage: Any) -> dict[str, Any]:
    return {
        "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": cost, **usage},
    }


class FakeModel:
    """Scripted chat-completions endpoint. Items: str, dict, int status, exception, callable."""

    def __init__(self, *script: Any) -> None:
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []
        self.headers: list[httpx.Headers] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        self.headers.append(request.headers)
        assert self.script, "the fake model ran out of scripted replies"
        item = self.script.pop(0)
        if isinstance(item, Callable):
            item = item(body)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, int):
            return httpx.Response(item, json={"error": {"code": item, "message": "scripted"}})
        return httpx.Response(200, json=reply(item) if isinstance(item, str) else item)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))


QUESTION = (
    "In the invented town of Marlow Creek, how many blue lanterns were hung on the old "
    "clock tower during the harvest parade of 1931 according to the town ledger?"
)


@pytest.fixture
def public_dns(monkeypatch):
    """Every host resolves to a public address unless listed in the returned dict."""
    table: dict[str, str] = {}

    def resolve(host, port, *args, **kwargs):
        return [(2, 1, 6, "", (table.get(host, "93.184.216.34"), port))]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    return table


@pytest.fixture
def make_ctx(settings):
    """Build a ToolContext with a fake web, a fake model and a recorded trace."""
    from twinloop.budget import QuestionBudget, RunBudget
    from twinloop.llm import LLMClient
    from twinloop.store import Store
    from twinloop.tools import ToolContext

    def build(web=None, model=(), attachment=None, question=QUESTION, seconds=480):
        def refuse(request):
            raise AssertionError(f"unexpected request to {request.url}")

        fake = FakeModel(*model)
        ctx = ToolContext(
            question=question,
            settings=settings,
            store=Store(settings.runs_dir, settings.secrets.redact),
            budget=QuestionBudget(RunBudget(1.5), 0.08, seconds),
            llm=LLMClient(settings, fake.client(), lambda _: None),
            attachment=attachment,
            http=httpx.Client(transport=httpx.MockTransport(web or refuse)),
        )
        ctx.events = []
        ctx.trace = lambda event, **data: ctx.events.append({"event": event, **data})
        ctx.fake = fake
        return ctx

    return build
