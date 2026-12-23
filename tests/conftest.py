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
