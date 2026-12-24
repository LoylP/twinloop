"""Minimal OpenRouter client: one retry layer, cost accounting and the smolagents adapter."""

from __future__ import annotations

import json
import queue
import random
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from smolagents.models import ChatMessage, MessageRole, Model
from smolagents.monitoring import TokenUsage

from .budget import LimitReached, QuestionBudget, Usage
from .config import Settings

Effort = Literal["low", "high"]

MAX_ATTEMPTS = 5
CALL_TIMEOUT = 180.0
FINAL_CALL_TIMEOUT = 90.0
FINAL_TOTAL = 120.0  # all attempts at a forced final answer together
IMAGE_TOKENS = 4_000
FATAL = {
    401: "OpenRouter rejected the API key (401). Check OPENROUTER_API_KEY.",
    402: "OpenRouter reports insufficient credit (402). Add credit, then run again to resume.",
    404: "OpenRouter cannot serve this model (404). Check the model name and provider settings.",
}


class FatalModelError(Exception):
    """The whole run must stop: retrying or moving on cannot help."""


class ModelError(Exception):
    """This call failed for good, but other questions may still work."""


@dataclass(frozen=True)
class Completion:
    text: str
    usage: Usage
    cost_reported: bool = False
    tool_calls: tuple[tuple[str, dict[str, Any]], ...] = ()
    detail: str = ""  # why the reply ended and what else it contained, for the trace


def estimate_input_tokens(messages: list[dict[str, Any]]) -> int:
    """Upper-leaning estimate: three characters per token plus a flat price per image."""
    tokens = 0
    for message in messages:
        content = message.get("content") or ""
        if isinstance(content, str):
            tokens += len(content.encode()) // 3 + 8
            continue
        for part in content:
            is_text = part.get("type") == "text"
            tokens += len(part["text"].encode()) // 3 + 8 if is_text else IMAGE_TOKENS
    return tokens


class LLMClient:
    def __init__(
        self,
        settings: Settings,
        http: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self._http = http or httpx.Client()
        self._sleep = sleep

    def complete(
        self,
        messages: list[dict[str, Any]],
        budget: QuestionBudget,
        *,
        effort: Effort,
        max_tokens: int,
        stop: list[str] | None = None,
        json_output: bool = False,
        final: bool = False,
    ) -> Completion:
        payload: dict[str, Any] = {
            "model": self.settings.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "reasoning": {"effort": effort},
        }
        if stop:
            payload["stop"] = stop
        if json_output:
            payload["response_format"] = {"type": "json_object"}
        reserve = (
            estimate_input_tokens(messages) * self.settings.reserve_input_per_million
            + max_tokens * self.settings.reserve_output_per_million
        ) / 1e6

        started = time.monotonic()
        for attempt in range(1, MAX_ATTEMPTS + 1):
            budget.reserve(reserve, final=final)
            usage = Usage()
            called, problem, result = time.monotonic(), "raised", None
            try:
                result, usage, problem, wait = self._attempt(payload, budget, reserve, final)
            finally:
                budget.settle(reserve, usage)
                budget.trace(
                    "model_call",
                    effort=payload["reasoning"]["effort"],
                    seconds=round(time.monotonic() - called, 1),
                    problem=problem,
                    output_tokens=usage.output_tokens,
                    cost=usage.cost,
                    detail=result.detail if result else "",
                )
            if result is not None:
                return result
            if attempt == MAX_ATTEMPTS:
                break
            if problem == "ReadTimeout":
                # The same long deliberation would only time out again.
                payload["reasoning"] = {"effort": "low"}
            delay = max(wait, min(30.0, 2.0 ** (attempt - 1)) * random.uniform(0.75, 1.5))  # noqa: S311
            if not final and delay >= budget.seconds_left:
                raise LimitReached("time")
            if final and time.monotonic() - started + delay >= FINAL_TOTAL:
                break
            self._sleep(delay)
        raise ModelError(f"model call failed after {attempt} attempts: {problem}")

    def _attempt(
        self, payload: dict[str, Any], budget: QuestionBudget, reserve: float, final: bool
    ) -> tuple[Completion | None, Usage, str, float]:
        """Return (completion or None, usage to charge, problem, seconds to wait)."""
        limit = FINAL_CALL_TIMEOUT if final else min(CALL_TIMEOUT, max(5.0, budget.seconds_left))
        try:
            response, content = self._post(payload, limit)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
            return None, Usage(), type(exc).__name__, 0.0
        except httpx.RequestError as exc:
            # The provider may still bill a request it received, so assume the worst.
            return None, Usage(calls=1, cost=reserve), type(exc).__name__, 0.0

        try:
            body = json.loads(content)
        except (json.JSONDecodeError, UnicodeDecodeError):
            body = {}
        if not isinstance(body, dict):
            body = {}
        usage = self._usage(body, reserve)
        choices = body.get("choices") or [{}]
        error = body.get("error") or choices[0].get("error")
        code = response.status_code
        if code == 200 and error:
            code = _error_code(error)
        if code in FATAL:
            raise FatalModelError(FATAL[code])
        if code == 429 or code == 408 or code >= 500:
            return None, usage, f"HTTP {code}", _retry_after(response)
        if code != 200:
            message = error.get("message", "") if isinstance(error, dict) else ""
            raise ModelError(
                self.settings.secrets.redact(f"model API returned HTTP {code}: {message[:300]}")
            )
        if not body.get("choices"):
            return None, usage, "response without choices", 0.0
        choice = choices[0]
        text = (choice.get("message") or {}).get("content") or ""
        reported = isinstance((body.get("usage") or {}).get("cost"), int | float)
        message = choice.get("message") or {}
        calls = _native_calls(message.get("tool_calls"))
        detail = (
            f"finish={choice.get('finish_reason')} content={len(text)} "
            f"reasoning={len(str(message.get('reasoning') or ''))} tool_calls={len(calls)}"
        )
        return Completion(text, usage, reported, calls, detail), usage, "", 0.0

    def _post(self, payload: dict[str, Any], limit: float) -> tuple[httpx.Response, bytes]:
        """POST with a hard limit on total time.

        The provider sends keep-alive bytes while the model thinks, which reset every timeout
        inside the HTTP library. So the request runs in a helper thread and the caller stops
        waiting at the deadline, whatever the connection is doing.
        """
        deadline = time.monotonic() + limit
        outcome: queue.SimpleQueue[Any] = queue.SimpleQueue()

        def send() -> None:
            try:
                content = bytearray()
                with self._http.stream(
                    "POST",
                    f"{self.settings.model_base_url}/chat/completions",
                    json=payload,
                    headers={"Authorization": f"Bearer {self.settings.secrets.openrouter_api_key}"},
                    timeout=httpx.Timeout(limit, connect=15.0),
                ) as response:
                    for chunk in response.iter_bytes():
                        content += chunk
                        if time.monotonic() > deadline:  # lets an abandoned request end
                            return
                outcome.put((response, bytes(content)))
            except BaseException as exc:  # handed to the caller, which re-raises it
                outcome.put(exc)

        threading.Thread(target=send, daemon=True, name="model-call").start()
        try:
            result = outcome.get(timeout=limit)
        except queue.Empty:
            raise httpx.ReadTimeout("total time limit") from None
        if isinstance(result, BaseException):
            raise result
        return result

    @staticmethod
    def _usage(body: dict[str, Any], reserve: float) -> Usage:
        raw = body.get("usage")
        if not isinstance(raw, dict):
            # A completion without usage is charged at the reserved price, an error is not.
            return Usage(calls=1, cost=reserve) if body.get("choices") else Usage()
        cost = raw.get("cost")
        return Usage(
            calls=1,
            input_tokens=int(raw.get("prompt_tokens") or 0),
            output_tokens=int(raw.get("completion_tokens") or 0),
            cached_tokens=int((raw.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
            cost=float(cost) if isinstance(cost, int | float) else reserve,
        )


def _error_code(error: Any) -> int:
    try:
        return int(error["code"])
    except (KeyError, TypeError, ValueError):
        return 502


def _retry_after(response: httpx.Response) -> float:
    try:
        return min(60.0, max(0.0, float(response.headers.get("retry-after", 0))))
    except ValueError:
        return 0.0


# --- Native tool calls ------------------------------------------------------------------
# The agent asks for Python code, but the model sometimes answers in its own tool-call syntax.
# The provider either moves such a call out of the text, which then looks empty, or leaves the
# raw markup in it. Both are turned into the code block the agent expects.

_MARK = r"[｜|]+\s*DSML\s*[｜|]+\s*"
_INVOKE = re.compile(
    rf'<{_MARK}invoke\s+name="([^"]+)"\s*>(.*?)(?=</{_MARK}invoke|<{_MARK}invoke|</{_MARK}\w*calls|\Z)',
    re.DOTALL,
)
_PARAMETER = re.compile(
    rf'<{_MARK}parameter\s+name="([^"]+)"([^>]*)>(.*?)(?=</{_MARK}parameter|\Z)', re.DOTALL
)


def _native_calls(raw: Any) -> tuple[tuple[str, dict[str, Any]], ...]:
    calls = []
    for item in raw if isinstance(raw, list) else []:
        function = item.get("function") if isinstance(item, dict) else None
        if not isinstance(function, dict) or not function.get("name"):
            continue
        arguments = function.get("arguments") or {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {"code": arguments}
        if isinstance(arguments, dict):
            calls.append((str(function["name"]), arguments))
    return tuple(calls)


def _markup_calls(text: str) -> tuple[tuple[str, dict[str, Any]], ...]:
    calls = []
    for name, body in _INVOKE.findall(text):
        arguments: dict[str, Any] = {}
        for key, attributes, value in _PARAMETER.findall(body):
            arguments[key] = value
            if 'string="false"' in attributes:
                try:
                    arguments[key] = json.loads(value)
                except json.JSONDecodeError:
                    pass
        if not arguments:
            arguments = {"code": re.sub(r"\s*</code>\s*$", "", body)}
        calls.append((name, arguments))
    return tuple(calls)


def as_code(completion: Completion, tools: frozenset[str]) -> str:
    """Return the reply with any native tool calls rewritten as one code block."""
    text = completion.text
    calls = completion.tool_calls or _markup_calls(text)
    if not calls:
        return text
    lines = []
    for name, arguments in calls:
        if name == "final_answer":
            data = arguments.get("answer") if set(arguments) == {"answer"} else arguments
            lines.append(f"final_answer({data!r})")
        elif name in tools:
            passed = ", ".join(f"{key}={value!r}" for key, value in arguments.items())
            lines.append(f"print({name}({passed}))")
        elif isinstance(code := arguments.get("code") or next(iter(arguments.values()), ""), str):
            lines.append(code.strip())  # an invented "python" or "code" tool
    thought = re.split(rf"<{_MARK}", text)[0].strip()
    code = "\n".join(lines)
    return f"{thought}\n\n<code>\n{code}\n</code>".strip()


class SolverModel(Model):
    """Lets a smolagents agent talk through :class:`LLMClient` and one question's budget."""

    def __init__(
        self, client: LLMClient, budget: QuestionBudget, tools: frozenset[str] = frozenset()
    ) -> None:
        super().__init__(model_id=client.settings.model)
        self.tools = tools
        self.client = client
        self.budget = budget

    def generate(
        self,
        messages: list[ChatMessage],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list[Any] | None = None,
        *,
        final: bool = False,
        **kwargs: Any,
    ) -> ChatMessage:
        prepared = self._prepare_completion_kwargs(
            messages=messages, stop_sequences=stop_sequences, convert_images_to_image_urls=True
        )
        settings = self.client.settings
        completion = self.client.complete(
            [
                {**m, "role": str(getattr(m["role"], "value", m["role"]))}
                for m in prepared["messages"]
            ],
            self.budget,
            effort="low" if final else "high",
            max_tokens=settings.final_max_tokens if final else settings.solver_max_tokens,
            stop=prepared.get("stop"),
            final=final,
        )
        text = completion.text
        if not final:
            # An empty reply must become a parsing error that the agent can react to.
            text = as_code(completion, self.tools) or "(the reply had no content)"
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content=text,
            token_usage=TokenUsage(
                input_tokens=completion.usage.input_tokens,
                output_tokens=completion.usage.output_tokens,
            ),
        )
