"""Preflight: each check prints pass or fail. Model spending is capped at 0.01 USD."""

from __future__ import annotations

import base64
import io
from collections.abc import Callable

from PIL import Image
from smolagents.utils import parse_code_blobs

from .attachments import fetch_attachment
from .budget import QuestionBudget, RunBudget
from .llm import Completion
from .runner import Runner
from .tools import ToolContext
from .tools.files import load_whisper
from .tools.web import search

DOCTOR_USD = 0.01


class CheckFailed(Exception):
    """A check did not pass; the message is shown to the user."""


def run_doctor(
    runner: Runner,
    say: Callable[[str], None] = print,
    whisper: Callable[[], object] = load_whisper,
) -> bool:
    settings, store = runner.settings, runner.store
    allowance = min(DOCTOR_USD, runner.budget.available)
    budget = QuestionBudget(RunBudget(allowance), allowance, 600)
    completions: list[Completion] = []

    def environment() -> str:
        missing = settings.missing_for_run()
        if missing:
            raise CheckFailed(f"missing: {', '.join(missing)}")
        later = settings.missing_for_submit()
        return f"ok (still needed for submit: {', '.join(later)})" if later else "ok"

    def questions() -> str:
        found = runner.api.questions()
        if not found:
            raise CheckFailed("the list is empty")
        if not store.load_questions():
            store.save_questions(found)
        return f"{len(found)} questions"

    def attachment() -> str:
        item = next((q for q in store.load_questions() if q["file_name"]), None)
        if item is None:
            raise CheckFailed("no question with an attachment is known")
        path = fetch_attachment(item, settings, store, runner.api, runner.download)
        return f"{path.stat().st_size} bytes" if path else "none"

    def web() -> str:
        context = ToolContext("", settings, store, budget, runner.llm, http=runner.web)
        result = search(context, "Python programming language")
        if result.startswith("Search failed"):
            raise CheckFailed(result)
        return "ok"

    def ask(content: object) -> str:
        if not settings.secrets.openrouter_api_key:
            raise CheckFailed("OPENROUTER_API_KEY is not set")
        messages = [{"role": "user", "content": content}]
        completion = runner.llm.complete(messages, budget, effort="low", max_tokens=1_500)
        completions.append(completion)
        return completion.text

    def model() -> str:
        text = ask("Reply with exactly this and nothing else:\n<code>\nprint(2 + 2)\n</code>")
        try:
            code = parse_code_blobs(text, ("<code>", "</code>"))
        except ValueError:
            code = ""
        if "print" not in code:
            raise CheckFailed("the reply had no usable code block")
        return "ok"

    def image() -> str:
        buffer = io.BytesIO()
        Image.new("RGB", (64, 64), (255, 0, 0)).save(buffer, "PNG")
        url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        text = ask(
            [
                {"type": "text", "text": "Which colour fills this image? Answer in one word."},
                {"type": "image_url", "image_url": {"url": url}},
            ]
        )
        if "red" not in text.lower():
            raise CheckFailed("the model did not recognise a plain red image")
        return "ok"

    def cost() -> str:
        if not completions or not all(item.cost_reported for item in completions):
            raise CheckFailed("no `usage.cost` in the model responses")
        return f"{budget.used.cost:.6f} USD"

    def speech() -> str:
        whisper()
        return "ok"

    checks: list[tuple[str, Callable[[], str]]] = [
        ("environment variables", environment),
        ("questions API", questions),
        ("attachment download", attachment),
        ("web search", web),
        ("model with code block", model),
        ("model with image", image),
        ("usage cost", cost),
        ("Whisper model (first use downloads it)", speech),
    ]
    passed = True
    try:
        for name, check in checks:
            try:
                line = f"pass  {name}: {check()}"
            except Exception as exc:
                passed = False
                detail = (
                    str(exc) if isinstance(exc, CheckFailed) else f"{type(exc).__name__}: {exc}"
                )
                line = f"FAIL  {name}: {detail}"
            say(settings.secrets.redact(line)[:400])
    finally:
        runner.budget.settle(0.0, budget.used)  # preflight counts towards the run limit
    return passed
