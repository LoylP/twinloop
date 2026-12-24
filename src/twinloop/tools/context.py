"""Per-question state shared by the tools, and the wrapper that keeps them from raising."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from ..budget import QuestionBudget
from ..config import Settings
from ..llm import LLMClient
from ..safety import contamination
from ..store import Store
from .text import cap


@dataclass
class ToolContext:
    question: str
    settings: Settings
    store: Store
    budget: QuestionBudget
    llm: LLMClient
    attachment: Path | None = None
    trace: Callable[..., None] = lambda event, **data: None
    # Proxies are ignored on purpose: the address check must see the real peer.
    http: httpx.Client = field(default_factory=lambda: httpx.Client(trust_env=False))

    def run(self, name: str, arguments: dict[str, Any], action: Callable[[], Any]) -> Any:
        """Run a tool body. Errors become readable text; strings are capped and traced."""
        if self.budget.seconds_left <= 0:
            return "Error: the time limit was reached. Give your final answer now."
        try:
            result = action()
        except Exception as exc:
            detail = self.settings.secrets.redact(str(exc))[:300]
            result = f"Error in {name}: {type(exc).__name__}: {detail}"
        if isinstance(result, str):
            result = cap(self.settings.secrets.redact(result))
        shown = result if isinstance(result, str) else f"<{type(result).__name__}>"
        self.trace("tool", name=name, arguments=arguments, output=shown)
        return result

    def timeout(self, limit: float) -> float:
        return max(1.0, min(limit, self.budget.seconds_left))

    def cached(self, kind: str, key: str, make: Callable[[], Any]) -> Any:
        """Disk cache for JSON-serialisable results. Failures are never cached."""
        digest = hashlib.sha256(key.encode()).hexdigest()
        path = self.store.cache / kind / f"{digest}.json"
        value = self.store.read_json(path)
        if value is None:
            value = json.loads(json.dumps(make()))
            self.store.write_json(path, value)
        return value

    def dropped(self, url: str, title: str, text: str) -> bool:
        """Apply the contamination filter and log what it removes."""
        reason = contamination(url, title, text, self.question)
        if reason:
            self.trace("dropped_url", url=url, reason=reason)
        return reason is not None
