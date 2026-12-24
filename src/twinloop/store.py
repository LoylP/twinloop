"""Local persistence. Every write is atomic and redacted; everything lives under `runs/`."""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .budget import Usage


@dataclass
class AnswerRecord:
    task_id: str
    status: str  # "done" or "failed"
    category: str = ""
    answer: str = ""
    confidence: str = "low"
    evidence: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    verdict: str = ""
    attempts: int = 0
    steps: int = 0
    forced: bool = False
    seconds: float = 0.0
    usage: dict[str, float] = field(default_factory=dict)
    error: str = ""


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def safe_id(task_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", task_id):
        raise ValueError("unsafe task id")
    return task_id


class Store:
    def __init__(self, root: Path, redact: Callable[[str], str] = lambda text: text) -> None:
        self.root = root
        self.attachments = root / "attachments"
        self.cache = root / "cache"
        self._redact = redact
        self._lock = threading.Lock()

    def write_json(self, path: Path, data: Any) -> None:
        text = json.dumps(data, ensure_ascii=False, indent=2, default=str)
        atomic_write(path, self._redact(text) + "\n")

    @staticmethod
    def read_json(path: Path) -> Any | None:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    # Questions
    def save_questions(self, questions: list[dict[str, Any]]) -> None:
        self.write_json(self.root / "questions.json", questions)

    def load_questions(self) -> list[dict[str, Any]]:
        return self.read_json(self.root / "questions.json") or []

    # Answers
    def _answer_path(self, task_id: str) -> Path:
        return self.root / "answers" / f"{safe_id(task_id)}.json"

    def save_answer(self, record: AnswerRecord) -> None:
        self.write_json(self._answer_path(record.task_id), asdict(record))

    def load_answer(self, task_id: str) -> AnswerRecord | None:
        data = self.read_json(self._answer_path(task_id))
        if not isinstance(data, dict):
            return None
        known = {item.name for item in fields(AnswerRecord)}
        return AnswerRecord(**{key: value for key, value in data.items() if key in known})

    # Spending
    def save_spend(self, usage: Usage) -> None:
        self.write_json(self.root / "spend.json", usage.as_dict())

    def load_spend(self) -> Usage:
        path = self.root / "spend.json"
        if not path.exists():
            return Usage()
        data = self.read_json(path)
        if not isinstance(data, dict):
            raise ValueError(f"{path} is unreadable; fix it before spending more money")
        return Usage(**data)

    # Submission
    def save_submission(self, data: dict[str, Any]) -> None:
        self.write_json(self.root / "submission.json", data)

    def load_submission(self) -> dict[str, Any] | None:
        return self.read_json(self.root / "submission.json")

    # Traces
    def tracer(self, task_id: str) -> Callable[..., None]:
        path = self.root / "traces" / f"{safe_id(task_id)}.jsonl"

        def trace(event: str, **data: Any) -> None:
            entry = {"time": datetime.now(UTC).isoformat(timespec="seconds"), "event": event}
            line = self._redact(json.dumps(entry | data, ensure_ascii=False, default=str))
            with self._lock:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as stream:
                    stream.write(line + "\n")

        return trace
