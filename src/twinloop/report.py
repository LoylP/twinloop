"""Aggregate results for the README. Never includes questions, answers or task ids."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .store import AnswerRecord, Store, atomic_write

START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"
NOT_RUN = "Not run yet."


class ReportError(Exception):
    """The README does not have exactly one results block."""


def aggregate(store: Store) -> dict[str, Any] | None:
    """Return measured numbers, or None before the first submission."""
    submission = store.load_submission()
    if not submission:
        return None
    found = [store.load_answer(q["task_id"]) for q in store.load_questions()]
    records: list[AnswerRecord] = [r for r in found if r is not None and r.attempts]
    count = len(records)
    spend = store.load_spend()
    response = submission.get("response") or {}

    def number(key: str) -> float | None:
        value = response.get(key)
        return value if isinstance(value, int | float) and not isinstance(value, bool) else None

    return {
        "score_percent": number("score"),
        "correct": number("correct_count"),
        "questions_total": len(found),
        "questions_attempted": count,
        "total_cost_usd": round(spend.cost, 4),
        "input_tokens": spend.input_tokens,
        "cached_input_tokens": spend.cached_tokens,
        "output_tokens": spend.output_tokens,
        "average_steps": round(sum(r.steps for r in records) / count, 1) if count else None,
        "average_seconds": round(sum(r.seconds for r in records) / count, 1) if count else None,
        "second_attempts": sum(r.attempts > 1 for r in records),
        "model": submission.get("model"),
        "date": submission.get("date"),
        "commit": submission.get("commit"),
    }


def render(data: dict[str, Any] | None) -> str:
    if data is None:
        return NOT_RUN

    def show(value: Any, suffix: str = "") -> str:
        return "not reported" if value is None else f"{value}{suffix}"

    rows = [
        ("Score", show(data["score_percent"], "%")),
        ("Correct answers", show(data["correct"])),
        ("Questions attempted", f"{data['questions_attempted']} of {data['questions_total']}"),
        ("Total cost (preflight and retries included)", f"{data['total_cost_usd']:.4f} USD"),
        (
            "Tokens",
            f"{data['input_tokens']:,} in ({data['cached_input_tokens']:,} cached), "
            f"{data['output_tokens']:,} out",
        ),
        ("Average steps per question", show(data["average_steps"])),
        ("Average time per question", show(data["average_seconds"], " s")),
        ("Second attempts", show(data["second_attempts"])),
        ("Model", show(data["model"])),
        ("Date", show(data["date"])),
        ("Commit", show(data["commit"])),
    ]
    lines = ["| Measure | Value |", "| --- | --- |"]
    return "\n".join(lines + [f"| {name} | {value} |" for name, value in rows])


def write_report(store: Store, readme: Path, results_dir: Path) -> str:
    # newline="" keeps the file's own line endings, so text outside the block is untouched.
    with readme.open(encoding="utf-8", newline="") as stream:
        text = stream.read()
    if text.count(START) != 1 or text.count(END) != 1 or text.index(START) > text.index(END):
        raise ReportError(f"README must contain {START} and {END} exactly once, in that order")
    data = aggregate(store)
    block = render(data)
    before, rest = text.split(START)
    after = rest.split(END)[1]
    atomic_write(readme, f"{before}{START}\n{block}\n{END}{after}")
    if data is not None:
        store.write_json(results_dir / "latest.json", data)
    return block
