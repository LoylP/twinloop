"""Command line. Heavy imports happen inside the commands, so `--help` is quick."""

from __future__ import annotations

import argparse
import shutil
import subprocess  # noqa: S404
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from .config import ConfigError, Settings, load_settings

if TYPE_CHECKING:
    from .runner import Runner
    from .store import Store

CONFIRMATION = "submit"


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="twinloop", description="TwinLoop: a two-level agent harness."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="check the setup for less than 0.01 USD")
    run = commands.add_parser("run", help="answer questions and save them; never submits")
    run.add_argument("--limit", type=_positive, metavar="N", help="process at most N questions")
    run.add_argument("--retry-failed", action="store_true", help="redo only failed questions")
    run.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    commands.add_parser("status", help="show saved answers and totals (local only)")
    commands.add_parser("submit", help="review, confirm and submit the saved answers")
    commands.add_parser("report", help="rewrite the results block in README.md")
    return parser


def _store(settings: Settings) -> Store:
    from .store import Store

    return Store(settings.runs_dir, settings.secrets.redact)


def _runner(settings: Settings) -> Runner:
    from .api import ScoringAPI
    from .llm import LLMClient
    from .runner import Runner

    return Runner(settings, _store(settings), ScoringAPI(settings), LLMClient(settings))


def _require(missing: list[str]) -> bool:
    if missing:
        print(f"Missing in the environment or .env: {', '.join(missing)}", file=sys.stderr)
    return not missing


def cmd_doctor(settings: Settings, args: argparse.Namespace) -> int:
    from .doctor import run_doctor

    return 0 if run_doctor(_runner(settings)) else 1


def cmd_run(settings: Settings, args: argparse.Namespace) -> int:
    if not _require(settings.missing_for_run()):
        return 2
    runner = _runner(settings)
    summary = runner.run(args.limit, args.retry_failed, args.workers)
    print(
        f"done {summary.answered}, failed {summary.failed}, not run {summary.remaining}; "
        f"spent {runner.budget.spent.cost:.4f} of {settings.run_usd:.2f} USD"
    )
    if summary.stopped:
        print(f"Stopped: {summary.stopped}", file=sys.stderr)
        return 1
    return 0


def cmd_status(settings: Settings, args: argparse.Namespace) -> int:
    store = _store(settings)
    questions = store.load_questions()
    if not questions:
        print("No saved questions. Run `twinloop run` first.")
        return 0
    print(f"{'id':8}  {'category':11}  {'conf':6}  {'verdict':11}  steps  cost USD  answer")
    done = steps = 0
    for question in questions:
        record = store.load_answer(question["task_id"])
        name = question["task_id"][:8]
        if record is None:
            print(f"{name:8}  (not run)")
            continue
        done += record.status == "done"
        steps += record.steps
        answer = " ".join(record.answer.split())[:60] or f"(blank) {record.error[:50]}"
        print(
            f"{name:8}  {record.category:11}  {record.confidence:6}  {record.verdict:11}  "
            f"{record.steps:5}  {record.usage.get('cost', 0):8.4f}  {answer}"
        )
    spend = store.load_spend()
    print(
        f"total: {done} of {len(questions)} done, {steps} steps, {spend.cost:.4f} USD, "
        f"{spend.input_tokens:,} tokens in, {spend.output_tokens:,} out"
    )
    return 0


def _commit(root: Path) -> str:
    git = shutil.which("git")
    if not git:
        return "unknown"
    result = subprocess.run(  # noqa: S603
        [git, "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() or "unknown"


def cmd_submit(settings: Settings, args: argparse.Namespace) -> int:
    from .api import APIError, ScoringAPI

    if not _require(settings.missing_for_submit()):
        return 2
    store = _store(settings)
    questions = store.load_questions()
    records = {q["task_id"]: store.load_answer(q["task_id"]) for q in questions}
    answers = [
        {"task_id": task_id, "submitted_answer": record.answer if record else ""}
        for task_id, record in records.items()
    ]
    if not any(item["submitted_answer"] for item in answers):
        print("There are no saved answers to submit.", file=sys.stderr)
        return 2
    blanks = [item["task_id"][:8] for item in answers if not item["submitted_answer"]]
    unsure = [t[:8] for t, r in records.items() if r and r.answer and r.confidence == "low"]
    print(f"Username:       {settings.hf_username}")
    print(f"Code URL:       {settings.agent_code_url}")
    print(f"Answers:        {len(answers) - len(blanks)} of {len(answers)}")
    print(f"Blank:          {', '.join(blanks) or 'none'}")
    print(f"Low confidence: {', '.join(unsure) or 'none'}")
    if store.load_submission():
        print("Note: a submission was already saved and will be replaced.")
    try:
        typed = input(f"Type '{CONFIRMATION}' to send these answers: ")
    except EOFError:
        typed = ""
    if typed.strip() != CONFIRMATION:
        print("Cancelled. Nothing was sent.")
        return 1
    try:
        response = ScoringAPI(settings).submit(
            settings.hf_username, settings.agent_code_url, answers
        )
    except APIError as exc:
        print(exc, file=sys.stderr)
        return 1
    store.save_submission(
        {
            "date": datetime.now(UTC).date().isoformat(),
            "model": settings.model,
            "commit": _commit(settings.root),
            "response": response,
        }
    )
    print(f"Submitted. Score: {response.get('score', 'not reported')}")
    return 0


def cmd_report(settings: Settings, args: argparse.Namespace) -> int:
    from .report import ReportError, write_report

    try:
        print(write_report(_store(settings), settings.readme, settings.results_dir))
    except (ReportError, FileNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


COMMANDS = {
    "doctor": cmd_doctor,
    "run": cmd_run,
    "status": cmd_status,
    "submit": cmd_submit,
    "report": cmd_report,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = None
    try:
        settings = load_settings()
        return COMMANDS[args.command](settings, args)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted. Saved answers are kept; run again to resume.", file=sys.stderr)
        return 130
    except Exception as exc:
        # No traceback: it could show request headers.
        text = f"{type(exc).__name__}: {exc}"
        print(settings.secrets.redact(text) if settings else text, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
