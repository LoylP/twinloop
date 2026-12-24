"""The outer loop: run questions, check each answer, retry once, save after each one."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import httpx
from huggingface_hub import hf_hub_download

from .answer import Answer, content_key, format_flags, normalise
from .api import ScoringAPI
from .attachments import AttachmentError, fetch_attachment
from .budget import QuestionBudget, RunBudget
from .config import Settings
from .llm import FatalModelError, LLMClient
from .prompts import retry_task, solver_task
from .router import route
from .solver import Attempt, solve
from .store import AnswerRecord, Store
from .tools import ToolContext
from .tools.files import generic_name
from .verifier import verify

MAX_WORKERS = 3
MIN_RETRY_SECONDS = 30.0


@dataclass(frozen=True)
class RunSummary:
    answered: int
    failed: int
    remaining: int
    stopped: str = ""


def choose(first: Answer, second: Answer) -> Answer:
    """Keep the second attempt unless it is clearly worse than the first."""
    if not second.text and first.text:
        return first
    if content_key(first.text) == content_key(second.text):
        return second
    if second.confidence == "low" and first.confidence != "low" and first.text:
        return first
    return second


class Runner:
    def __init__(
        self,
        settings: Settings,
        store: Store,
        api: ScoringAPI,
        llm: LLMClient,
        *,
        web: httpx.Client | None = None,
        download: Callable[..., Any] = hf_hub_download,
        say: Callable[[str], None] = print,
    ) -> None:
        self.settings = settings
        self.store = store
        self.api = api
        self.llm = llm
        self.web = web or httpx.Client(trust_env=False)
        self.download = download
        self.say = say
        self.budget = RunBudget(settings.run_usd, store.load_spend(), store.save_spend)
        self._stop = threading.Event()
        self._reason = ""

    # Run --------------------------------------------------------------------------------

    def questions(self) -> list[dict[str, Any]]:
        """Use the saved list when there is one, so a resumed run sees the same questions."""
        saved = self.store.load_questions()
        if not saved:
            saved = self.api.questions()
            self.store.save_questions(saved)
        return saved

    def run(
        self, limit: int | None = None, retry_failed: bool = False, workers: int = 1
    ) -> RunSummary:
        questions = self.questions()
        pending = []
        for question in questions:
            record = self.store.load_answer(question["task_id"])
            if (record is not None and record.status == "failed") if retry_failed else not record:
                pending.append(question)
        pending = pending[:limit]
        if workers <= 1:
            for question in pending:
                self._guarded(question)
        else:
            with ThreadPoolExecutor(min(workers, MAX_WORKERS)) as pool:
                try:
                    list(pool.map(self._guarded, pending))
                except BaseException:
                    self._stop.set()
                    raise
        records = [self.store.load_answer(q["task_id"]) for q in questions]
        done = sum(1 for record in records if record and record.status == "done")
        failed = sum(1 for record in records if record and record.status == "failed")
        return RunSummary(done, failed, len(questions) - done - failed, self._reason)

    def _halt(self, reason: str) -> None:
        self._reason = self._reason or reason
        self._stop.set()

    def _guarded(self, question: dict[str, Any]) -> None:
        """Process one question. Only a fatal API error or an empty budget stops the run."""
        if self._stop.is_set():
            return
        if self.budget.available < 2 * self.settings.final_hold_usd:
            self._halt(f"run budget of {self.settings.run_usd:.2f} USD is used up")
            return
        name = question["task_id"][:8]
        self.say(f"{name}  started")
        job = _Question(self, question)
        try:
            job.process()
        except FatalModelError as exc:
            self._halt(str(exc))
            if not job.best.text:
                return  # nothing worth keeping; the question stays pending
        except Exception as exc:
            job.error = self.settings.secrets.redact(f"{type(exc).__name__}: {exc}")[:500]
            job.failed = True
            job.trace("crash", error=job.error)
        record = job.record()
        previous = self.store.load_answer(question["task_id"])
        if previous and previous.answer and not record.answer:
            self.say(f"{name}  no new answer; the earlier one is kept")
            return
        self.store.save_answer(record)
        self.say(
            f"{name}  {record.status}  {record.category}  steps={record.steps}  "
            f"cost={record.usage['cost']:.4f}  time={record.seconds:.0f}s"
        )


class _Question:
    """State of one question, kept outside `process` so a crash cannot lose the best answer."""

    def __init__(self, runner: Runner, question: dict[str, Any]) -> None:
        settings = runner.settings
        self.runner = runner
        self.question = question
        self.route = route(question["question"], question["file_name"])
        self.trace = runner.store.tracer(question["task_id"])
        self.budget = QuestionBudget(
            runner.budget, settings.question_usd, settings.question_seconds, settings.final_hold_usd
        )
        self.budget.trace = self.trace
        self.best = Answer()
        self.flags: list[str] = []
        self.verdict = ""
        self.attempts = 0
        self.steps = 0
        self.forced = False
        self.failed = False
        self.error = ""

    def process(self) -> None:
        runner, text = self.runner, self.question["question"]
        self.trace("start", category=self.route.category)
        path = None
        try:
            path = fetch_attachment(
                self.question, runner.settings, runner.store, runner.api, runner.download
            )
        except AttachmentError as exc:
            # Still try: the question may be answerable. `--retry-failed` can redo it later.
            self.failed, self.error = True, str(exc)
        context = ToolContext(
            question=text,
            settings=runner.settings,
            store=runner.store,
            budget=self.budget,
            llm=runner.llm,
            attachment=path,
            trace=self.trace,
            http=runner.web,
        )
        task = solver_task(text, generic_name(self.question["file_name"]), missing=path is None)

        self.best = self._attempt(task, context)
        first = self.best
        self.flags = format_flags(first.text)
        check = verify(text, first, self.flags, runner.llm, self.budget)
        self.verdict = check.status
        self.trace("verdict", status=check.status, reason=check.reason, answer=check.answer)
        first = Answer(check.answer, first.evidence, first.confidence)
        self.best = first
        if not check.revise or not self._can_retry():
            return
        try:
            second = self._attempt(
                retry_task(task, first.text, first.evidence, check.reason), context
            )
        except FatalModelError:
            raise
        except Exception as exc:
            self.trace("retry_failed", error=f"{type(exc).__name__}: {exc}")
            return
        self.best = choose(first, second)
        self.flags = format_flags(self.best.text)

    def _can_retry(self) -> bool:
        return (
            self.budget.seconds_left > MIN_RETRY_SECONDS
            and self.budget.usd_left > 2 * self.budget.final_hold
        )

    def _attempt(self, task: str, context: ToolContext) -> Answer:
        self.attempts += 1
        result: Attempt = solve(task, self.route, context)
        self.steps += result.steps
        self.forced = self.forced or result.forced
        answer = result.answer
        clean = normalise(answer.text, self.question["question"])
        return Answer(clean, answer.evidence, answer.confidence)

    def record(self) -> AnswerRecord:
        failed = self.failed or not self.best.text
        return AnswerRecord(
            task_id=self.question["task_id"],
            status="failed" if failed else "done",
            category=self.route.category,
            answer=self.best.text,
            confidence=self.best.confidence,
            evidence=self.best.evidence,
            flags=self.flags,
            verdict=self.verdict,
            attempts=self.attempts,
            steps=self.steps,
            forced=self.forced,
            seconds=round(self.budget.elapsed, 1),
            usage=self.budget.used.as_dict(),
            error=self.error or ("no answer" if failed else ""),
        )
