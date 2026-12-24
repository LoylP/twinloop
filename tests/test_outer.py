"""runner and command line: full path, resume, limits, fatal errors, submit and report."""

import json
from dataclasses import replace

import httpx
import pytest

from twinloop import cli, doctor
from twinloop.answer import Answer
from twinloop.api import ScoringAPI
from twinloop.budget import Usage
from twinloop.llm import LLMClient
from twinloop.report import END, START, ReportError, write_report
from twinloop.runner import Runner, choose
from twinloop.store import AnswerRecord, Store

from .conftest import API_KEY, HF_TOKEN, FakeModel, reply
from .test_inner import code, final, verdict

README = f"# Title\r\nkeep me\n{START}\nold\n{END}\ntail without newline"


def question(number, file_name=""):
    text = f"Synthetic question number {number}?"
    return {"task_id": f"task-{number}", "question": text, "Level": "1", "file_name": file_name}


class Harness:
    def __init__(self, settings, script, count=1, questions=None):
        self.settings = settings
        self.questions = questions or [question(n) for n in range(count)]
        self.fake = FakeModel(*script)
        self.store = Store(settings.runs_dir, settings.secrets.redact)
        self.lines = []
        self.calls = []

    def handler(self, request):
        self.calls.append(request.url.path)
        if request.url.path == "/questions":
            return httpx.Response(200, json=self.questions)
        return httpx.Response(404)

    def runner(self, *script):
        if script:
            self.fake = FakeModel(*script)
        http = httpx.Client(transport=httpx.MockTransport(self.handler))

        def download(**kwargs):
            raise OSError("gated")

        return Runner(
            self.settings,
            self.store,
            ScoringAPI(self.settings, http, lambda _: None),
            LLMClient(self.settings, self.fake.client(), lambda _: None),
            web=http,
            download=download,
            say=self.lines.append,
        )

    def answer(self, number=0):
        return self.store.load_answer(f"task-{number}")


@pytest.fixture
def harness(settings):
    return lambda *script, **kwargs: Harness(settings, script, **kwargs)


# Runner ---------------------------------------------------------------------------------


def test_question_to_saved_answer(harness):
    h = harness(code("print(6 * 7)"), final("42."), verdict("pass", "42"))
    summary = h.runner().run()
    record = h.answer()
    assert (summary.answered, summary.failed, summary.remaining) == (1, 0, 0)
    assert (record.answer, record.status, record.verdict) == ("42", "done", "pass")
    assert (record.steps, record.attempts, record.category) == (2, 1, "text_only")
    assert record.usage["cost"] == pytest.approx(0.003)
    assert h.store.load_spend().cost == pytest.approx(0.003)
    trace = (h.settings.runs_dir / "traces/task-0.jsonl").read_text()
    events = [json.loads(line)["event"] for line in trace.splitlines()]
    assert events.count("model_call") == 3
    events = [event for event in events if event != "model_call"]
    assert events == ["start", "step", "step", "attempt", "verdict"]


def test_one_revise_cycle_with_a_fresh_context(harness):
    h = harness(
        code("print('old trace')"),
        final("41", evidence=["old fact"]),
        verdict("revise", "41", "Off by one."),
        final("42"),
    )
    h.runner().run()
    record = h.answer()
    assert (record.answer, record.attempts, record.verdict, record.steps) == ("42", 2, "revise", 3)
    second = json.dumps(h.fake.requests[3]["messages"])
    assert "Off by one." in second and "old fact" in second and "41" in second
    assert "old trace" not in second
    assert len(h.fake.requests) == 4  # no second verifier call


def test_failed_second_attempt_keeps_the_first(harness):
    h = harness(final("41"), verdict("revise", "41"), 400)
    h.runner().run()
    assert (h.answer().answer, h.answer().status) == ("41", "done")


@pytest.mark.parametrize(
    ("first", "second", "kept"),
    [
        (("a", "high"), ("b", "medium"), "b"),
        (("a", "high"), ("b", "low"), "a"),
        (("a", "low"), ("b", "low"), "b"),
        (("a", "low"), ("", "high"), "a"),
        (("", "low"), ("b", "low"), "b"),
        (("a", "high"), ("A", "low"), "A"),
    ],
)
def test_choose(first, second, kept):
    left, right = (Answer(text, [], level) for text, level in (first, second))
    assert choose(left, right).text == kept


def test_resume_skips_finished_and_retry_failed_redoes_only_failed(harness):
    good = [final("1"), verdict("pass", "1")]
    h = harness(*good, 400, *good, count=3)
    summary = h.runner().run()
    assert (summary.answered, summary.failed) == (2, 1)
    assert h.answer(1).status == "failed" and "400" in h.answer(1).error

    runner = h.runner()  # nothing pending: a plain run makes no model call
    h.fake.script.clear()
    assert runner.run().answered == 2 and h.fake.requests != []
    assert h.runner(final("2"), verdict("pass", "2")).run(retry_failed=True).answered == 3
    assert h.answer(1).answer == "2"
    assert h.calls.count("/questions") == 1


def test_resume_after_interruption(harness):
    def interrupt(body):
        raise KeyboardInterrupt

    h = harness(final("1"), verdict("pass", "1"), interrupt, count=2)
    with pytest.raises(KeyboardInterrupt):
        h.runner().run()
    assert h.answer(0).answer == "1" and h.answer(1) is None
    h.runner(final("2"), verdict("pass", "2")).run()
    assert h.answer(1).answer == "2"
    assert h.store.load_spend().cost == pytest.approx(0.004)


def test_a_crash_does_not_stop_the_run(harness, monkeypatch):
    from twinloop import runner as module

    real = module.solve

    def crash(task, route, context):
        if "number 0" in task:
            raise RuntimeError(f"boom {API_KEY}")
        return real(task, route, context)

    monkeypatch.setattr(module, "solve", crash)
    h = harness(final("1"), verdict("pass", "1"), count=2)
    summary = h.runner().run()
    assert (summary.answered, summary.failed) == (1, 1)
    assert h.answer(0).error == "RuntimeError: boom [redacted]"


def test_402_stops_the_run_and_keeps_answers(harness):
    h = harness(final("1"), verdict("pass", "1"), 402, count=3)
    summary = h.runner().run()
    assert "402" in summary.stopped and (summary.answered, summary.remaining) == (1, 2)
    assert h.answer(0).answer == "1" and h.answer(1) is None
    assert len(h.fake.requests) == 3


def test_402_in_the_verifier_does_not_lose_the_answer(harness):
    h = harness(final("1"), 402, count=2)
    summary = h.runner().run()
    assert "402" in summary.stopped
    assert (h.answer(0).answer, h.answer(0).status) == ("1", "done")


def test_limits_lead_to_a_forced_answer(harness):
    h = harness(code("print(1)"), '{"answer": "7", "confidence": "low"}', verdict("pass", "7"))
    h.settings = replace(h.settings, max_steps=1)
    h.runner().run()
    assert (h.answer().answer, h.answer().forced) == ("7", True)


def test_run_budget_stops_new_questions_and_counts_earlier_sessions(harness):
    h = harness(count=2)
    h.store.save_spend(Usage(cost=1.49))
    summary = h.runner().run()
    assert "budget" in summary.stopped and summary.remaining == 2
    assert h.fake.requests == []


def test_spending_never_passes_the_run_limit(harness):
    def expensive(body):
        # Charge the worst case that was reserved for this call.
        return reply(code("print(1)"), cost=body["max_tokens"] * 0.60 / 1e6)

    h = harness(*[expensive] * 400, count=20)
    h.settings = replace(h.settings, run_usd=0.2)
    runner = h.runner()
    runner.run(workers=3)
    assert 0.1 < runner.budget.spent.cost <= 0.2


def test_missing_attachment_is_tried_and_marked_for_retry(harness):
    h = harness(final("1"), verdict("pass", "1"), questions=[question(0, "real-id.pdf")])
    h.runner().run()
    assert "real-id" not in json.dumps(h.fake.requests)
    assert (h.answer().status, h.answer().answer) == ("failed", "1")
    assert "could not be downloaded" in json.dumps(h.fake.requests[0])


def test_unsafe_attachment_name_is_never_requested(harness):
    h = harness(final("1"), verdict("pass", "1"), questions=[question(0, "metadata.jsonl")])
    h.runner().run()
    assert h.calls == ["/questions"]


def test_workers_and_limit(harness):
    def either(body):
        is_solver = body["reasoning"]["effort"] == "high"
        return reply(final("1") if is_solver else verdict("pass", "1"))

    h = harness(*[either] * 10, count=6)
    summary = h.runner().run(limit=5, workers=3)
    assert (summary.answered, summary.remaining) == (5, 1)


def test_no_secret_is_written_anywhere(harness):
    h = harness(code(f"print('{API_KEY}', '{HF_TOKEN}')"), final(API_KEY), verdict("pass", "x"))
    h.runner().run()
    written = [p.read_text() for p in h.settings.root.rglob("*") if p.is_file()]
    everything = "".join(written) + "".join(h.lines)
    assert written and API_KEY not in everything and HF_TOKEN not in everything


# Command line ---------------------------------------------------------------------------


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "README.md").write_text(README, newline="")
    return tmp_path


def saved(home, *records):
    store = Store(home / "runs")
    store.save_questions([question(n) for n in range(3)])
    for record in records:
        store.save_answer(record)
    return store


RECORDS = (
    AnswerRecord("task-0", "done", "web", "SECRET-ANSWER", "high", attempts=2, steps=4, seconds=10),
    AnswerRecord("task-1", "done", "web", "maybe", "low", attempts=1, steps=2, seconds=20),
)


def test_help_needs_no_keys(capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["--help"])
    assert stop.value.code == 0 and "doctor" in capsys.readouterr().out


def test_run_without_keys_exits_before_any_work(home, capsys):
    assert cli.main(["run"]) == 2
    assert "OPENROUTER_API_KEY, HF_TOKEN" in capsys.readouterr().err
    assert not (home / "runs").exists()


def test_status(home, capsys):
    assert cli.main(["status"]) == 0
    saved(home, *RECORDS)
    capsys.readouterr()
    assert cli.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "SECRET-ANSWER" in out and "(not run)" in out and "2 of 3 done, 6 steps" in out


def fake_server(monkeypatch, status=200):
    sent = []

    def post(self, url, json=None, **kwargs):
        sent.append((url, json))
        body = {"score": 35.0, "correct_count": 7, "username": "tester"}
        return httpx.Response(status, json=body)

    monkeypatch.setattr(httpx.Client, "post", post)
    monkeypatch.setenv("HF_USERNAME", "tester")
    monkeypatch.setenv("AGENT_CODE_URL", "https://example.com/code")
    return sent


def test_submit_needs_confirmation(home, monkeypatch, capsys):
    sent = fake_server(monkeypatch)
    saved(home, *RECORDS)
    for typed in ("", "y", "yes"):
        monkeypatch.setattr("builtins.input", lambda prompt, typed=typed: typed)
        assert cli.main(["submit"]) == 1
    assert sent == []
    out = capsys.readouterr().out
    assert "tester" in out and "Blank:          task-2" in out and "confidence: task-1" in out


def test_submit_payload_then_report(home, monkeypatch, capsys):
    sent = fake_server(monkeypatch)
    store = saved(home, *RECORDS)
    store.save_spend(Usage(9, 1000, 200, 500, 0.12))
    monkeypatch.setattr("builtins.input", lambda prompt: "submit")
    assert cli.main(["submit"]) == 0
    url, payload = sent[0]
    assert url.endswith("/submit") and len(sent) == 1
    assert payload == {
        "username": "tester",
        "agent_code": "https://example.com/code",
        "answers": [
            {"task_id": "task-0", "submitted_answer": "SECRET-ANSWER"},
            {"task_id": "task-1", "submitted_answer": "maybe"},
            {"task_id": "task-2", "submitted_answer": ""},
        ],
    }
    assert cli.main(["report"]) == 0
    text = (home / "README.md").read_bytes().decode()
    assert text.startswith("# Title\r\nkeep me\n") and text.endswith(f"{END}\ntail without newline")
    for piece in ("35.0%", "| Correct answers | 7 |", "2 of 3", "0.1200 USD", "| 3.0 |", "15.0 s"):
        assert piece in text
    public = text + (home / "results/latest.json").read_text()
    for private in ("SECRET-ANSWER", "task-0", "Synthetic", "tester"):
        assert private not in public


def test_submit_refuses_without_answers_or_settings(home, monkeypatch):
    saved(home)
    assert cli.main(["submit"]) == 2
    fake_server(monkeypatch)
    assert cli.main(["submit"]) == 2


def test_failed_submit_is_not_recorded(home, monkeypatch):
    fake_server(monkeypatch, status=500)
    store = saved(home, *RECORDS)
    monkeypatch.setattr("builtins.input", lambda prompt: "submit")
    assert cli.main(["submit"]) == 1
    assert store.load_submission() is None


def test_report_before_submission_claims_nothing(home):
    saved(home, *RECORDS)
    assert cli.main(["report"]) == 0
    text = (home / "README.md").read_bytes().decode()
    assert text == README.replace("old", "Not run yet.")
    assert not (home / "results").exists()


@pytest.mark.parametrize("text", ["none", f"{END}{START}", f"{START}{END}{START}{END}"])
def test_report_refuses_a_broken_readme(tmp_path, text):
    path = tmp_path / "README.md"
    path.write_text(text)
    with pytest.raises(ReportError):
        write_report(Store(tmp_path), path, tmp_path)
    assert path.read_text() == text


# Doctor ---------------------------------------------------------------------------------


def test_doctor_reports_each_check_and_stays_cheap(harness, monkeypatch):
    monkeypatch.setattr(doctor, "search", lambda context, query: "1. result")
    monkeypatch.setattr(doctor, "fetch_attachment", lambda *a: a[1].root / "x")
    script = ["<code>\nprint(2 + 2)\n</code>", "Red."]
    h = harness(*script, questions=[question(0, "a.pdf")])
    (h.settings.root / "x").write_text("data")
    assert doctor.run_doctor(h.runner(), h.lines.append, whisper=lambda: None)
    assert len(h.lines) == 8 and all(line.startswith("pass") for line in h.lines)
    assert h.store.load_spend().cost == pytest.approx(0.002)
    assert sum(r["max_tokens"] for r in h.fake.requests) * 0.60 / 1e6 < 0.01


def test_doctor_failures_do_not_hide_each_other(harness, monkeypatch):
    monkeypatch.setattr(doctor, "search", lambda context, query: "Search failed (x)")

    def broken():
        raise OSError(f"no model {API_KEY}")

    h = harness("no code", 402, questions=[question(0, "a.pdf")])
    assert not doctor.run_doctor(h.runner(), h.lines.append, whisper=broken)
    failed = [line for line in h.lines if line.startswith("FAIL")]
    assert len(h.lines) == 8 and len(failed) == 5
    assert API_KEY not in "".join(h.lines)
