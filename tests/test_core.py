"""config, budget, llm and store."""

import json
import threading

import httpx
import pytest

from twinloop.budget import LimitReached, QuestionBudget, RunBudget, Usage
from twinloop.config import ConfigError, load_settings
from twinloop.llm import FatalModelError, LLMClient, ModelError
from twinloop.store import AnswerRecord, Store, atomic_write

from .conftest import API_KEY, FakeModel, reply


def make(settings, *script, run_usd=1.5, question_usd=0.08, seconds=480):
    fake = FakeModel(*script)
    sleeps = []
    client = LLMClient(settings, fake.client(), sleeps.append)
    budget = QuestionBudget(RunBudget(run_usd), question_usd, seconds, final_hold=0.02)
    return fake, sleeps, client, budget


def ask(client, budget, **kwargs):
    options = {"effort": "low", "max_tokens": 100} | kwargs
    return client.complete([{"role": "user", "content": "hi"}], budget, **options)


def test_settings_from_dotenv_without_exporting_or_showing_secrets(tmp_path):
    import os

    (tmp_path / ".env").write_text(f"OPENROUTER_API_KEY={API_KEY}\nTWINLOOP_MAX_STEPS=5\n")
    loaded = load_settings(tmp_path, {})
    assert loaded.secrets.openrouter_api_key == API_KEY
    assert loaded.max_steps == 5
    assert loaded.missing_for_run() == ["HF_TOKEN"]
    assert API_KEY not in repr(loaded)
    assert "OPENROUTER_API_KEY" not in os.environ


@pytest.mark.parametrize("value", ["abc", "0", "-1", "nan", "inf"])
def test_bad_limits_are_rejected(tmp_path, value):
    with pytest.raises(ConfigError):
        load_settings(tmp_path, {"TWINLOOP_RUN_USD": value})


def test_success_charges_reported_cost(settings):
    details = {"cached_tokens": 60}
    fake, _, client, budget = make(settings, reply("ok", 0.004, prompt_tokens_details=details))
    assert ask(client, budget).text == "ok"
    assert budget.used.cost == budget.run.spent.cost == 0.004
    assert budget.used.cached_tokens == 60
    assert budget.run.available == pytest.approx(1.496)
    assert fake.requests[0]["reasoning"] == {"effort": "low"}
    assert fake.headers[0]["authorization"] == f"Bearer {API_KEY}"


def test_retries_429_5xx_and_network_errors(settings):
    script = [429, 503, httpx.ConnectError("down"), "ok"]
    fake, sleeps, client, budget = make(settings, *script)
    assert ask(client, budget).text == "ok"
    assert len(fake.requests) == 4
    assert len(sleeps) == 3 and sleeps[2] > sleeps[0] * 0.75
    assert budget.used.cost == 0.001


def test_gives_up_after_the_last_attempt(settings):
    fake, _, client, budget = make(settings, *[500] * 5)
    with pytest.raises(ModelError):
        ask(client, budget)
    assert len(fake.requests) == 5


@pytest.mark.parametrize("status", [401, 402, 404])
def test_fatal_statuses_stop_at_once(settings, status):
    fake, _, client, budget = make(settings, status)
    with pytest.raises(FatalModelError, match=str(status)):
        ask(client, budget)
    assert len(fake.requests) == 1


def test_error_inside_http_200_is_not_an_answer(settings):
    _, _, client, budget = make(settings, {"error": {"code": 402, "message": "credit"}})
    with pytest.raises(FatalModelError):
        ask(client, budget)


def test_missing_cost_and_read_timeout_are_charged_at_the_reserved_price(settings):
    no_cost = reply("ok")
    del no_cost["usage"]["cost"]
    _, _, client, budget = make(settings, httpx.ReadTimeout("slow"), no_cost)
    ask(client, budget, max_tokens=1000)
    assert budget.used.cost > 2 * 1000 * 0.60 / 1e6


def test_budget_is_checked_before_calling(settings):
    fake, _, client, budget = make(settings, "never", question_usd=0.001)
    with pytest.raises(LimitReached, match="question"):
        ask(client, budget, max_tokens=16_000)
    assert fake.requests == []


def test_time_limit_blocks_normal_calls_but_not_the_final_one(settings):
    fake, _, client, budget = make(settings, "final", seconds=0)
    with pytest.raises(LimitReached, match="time"):
        ask(client, budget)
    assert ask(client, budget, final=True).text == "final"
    assert len(fake.requests) == 1


def test_final_hold_keeps_the_last_call_affordable():
    run = RunBudget(1.0)
    budget = QuestionBudget(run, 0.08, 60, final_hold=0.02)
    assert budget.hold_final()
    with pytest.raises(LimitReached):
        budget.reserve(0.07)
    budget.reserve(0.05)
    budget.settle(0.05, Usage(cost=0.05))
    budget.reserve(0.02, final=True)


def test_parallel_reservations_never_exceed_the_run_limit():
    run = RunBudget(0.10)
    granted = []

    def worker():
        for _ in range(50):
            if run.reserve(0.01):
                granted.append(1)

    threads = [threading.Thread(target=worker) for _ in range(3)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert 9 <= len(granted) <= 10


def test_store_round_trip_and_redaction(tmp_path, settings):
    store = Store(tmp_path / "runs", settings.secrets.redact)
    record = AnswerRecord("t-1", "done", answer="42", evidence=[f"leak {API_KEY}"])
    store.save_answer(record)
    store.tracer("t-1")("event", detail=API_KEY)
    assert store.load_answer("t-1").answer == "42"
    assert store.load_answer("t-2") is None
    for path in (tmp_path / "runs").rglob("*"):
        assert path.is_dir() or API_KEY not in path.read_text()


def test_spend_survives_a_restart_and_corruption_is_not_treated_as_zero(tmp_path):
    store = Store(tmp_path)
    run = RunBudget(1.5, store.load_spend(), store.save_spend)
    run.settle(0, Usage(calls=1, cost=0.2))
    assert store.load_spend().cost == 0.2
    (tmp_path / "spend.json").write_text("{broken")
    with pytest.raises(ValueError):
        store.load_spend()


def test_failed_atomic_write_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "a.json"
    atomic_write(path, "old")

    def fail(*args):
        raise OSError("disk")

    monkeypatch.setattr("os.replace", fail)
    with pytest.raises(OSError):
        atomic_write(path, "new")
    assert path.read_text() == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["a.json"]


@pytest.mark.parametrize("task_id", ["../x", "a/b", "", ".hidden"])
def test_unsafe_task_ids(tmp_path, task_id):
    with pytest.raises(ValueError):
        Store(tmp_path).save_answer(AnswerRecord(task_id, "done"))


def test_trace_is_json_lines(tmp_path):
    trace = Store(tmp_path).tracer("t")
    trace("a", n=1)
    trace("b", n=2)
    lines = (tmp_path / "traces/t.jsonl").read_text().splitlines()
    assert [json.loads(line)["event"] for line in lines] == ["a", "b"]


def test_keep_alive_bytes_cannot_hold_a_call_open(settings, monkeypatch):
    import time

    from twinloop import llm

    class Drip(httpx.SyncByteStream):
        def __iter__(self):
            for _ in range(500):
                time.sleep(0.01)
                yield b" "

    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, stream=Drip())

    monkeypatch.setattr(llm, "FINAL_CALL_TIMEOUT", 0.05)
    monkeypatch.setattr(llm, "FINAL_TOTAL", 0.5)
    _, _, _, budget = make(settings)
    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = LLMClient(settings, http, lambda _: None)
    started = time.monotonic()
    with pytest.raises(ModelError, match="ReadTimeout"):
        ask(client, budget, final=True)
    assert time.monotonic() - started < 1 and len(calls) < 5
    assert budget.used.cost > 0


def test_leading_keep_alive_bytes_are_ignored(settings):
    padded = b"\n\n   " + json.dumps(reply("ok")).encode()
    http = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=padded))
    )
    _, _, _, budget = make(settings)
    assert ask(LLMClient(settings, http), budget).text == "ok"


def test_a_connection_that_never_answers_is_abandoned_and_retried_with_low_effort(
    settings, monkeypatch
):
    """Covers stalls the HTTP library never reports, such as headers that arrive byte by byte."""
    import threading
    import time

    from twinloop import llm

    monkeypatch.setattr(llm, "CALL_TIMEOUT", 0.1)
    release = threading.Event()

    def handler(request):
        effort = json.loads(request.content)["reasoning"]["effort"]
        if effort == "high":
            release.wait(5)
        return httpx.Response(200, json=reply(effort))

    _, _, _, budget = make(settings)
    events = []
    budget.trace = lambda event, **data: events.append(data)
    http = httpx.Client(transport=httpx.MockTransport(handler))
    started = time.monotonic()
    result = ask(LLMClient(settings, http, lambda _: None), budget, effort="high")
    assert time.monotonic() - started < 1
    release.set()
    assert result.text == "low"
    assert [(e["effort"], e["problem"]) for e in events] == [("high", "ReadTimeout"), ("low", "")]
