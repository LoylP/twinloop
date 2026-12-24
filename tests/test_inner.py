"""router, answer, verifier and solver, driven by a scripted model."""

import json

import httpx
import pytest

from twinloop.answer import (
    Answer,
    content_key,
    format_flags,
    normalise,
    parse_answer,
)
from twinloop.llm import FatalModelError, ModelError
from twinloop.router import ROUTES, classify, route
from twinloop.solver import build_agent, solve
from twinloop.verifier import verify

from .conftest import reply


def code(body, thought="Thought: go on."):
    return f"{thought}\n<code>\n{body}\n</code>"


def final(answer="42", confidence="high", evidence=("ledger - https://a.org",)):
    data = {"answer": answer, "evidence": list(evidence), "confidence": confidence}
    return code(f"final_answer({data!r})")


# Router ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "file_name", "category"),
    [
        ("What is 2+2?", "", "text_only"),
        ("See https://a.org/x for details", "", "web"),
        ("In https://www.youtube.com/watch?v=abcdefghijk, who?", "", "video"),
        ("In youtu.be videos nothing", "", "text_only"),
        ("See https://notyoutube.com/x", "", "web"),
        ("q", "a.PNG", "image"),
        ("q", "a.mp3", "audio"),
        ("q", "a.xlsx", "spreadsheet"),
        ("q", "a.csv", "spreadsheet"),
        ("q", "a.py", "code"),
        ("q", "a.pdf", "document"),
        ("q", "a.unknown", "document"),
    ],
)
def test_classify(question, file_name, category):
    assert classify(question, file_name) == category


def test_every_route_builds_and_text_only_keeps_the_web(make_ctx):
    assert "web_search" in route("What is 2+2?").tools
    for category, (names, _) in ROUTES.items():
        agent = build_agent(route_for(category), make_ctx())
        assert set(agent.tools) == {*names, "final_answer"}


def route_for(category):
    from twinloop.router import Route

    tools, note = ROUTES[category]
    return Route(category, tools, note)


# Answers --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "text", "confidence"),
    [
        ({"answer": "Paris", "confidence": "HIGH"}, "Paris", "high"),
        ({"answer": 42, "confidence": "sure"}, "42", "low"),
        ({"answer": ["a", "b"]}, "a, b", "low"),
        ('{"answer": "Paris", "confidence": "medium"}', "Paris", "medium"),
        ('```json\n{"answer": "a {b}", "confidence": "high"}\n```', "a {b}", "high"),
        ("<code>final_answer({'answer': 'x', 'confidence': 'high'})</code>", "x", "high"),
        ("Paris", "Paris", "low"),
        ("Some thoughts.\nFINAL ANSWER: Paris", "Paris", "low"),
        (3, "3", "low"),
        (None, "", "low"),
        ({}, "", "low"),
    ],
)
def test_parse_answer(raw, text, confidence):
    parsed = parse_answer(raw)
    assert (parsed.text, parsed.confidence) == (text, confidence)


COUNT = "How many lanterns were there in total?"
LIST = "Give a comma separated list of the names."


@pytest.mark.parametrize(
    ("answer", "question", "expected"),
    [
        ("  Paris ", "Which city?", "Paris"),
        ('"Paris"', "Which city?", "Paris"),
        ("“Paris”.", "Which city?", "Paris"),
        ("**Paris**", "Which city?", "Paris"),
        ("FINAL ANSWER: Paris.", "Which city?", "Paris"),
        ("Final answer is: Paris", "Which city?", "Paris"),
        ("1,234", COUNT, "1234"),
        ("$1,234.50", COUNT, "1234.50"),
        ("-12 km", COUNT, "-12"),
        ("17%", COUNT, "17"),
        ("42.", COUNT, "42"),
        ("a,b ,c", LIST, "a, b, c"),
        ("a; b; c", LIST, "a, b, c"),
        ("a\nb", LIST, "a, b"),
        ("3,4,5", LIST, "3, 4, 5"),
    ],
)
def test_normalise_changes(answer, question, expected):
    assert normalise(answer, question) == expected
    assert normalise(expected, question) == expected


@pytest.mark.parametrize(
    ("answer", "question"),
    [
        ("Martin Luther King Jr.", "Who?"),
        ("Washington D.C.", "Which city?"),
        ("St. Petersburg", "Which city?"),
        ("Wait...", "What did she say?"),
        ("28 days", "What is the title of the film?"),
        ("$1,234.50", "What was the total? Give the answer with a dollar sign."),
        ("12 km", "What is the distance? Include the unit."),
        ("1,234", LIST),
        ("a,b", "List them separated by a comma without spaces."),
        ("Smith, J; Doe, K", LIST),
        ("a;b", "Give a list separated by semicolons."),
        ("Paris, France", "Which city?"),
        ("3.5", COUNT),
        ("007", "What is the code?"),
        ("b, a", LIST),
        ('"A" and "B"', "Which two?"),
        ("5 apples", COUNT),
        ("The final answer", "What is the title of the book?"),
        ("It ended. Nobody knew why, and the town never spoke of it again.", "Quote it."),
    ],
)
def test_normalise_keeps(answer, question):
    assert normalise(answer, question) == answer


def test_negated_unit_request_strips_the_unit():
    assert normalise("12 km", "What is the distance? Do not include units.") == "12"
    assert normalise("$5", "What is the total cost? Omit the currency symbol.") == "5"


@pytest.mark.parametrize(
    ("answer", "flags"),
    [
        ("", ["empty"]),
        ("x" * 201, ["too_long"]),
        ("I cannot determine this", ["refusal"]),
        ("I can’t say", ["refusal"]),
        ("Unknown", ["refusal"]),
        ("The Unknown Soldier", []),
        ("Paris", []),
    ],
)
def test_flags(answer, flags):
    assert format_flags(answer) == flags


@pytest.mark.parametrize(
    ("left", "right", "same"),
    [
        ("paris", "Paris.", True),
        ("a,b", "a, b", True),
        ("1,234", "1234", True),
        ("$5", "5", True),
        ("well-known", "well known", True),
        ("3.5", "35", False),
        ("-5", "5", False),
        ("C++", "C", False),
        ("a, b", "b, a", False),
        ("12 km", "12", False),
        ("1,2", "12", False),
    ],
)
def test_content_key(left, right, same):
    assert (content_key(left) == content_key(right)) is same


# Verifier -------------------------------------------------------------------------------


def check(ctx, text="paris", question="Which city?"):
    return verify(question, Answer(text, ["fact - https://a.org"], "high"), [], ctx.llm, ctx.budget)


def verdict(kind, formatted, reason="r"):
    return json.dumps({"verdict": kind, "reason": reason, "formatted_answer": formatted})


def test_verifier_sees_only_the_evidence_and_may_fix_formatting(make_ctx):
    ctx = make_ctx(model=[verdict("pass", "Paris")])
    result = check(ctx)
    assert (result.revise, result.answer, result.status) == (False, "Paris", "pass")
    request = ctx.fake.requests[0]
    assert request["reasoning"] == {"effort": "low"} and request["max_tokens"] == 1500
    assert "tools" not in request and request["response_format"] == {"type": "json_object"}
    seen = json.loads(request["messages"][1]["content"])
    assert set(seen) == {"question", "answer", "evidence", "format_flags"}


def test_verifier_cannot_change_content(make_ctx):
    assert check(make_ctx(model=[verdict("pass", "London")])).answer == "paris"
    assert check(make_ctx(model=[verdict("pass", "35")]), "3.5").answer == "3.5"
    assert check(make_ctx(model=[verdict("pass", "")])).answer == "paris"


@pytest.mark.parametrize(
    ("script", "status"),
    [
        (["not json"], "invalid"),
        ([""], "invalid"),
        (['{"verdict": "maybe"}'], "invalid"),
        ([500] * 5, "unavailable"),
        ([400], "unavailable"),
    ],
)
def test_verifier_failure_is_a_pass(make_ctx, script, status):
    result = check(make_ctx(model=script))
    assert (result.revise, result.answer, result.status) == (False, "paris", status)


def test_verifier_without_time_is_skipped(make_ctx):
    assert check(make_ctx(seconds=0)).status == "skipped"


# Solver ---------------------------------------------------------------------------------


def run(ctx, question="What is asked?"):
    return solve(question, route("What is asked?"), ctx)


def test_solver_runs_code_then_answers(make_ctx):
    script = [code("x = 40 + 2\nprint(x)"), code("final_answer({'answer': str(x)})")]
    ctx = make_ctx(model=script)
    attempt = run(ctx)
    assert (attempt.answer.text, attempt.steps, attempt.forced) == ("42", 2, False)
    second = ctx.fake.requests[1]["messages"]
    assert "42" in json.dumps(second[-1])
    assert ctx.fake.requests[0]["reasoning"] == {"effort": "high"}


def test_history_is_append_only_and_the_system_prompt_is_stable(make_ctx):
    ctx = make_ctx(model=[code("print(1)"), code("print(2)"), final()])
    run(ctx, "first question")
    first, second, third = (r["messages"] for r in ctx.fake.requests)
    assert second[: len(first)] == first and third[: len(second)] == second
    other = make_ctx(model=[final()])
    run(other, "second question")
    assert other.fake.requests[0]["messages"][0] == first[0]
    assert "first question" not in json.dumps(first[0])


def test_step_limit_forces_an_answer_without_tools(make_ctx):
    from dataclasses import replace

    forced = '{"answer": "7", "evidence": [], "confidence": "low"}'
    ctx = make_ctx(model=[code("print(1)"), code("print(2)"), forced])
    ctx.settings = replace(ctx.settings, max_steps=2)
    attempt = run(ctx)
    assert (attempt.answer.text, attempt.forced, attempt.error) == ("7", True, "step limit")
    last, before = ctx.fake.requests[-1], ctx.fake.requests[-2]
    assert last["messages"][0] == before["messages"][0]
    assert "stop" not in last


def test_budget_limit_forces_an_answer(make_ctx):
    ctx = make_ctx(model=[reply(code("print('clue 9')"), cost=0.055), '{"answer": "9"}'])
    ctx.budget.final_hold = 0.02
    attempt = run(ctx)
    assert (attempt.answer.text, attempt.forced) == ("9", True)
    assert "budget" in attempt.error and "clue 9" in json.dumps(ctx.fake.requests[-1])


def test_time_limit_forces_an_answer(make_ctx):
    ctx = make_ctx(model=['{"answer": "9"}'], seconds=0)
    attempt = run(ctx)
    assert (attempt.answer.text, attempt.error, attempt.steps) == ("9", "limit reached: time", 0)


def test_no_money_at_all_gives_an_empty_answer(make_ctx):
    ctx = make_ctx()
    ctx.budget.limit_usd = 0
    attempt = run(ctx)
    assert attempt.answer.text == "" and attempt.forced


def test_api_errors_surface_with_their_own_type(make_ctx):
    with pytest.raises(FatalModelError):
        run(make_ctx(model=[402]))
    with pytest.raises(ModelError):
        run(make_ctx(model=[httpx.ConnectError("x")] * 5))


def test_fatal_error_during_the_forced_answer_is_not_hidden(make_ctx):
    with pytest.raises(FatalModelError):
        run(make_ctx(model=[402], seconds=0))


def test_agent_recovers_from_bad_code_and_empty_replies(make_ctx):
    script = ["", "no code here", code("import os"), code("1/0"), final()]
    ctx = make_ctx(model=script)
    attempt = run(ctx)
    assert (attempt.answer.text, attempt.steps) == ("42", 5)
    assert "not allowed" in json.dumps(ctx.fake.requests[3]["messages"][-1])


def test_prompt_lists_exactly_the_allowed_imports(make_ctx):
    ctx = make_ctx(model=[final()])
    run(ctx)
    system = json.dumps(ctx.fake.requests[0]["messages"][0])
    assert "'numpy'" in system
    for name in ("queue", "random", "unicodedata", "'time'"):
        assert name not in system


def test_long_output_is_cut_in_the_history(make_ctx):
    ctx = make_ctx(model=[code("print('y' * 90000)\n'z' * 90000"), final()])
    run(ctx)
    assert len(json.dumps(ctx.fake.requests[1]["messages"][-1])) < 16_000


# Native tool calls ----------------------------------------------------------------------


def native(name, arguments, text=""):
    body = reply(text)
    function = {"name": name, "arguments": arguments}
    body["choices"][0]["message"]["tool_calls"] = [{"type": "function", "function": function}]
    return body


def test_native_tool_calls_are_run_instead_of_lost(make_ctx):
    answer = json.dumps({"answer": "42", "evidence": [], "confidence": "high"})
    script = [
        native("python", json.dumps({"code": "x = 6 * 7\nprint('got', x)"}), "Let me compute."),
        native("final_answer", answer),
    ]
    ctx = make_ctx(model=script)
    attempt = run(ctx)
    assert (attempt.answer.text, attempt.answer.confidence, attempt.steps) == ("42", "high", 2)
    assert "got 42" in json.dumps(ctx.fake.requests[1]["messages"])


def test_native_markup_in_the_text_is_run(make_ctx):
    marked = (
        'Thought.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="youtube_transcript">\n'
        '<｜DSML｜ parameter name="url" string="true">it\'s "bad"</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    )
    raw_code = '<｜DSML｜ calls>\n<｜DSML｜ invoke name="code">\nprint(7 * 6)\n'
    ctx = make_ctx(model=[marked, raw_code, final()])
    attempt = solve("q", route_for("video"), ctx)
    assert attempt.answer.text == "42"
    assert "not a YouTube video URL" in json.dumps(ctx.fake.requests[1]["messages"][-1])
    assert "42" in json.dumps(ctx.fake.requests[2]["messages"][-1])


def test_an_empty_forced_answer_stays_empty(make_ctx):
    attempt = run(make_ctx(model=[""], seconds=0))
    assert attempt.answer.text == "" and attempt.forced
