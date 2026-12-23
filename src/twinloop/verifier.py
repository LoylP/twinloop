"""One short, tool-free check of the answer against the solver's evidence."""

from __future__ import annotations

import json
from dataclasses import dataclass

from .answer import Answer, content_key, find_object, normalise
from .budget import LimitReached, QuestionBudget
from .llm import LLMClient, ModelError
from .prompts import VERIFIER


@dataclass(frozen=True)
class Verdict:
    revise: bool
    answer: str
    reason: str = ""
    status: str = "pass"  # pass, revise, invalid, skipped or unavailable


def verify(
    question: str, answer: Answer, flags: list[str], llm: LLMClient, budget: QuestionBudget
) -> Verdict:
    """Every failure except a fatal API error counts as a pass, so no answer is ever lost."""
    payload = {
        "question": question,
        "answer": answer.text,
        "evidence": answer.evidence,
        "format_flags": flags,
    }
    messages = [
        {"role": "system", "content": VERIFIER},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    try:
        completion = llm.complete(
            messages,
            budget,
            effort="low",
            max_tokens=llm.settings.verifier_max_tokens,
            json_output=True,
        )
    except LimitReached:
        return Verdict(False, answer.text, status="skipped")
    except ModelError:
        return Verdict(False, answer.text, status="unavailable")

    data = find_object(completion.text, "verdict")
    verdict = str((data or {}).get("verdict", "")).strip().lower()
    if verdict not in ("pass", "revise"):
        return Verdict(False, answer.text, status="invalid")
    text = answer.text
    formatted = data.get("formatted_answer")
    if isinstance(formatted, str) and content_key(formatted) == content_key(text):
        text = normalise(formatted, question)
    reason = str(data.get("reason") or "").strip()[:1000]
    return Verdict(verdict == "revise", text, reason, verdict)
