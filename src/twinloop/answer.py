"""Deterministic answer parsing, conservative normalisation and format flags. No LLM."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from typing import Any

MAX_ANSWER = 200
MAX_EVIDENCE = 10
MAX_EVIDENCE_CHARS = 500
CONFIDENCE = ("high", "medium", "low")


@dataclass(frozen=True)
class Answer:
    text: str = ""
    evidence: list[str] = field(default_factory=list)
    confidence: str = "low"


# --- Parsing ----------------------------------------------------------------------------


def find_object(text: str, key: str) -> dict[str, Any] | None:
    """Find the last JSON (or Python literal) object in ``text`` that has ``key``."""
    decoder = json.JSONDecoder()
    for start in reversed([match.start() for match in re.finditer(r"\{", text)]):
        try:
            value, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            end = text.rfind("}")
            try:
                value = ast.literal_eval(text[start : end + 1])
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                continue
        if isinstance(value, dict) and key in value:
            return value
    return None


def _plain(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list | tuple):
        return ", ".join(_plain(item) for item in value)
    return str(value).strip()


def parse_answer(raw: Any) -> Answer:
    """Accept the requested dict, the same dict as text, or a plain value."""
    data = raw if isinstance(raw, dict) else None
    if isinstance(raw, str):
        data = find_object(raw, "answer")
    if data is None or "answer" not in data:
        text = "" if isinstance(raw, dict) else _plain(raw)
        marked = re.findall(r"final answer\s*[:：]\s*(.+)", text, re.IGNORECASE)
        return Answer(marked[-1].strip() if marked else text, [], "low")
    evidence = data.get("evidence") or []
    if not isinstance(evidence, list | tuple):
        evidence = [evidence]
    facts = [_plain(item)[:MAX_EVIDENCE_CHARS] for item in evidence][:MAX_EVIDENCE]
    confidence = str(data.get("confidence", "")).strip().lower()
    return Answer(
        _plain(data["answer"]),
        [fact for fact in facts if fact],
        confidence if confidence in CONFIDENCE else "low",
    )


# --- Normalisation ------------------------------------------------------------------------

_QUOTES = (('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"), ("«", "»"), ("`", "`"), ("**", "**"))
_ABBREVIATIONS = {
    "jr", "sr", "inc", "ltd", "co", "corp", "st", "dr", "mr", "mrs", "ms", "prof", "etc", "vs",
    "no", "ave", "blvd", "rd", "mt", "ft", "gen", "sen", "rep", "gov", "bros", "al", "dept",
}  # fmt: skip
_UNITS = (
    r"%|percent|°\s?[CF]?|(?:k|c|m|µ|n)?m|km/h|mph|miles?|mi|feet|foot|ft|inch(?:es)?|yards?"
    r"|(?:kilo|centi|milli)?met(?:er|re)s?|(?:k|m)?g|(?:kilo|milli)?grams?|kilos?|tons?|tonnes?"
    r"|pounds?|lbs?|ounces?|oz|(?:m|c)?l|(?:milli)?lit(?:er|re)s?|gallons?|seconds?|secs?|minutes?"
    r"|mins?|hours?|hrs?|days?|weeks?|months?|years?|USD|EUR|GBP|dollars?|euros?|cents?"
)
_NUMBER = re.compile(
    rf"(?P<sign>[+-]?)\s?(?P<currency>[$€£¥]?)\s?"
    rf"(?P<whole>\d{{1,3}}(?:,\d{{3}})+|\d+)(?P<fraction>\.\d+)?\s?(?P<unit>{_UNITS})?",
    re.IGNORECASE,
)
_LIST = re.compile(r"\b(?:comma|commas|list|lists|separated|semicolons?|delimited)\b|,-", re.I)
_QUANTITY = re.compile(
    r"\bhow (?:many|much|long|far|tall|high|deep|old|fast|heavy|big|large|wide)\b"
    r"|\b(?:number|total|sum|amount|difference|average|mean|distance|height|length|weight|volume"
    r"|price|cost|sales|percentage|percent|temperature|speed|duration|area|age|population"
    r"|calculate|round(?:ed)?)\b",
    re.IGNORECASE,
)
_SPECIFIERS = r"(?:units?|currency|symbols?|(?:dollar|percent|euro|pound|currency) signs?)"
_WANTS_UNIT = re.compile(
    rf"\b(?:with|include|including|specify|state|give|provide|add)\b[^.?!]{{0,40}}\b{_SPECIFIERS}\b",
    re.IGNORECASE,
)
_NO_UNIT = re.compile(
    rf"(?:\bwithout|\bomit|\bexclud\w+|\bno|\bnot|n't)\b[^.?!]{{0,40}}\b{_SPECIFIERS}\b", re.I
)
_NO_SPACE = re.compile(r"\b(?:no|without|any)\s+(?:white)?spaces?\b|\bwhitespace\b", re.I)


def _strip_wrapping(text: str) -> str:
    for left, right in _QUOTES:
        inner = text[len(left) : -len(right)]
        if (
            len(text) > len(left) + len(right)
            and text.startswith(left)
            and text.endswith(right)
            and left not in inner
            and right not in inner
        ):
            return inner.strip()
    return text


def _strip_full_stop(text: str) -> str:
    if not text.endswith(".") or text.endswith("..") or len(text.split()) > 8:
        return text
    last = re.split(r"[\s,;]+", text)[-1][:-1]
    abbreviated = "." in last or last.casefold() in _ABBREVIATIONS or len(last) == 1
    if abbreviated and not last.isdigit() and not re.fullmatch(r"[\d,]+\.\d+", last):
        return text
    return text[:-1].rstrip()


def _simplify_number(text: str, question: str) -> str:
    match = _NUMBER.fullmatch(text)
    if not match:
        return text
    if _LIST.search(question):
        return text  # "1,234" may be a list of two items
    wants_unit = _WANTS_UNIT.search(question) and not _NO_UNIT.search(question)
    decorated = match["currency"] or match["unit"]
    if decorated and (wants_unit or not _QUANTITY.search(question)):
        return text
    if match["currency"] and match["currency"] in question and wants_unit:
        return text
    return f"{match['sign']}{match['whole'].replace(',', '')}{match['fraction'] or ''}"


def _tidy_list(text: str, question: str) -> str:
    if not _LIST.search(question) or _NO_SPACE.search(question):
        return text
    if ";" in text:
        if "," in text or re.search(r"semicolon", question, re.I):
            return text
        return re.sub(r"\s*;\s*", ", ", text)
    if "," not in text:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return ", ".join(lines) if len(lines) > 1 else text
    if re.search(r"\d,\d{3}(?!\d)", text):
        return text  # may contain thousands separators
    return re.sub(r"\s*,\s*", ", ", text)


def normalise(answer: str, question: str) -> str:
    """Remove decoration only. Never reorders, translates or rephrases."""
    text = answer.strip()
    while True:
        before = text
        text = re.sub(
            r"^(?:the\s+)?final answer\s*(?:is\b|[:：-])\s*[:：]?\s*", "", text, flags=re.I
        )
        text = _strip_full_stop(_strip_wrapping(text.strip()))
        if text == before:
            break
    return _tidy_list(_simplify_number(text, question), question)


_REFUSAL = re.compile(
    r"\b(?:i (?:cannot|can't|can not|could not|couldn't|am unable|was unable|do not know"
    r"|don't know)"
    r"|(?:unable|not possible|impossible) to (?:determine|answer|find|verify|access)"
    r"|cannot be determined|insufficient (?:information|evidence)|not enough information"
    r"|no (?:answer|information|data) (?:was |is )?(?:found|available))\b"
    r"|^(?:unknown|n/?a|none found|not (?:found|available)|error\b.*)$",
    re.IGNORECASE,
)


def format_flags(answer: str) -> list[str]:
    if not answer:
        return ["empty"]
    flags = ["too_long"] if len(answer) > MAX_ANSWER else []
    if _REFUSAL.search(answer.replace("’", "'")):
        flags.append("refusal")
    return flags


def content_key(text: str) -> list[str]:
    """The part of an answer that formatting must not change.

    Letters and digits alone are not enough: 3.5 and 35, -5 and 5, or C and C++ would match.
    """
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text.casefold().replace("−", "-"))
    return re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?|\d+(?:\.\d+)?|[^\W\d_]+|[+#/^=<>]", text)
