"""Shared text helpers: output cap, paging, HTML conversion and BM25 passages."""

from __future__ import annotations

import math
import re
from collections import Counter
from urllib.parse import urljoin

from bs4 import BeautifulSoup
from markdownify import markdownify

from ..safety import wrap_untrusted

OUTPUT_CAP = 6_000
# Room for the untrusted wrapper and the "how to get more" line.
BODY_CAP = OUTPUT_CAP - 500
CHUNK = 900


def cap(text: str, limit: int = OUTPUT_CAP) -> str:
    note = "\n[output cut]"
    return text if len(text) <= limit else text[: limit - len(note)] + note


def _split_long(block: str) -> list[str]:
    """Split a long block on lines. Table pieces repeat the header row."""
    lines = block.split("\n")
    is_table = len(lines) > 2 and lines[0].startswith("|") and set(lines[1]) <= set("|-: ")
    header = lines[:2] if is_table and len(lines[0]) < CHUNK // 2 else []
    pieces, current, size = [], list(header), sum(map(len, header))
    for line in lines[len(header) :]:
        while len(line) > CHUNK * 2:
            pieces.append(line[: CHUNK * 2])
            line = line[CHUNK * 2 :]
        if size + len(line) > CHUNK and len(current) > len(header):
            pieces.append("\n".join(current))
            current, size = list(header), sum(map(len, header))
        current.append(line)
        size += len(line) + 1
    if len(current) > len(header):
        pieces.append("\n".join(current))
    return pieces


def chunks(text: str) -> list[str]:
    result: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip("\n")
        if not block.strip():
            continue
        pieces = [block] if len(block) <= CHUNK else _split_long(block)
        for piece in pieces:
            if result and len(result[-1]) + len(piece) < CHUNK and not piece.startswith("|"):
                result[-1] += "\n\n" + piece
            else:
                result.append(piece)
    return result


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def best_passages(text: str, query: str, limit: int = BODY_CAP) -> str:
    """Highest-scoring passages by BM25, printed in document order."""
    passages = chunks(text)
    counts = [Counter(_tokens(passage)) for passage in passages]
    lengths = [sum(count.values()) for count in counts]
    average = (sum(lengths) / len(lengths)) if lengths else 0
    terms = set(_tokens(query))
    scores = [0.0] * len(passages)
    for term in terms:
        containing = sum(1 for count in counts if term in count)
        if not containing:
            continue
        weight = math.log(1 + (len(passages) - containing + 0.5) / (containing + 0.5))
        for index, count in enumerate(counts):
            frequency = count[term]
            norm = 1.5 * (0.25 + 0.75 * lengths[index] / average)
            scores[index] += weight * frequency * 2.5 / (frequency + norm)
    ranked = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i])
    chosen, used = [], 0
    for index in ranked:
        size = len(passages[index]) + 7
        if used + size <= limit:
            chosen.append(index)
            used += size
    return "\n\n[...]\n\n".join(passages[index] for index in sorted(chosen))[:limit]


def find_section(text: str, query: str) -> str:
    """Return the whole section, subsections included, whose heading the query names.

    The query must equal the heading, or contain every word of a heading of two or more words.
    """
    wanted = _tokens(query)
    best: tuple[int, re.Match[str]] | None = None
    headings = list(re.finditer(r"^(#+) (.+)$", text, re.MULTILINE))
    for heading in headings:
        words = _tokens(heading[2])
        named = words == wanted or (len(words) > 1 and set(words) <= set(wanted))
        if words and named and (best is None or len(words) > best[0]):
            best = len(words), heading
    if best is None:
        return ""
    start = best[1]
    later = (
        h.start() for h in headings if h.start() > start.start() and len(h[1]) <= len(start[1])
    )
    return text[start.start() : next(later, len(text))].strip()


def present(text: str, source: str, query: str = "", page: int | None = 1, more: str = "") -> str:
    """Wrap one page, or the passages matching ``query``, and say how to get the rest."""
    text = text.strip()
    if not text:
        return f"{source}: no readable text."
    if query.strip():
        found = best_passages(text, query)
        if found:
            note = f"Passages matching the query, from {len(text)} characters. {more}"
            return cap(f"{wrap_untrusted(found, source)}\n{note.strip()}")
        note = "No passage matches the query; showing the beginning instead."
        page = 1
    else:
        note = ""
    total = math.ceil(len(text) / BODY_CAP)
    number = page or 1
    if not 1 <= number <= total:
        return f"{source}: page {number} does not exist; there are {total} pages."
    body = text[(number - 1) * BODY_CAP : number * BODY_CAP]
    if total > 1:
        note = f"{note} Part {number} of {total}. {more}"
    return cap(f"{wrap_untrusted(body, source)}\n{note.strip()}".strip())


def html_to_markdown(html: bytes | str, base_url: str, charset: str | None = None) -> tuple:
    """Return (title, Markdown). Tables are kept; scripts, menus and images are dropped."""
    options = {"from_encoding": charset} if isinstance(html, bytes) and charset else {}
    soup = BeautifulSoup(html, "lxml", **options)
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    junk = ["script", "style", "noscript", "svg", "iframe", "nav", "template", "head"]
    for element in soup.find_all(junk):
        element.decompose()
    for link in soup.find_all("a"):
        href = str(link.get("href") or "")
        if not href or href.startswith(("#", "javascript:", "data:")):
            link.unwrap()
            continue
        try:
            link["href"] = urljoin(base_url, href)
        except ValueError:
            link.unwrap()
            continue
        link.attrs.pop("title", None)
    markdown = markdownify(str(soup), heading_style="ATX", strip=["img"])
    markdown = re.sub(r"[ \t]+\n", "\n", markdown)
    return title, re.sub(r"\n{3,}", "\n\n", markdown).strip()


def markdown_table(rows: list[list[object]]) -> str:
    clean = [[re.sub(r"\s+", " ", str(c if c is not None else "")) for c in row] for row in rows]
    if not clean:
        return ""
    width = max(map(len, clean))
    clean = [[c.replace("|", "\\|") for c in row] + [""] * (width - len(row)) for row in clean]
    lines = ["| " + " | ".join(row) + " |" for row in clean]
    return "\n".join([lines[0], "|" + " --- |" * width, *lines[1:]])
