"""Web search, page reading, Wikipedia and YouTube transcripts."""

from __future__ import annotations

import io
import re
import time
from datetime import date
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

import pdfplumber
import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from smolagents import Tool, tool
from youtube_transcript_api import NoTranscriptFound, TranscriptsDisabled, YouTubeTranscriptApi

from ..safety import (
    USER_AGENT,
    ContaminatedURL,
    Download,
    FetchError,
    fetch_public,
    wrap_untrusted,
)
from .context import ToolContext
from .text import BODY_CAP, OUTPUT_CAP, find_section, html_to_markdown, markdown_table, present

RESULTS = 8
BACKENDS = ("auto", "duckduckgo,brave", "yahoo,mojeek,startpage")
WIKI_API = "https://en.wikipedia.org/w/api.php"
DROPPED = "This source is blocked because it may contain leaked benchmark answers. Use another one."
MAX_PDF_PAGES = 300
# Relative to the font size. The library default joins words in tightly set papers.
PDF_SPACING = {"x_tolerance_ratio": 0.15}


def pdf_to_markdown(content: bytes, seconds: float) -> str:
    deadline = time.monotonic() + seconds
    parts: list[str] = []
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            if number > MAX_PDF_PAGES or time.monotonic() > deadline:
                parts.append(f"[stopped before PDF page {number} of {len(pdf.pages)}]")
                break
            parts.append(f"## PDF page {number}\n\n{page.extract_text(**PDF_SPACING) or ''}")
            tables = page.extract_tables({f"text_{k}": v for k, v in PDF_SPACING.items()})
            tables = [t for t in tables if len(t) > 1 and len(t[0]) > 1]
            parts.extend(markdown_table(table) for table in tables)
            page.close()
    return "\n\n".join(parts)


def _to_markdown(download: Download, seconds: float) -> tuple[str, str]:
    kind, content = download.content_type, download.content
    if kind == "application/pdf" or content.startswith(b"%PDF"):
        return "", pdf_to_markdown(content, seconds)
    if "html" in kind or (not kind and b"<html" in content[:2000].lower()):
        return html_to_markdown(content, download.url, download.charset)
    if kind.startswith("text/") or kind.endswith(("json", "xml")):
        return "", content.decode(download.charset or "utf-8", errors="replace")
    raise FetchError(f"unsupported content type: {kind or 'unknown'}")


def search(ctx: ToolContext, query: str) -> str:
    """Try each backend in turn; the first one gets a second chance after a pause."""
    problem = "no results"
    for attempt, backend in enumerate((BACKENDS[0], *BACKENDS)):
        if attempt:
            time.sleep(min(attempt, ctx.timeout(3)))
        try:
            timeout = int(ctx.timeout(10))
            found = DDGS(timeout=timeout).text(query, max_results=RESULTS * 2, backend=backend)
        except DDGSException as exc:
            problem = f"{type(exc).__name__}: {exc}"[:200]
            continue
        lines, hidden = [], 0
        for item in found:
            url, title, body = (str(item.get(key, "")) for key in ("href", "title", "body"))
            if ctx.dropped(url, title, body):
                hidden += 1
            elif len(lines) < RESULTS:
                lines.append(f"{len(lines) + 1}. {title[:150]}\n   {url[:300]}\n   {body[:300]}")
        if lines:
            note = "Use read_page(url, query=...) to open a result."
            return f"{wrap_untrusted(chr(10).join(lines), 'web search')}\n{note}"
        if hidden:
            problem = "every result was blocked by the contamination filter"
    return f"Search failed ({problem}). Try different words."


def _read_page(ctx: ToolContext, url: str, query: str, page: int) -> str:
    def load() -> dict[str, str]:
        download = fetch_public(ctx.http, url, ctx.timeout(40))
        title, text = _to_markdown(download, ctx.timeout(60))
        return {"url": download.url, "title": title, "text": text}

    if ctx.dropped(url, "", ""):
        return DROPPED
    try:
        data = ctx.cached("pages", url, load)
    except ContaminatedURL as exc:
        ctx.dropped(str(exc), "", "")
        return DROPPED
    # The filter runs on every read because the cache is shared between questions.
    if ctx.dropped(data["url"], data["title"], data["text"]):
        return DROPPED
    more = "Use page=N for other parts, or query= to find a passage."
    return present(data["text"], data["url"], query, page, more)


def _wiki(ctx: ToolContext, **params: Any) -> dict[str, Any]:
    response = ctx.http.get(
        WIKI_API,
        params={"format": "json", "formatversion": "2"} | params,
        headers={"User-Agent": USER_AGENT},
        timeout=ctx.timeout(30),
    )
    response.raise_for_status()
    return response.json()


def _load_article(ctx: ToolContext, title: str, as_of: str) -> dict[str, str]:
    target: dict[str, Any] = {"page": title, "redirects": 1}
    if as_of:
        found = _wiki(
            ctx, action="query", prop="revisions", titles=title, redirects=1, rvlimit=1,
            rvdir="older", rvstart=f"{as_of}T23:59:59Z", rvprop="ids|timestamp",
        )  # fmt: skip
        pages = found.get("query", {}).get("pages") or [{}]
        if not pages[0].get("missing"):
            revisions = pages[0].get("revisions")
            if not revisions:
                raise FetchError(f"the article did not exist on {as_of}")
            target = {"oldid": revisions[0]["revid"]}
    data = _wiki(ctx, action="parse", prop="text|displaytitle|revid", **target)
    if "error" in data:
        hits = _wiki(ctx, action="query", list="search", srsearch=title, srlimit=5)
        names = [hit["title"] for hit in hits.get("query", {}).get("search", [])]
        raise FetchError(f"no article with that title. Similar titles: {', '.join(names) or '-'}")
    parsed = data["parse"]
    soup = BeautifulSoup(parsed["text"], "lxml")
    for element in soup.select(".mw-editsection, .navbox, .mw-empty-elt, .metadata"):
        element.decompose()
    for link in soup.find_all("a"):  # internal links only add noise
        if not str(link.get("href", "")).startswith(("http", "//")):
            link.unwrap()
    _, text = html_to_markdown(str(soup), "https://en.wikipedia.org/")
    return {"title": parsed["title"], "revision": str(parsed.get("revid", "")), "text": text}


def _wikipedia(ctx: ToolContext, title: str, query: str, as_of: str) -> str:
    if as_of:
        as_of = date.fromisoformat(as_of).isoformat()
    # Without `as_of` the live article is wanted, so a cached copy is kept for one day only.
    key = f"{title}|{as_of or 'live ' + date.today().isoformat()}"
    data = ctx.cached("wikipedia", key, lambda: _load_article(ctx, title, as_of))
    url = f"https://en.wikipedia.org/wiki/{quote(data['title'].replace(' ', '_'))}"
    if data["revision"]:
        url += f"?oldid={data['revision']}"
    if ctx.dropped(url, data["title"], data["text"]):
        return DROPPED
    text, more = data["text"], "Use query= with a section name to read that section in full."
    section = find_section(text, query)
    if section:
        # A section that is too long is searched, unless the query is only its name.
        name = section.split("\n", 1)[0].lstrip("# ")
        extra = query if len(section) > BODY_CAP and query.casefold() != name.casefold() else ""
        if len(section) > BODY_CAP:
            more = "The section is long: add specific words to query=, or name a subsection."
        result = present(section, url, extra, 1, more)
    else:
        result = present(text, url, query, 1, more)
    if len(text) > BODY_CAP:
        headings = re.findall(r"^#+ (.+)$", section if len(section) > BODY_CAP else text, re.M)
        room = min(800, OUTPUT_CAP - len(result) - 20)
        result += "\nSections: " + "; ".join(headings)[: max(0, room)]
    return result


def video_id(url: str) -> str:
    parts = urlsplit(url if "//" in url else f"https://{url}")
    host = (parts.hostname or "").removeprefix("www.").removeprefix("m.")
    candidate = ""
    if host == "youtu.be":
        candidate = parts.path.strip("/").split("/")[0]
    elif host in ("youtube.com", "youtube-nocookie.com", "music.youtube.com"):
        candidate = parse_qs(parts.query).get("v", [""])[0]
        if not candidate:
            match = re.match(r"/(?:shorts|embed|live|v)/([^/]+)", parts.path)
            candidate = match.group(1) if match else ""
    if not re.fullmatch(r"[\w-]{11}", candidate):
        raise ValueError("not a YouTube video URL")
    return candidate


class _TimeoutSession(requests.Session):
    def __init__(self, seconds: float) -> None:
        super().__init__()
        self._seconds = seconds

    def request(self, *args: Any, **kwargs: Any) -> requests.Response:
        kwargs.setdefault("timeout", self._seconds)
        return super().request(*args, **kwargs)


def _transcript(ctx: ToolContext, video: str) -> dict[str, str]:
    available = YouTubeTranscriptApi(http_client=_TimeoutSession(ctx.timeout(20))).list(video)
    try:
        chosen = available.find_transcript(["en", "en-US", "en-GB"])
    except NoTranscriptFound:
        chosen = next(iter(available), None)
        if chosen is None:
            raise
    lines: list[str] = []
    start, words = 0.0, []
    for snippet in chosen.fetch():
        if words and snippet.start - start >= 20:
            lines.append(f"[{int(start) // 60:02d}:{int(start) % 60:02d}] {' '.join(words)}")
            words = []
        if not words:
            start = snippet.start
        words.append(" ".join(snippet.text.split()))
    if words:
        lines.append(f"[{int(start) // 60:02d}:{int(start) % 60:02d}] {' '.join(words)}")
    return {"text": f"Language: {chosen.language}\n" + "\n".join(lines)}


def web_tools(ctx: ToolContext) -> dict[str, Tool]:
    @tool
    def web_search(query: str) -> str:
        """Search the web. Returns up to 8 results with title, URL and snippet.

        Args:
            query: Search words.
        """
        return ctx.run("web_search", {"query": query}, lambda: search(ctx, query))

    @tool
    def read_page(url: str, query: str = "", page: int = 1) -> str:
        """Read a web page or PDF as Markdown, tables included.

        Args:
            url: Full http or https address.
            query: If given, return only the passages that best match these words.
            page: Which part of a long page to return, starting at 1.
        """
        arguments = {"url": url, "query": query, "page": page}
        return ctx.run("read_page", arguments, lambda: _read_page(ctx, url, query, page))

    @tool
    def wikipedia(title: str, query: str = "", as_of: str = "") -> str:
        """Read an English Wikipedia article, tables included.

        Args:
            title: Article title.
            query: A section name returns that whole section, tables intact. Other words return
                the passages that best match them.
            as_of: Optional date YYYY-MM-DD; loads the version that was current on that date.
        """
        arguments = {"title": title, "query": query, "as_of": as_of}
        return ctx.run("wikipedia", arguments, lambda: _wikipedia(ctx, title, query, as_of))

    return {"web_search": web_search, "read_page": read_page, "wikipedia": wikipedia}


def video_tools(ctx: ToolContext) -> dict[str, Tool]:
    def read(url: str, query: str) -> str:
        video = video_id(url)
        try:
            data = ctx.cached("youtube", video, lambda: _transcript(ctx, video))
        except (NoTranscriptFound, TranscriptsDisabled):
            return "No transcript exists for this video. Look for the content in other sources."
        return present(data["text"], f"YouTube {video}", query, 1, "Use query= to find a passage.")

    @tool
    def youtube_transcript(url: str, query: str = "") -> str:
        """Get the transcript of a YouTube video with timestamps. It has no visual content.

        Args:
            url: Address of the video.
            query: If given, return only the passages that best match these words.
        """
        return ctx.run("youtube_transcript", {"url": url, "query": query}, lambda: read(url, query))

    return {"youtube_transcript": youtube_transcript}
