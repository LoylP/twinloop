"""Tools and attachments, with a fake web and synthetic files."""

import json
from types import SimpleNamespace

import httpx
import pandas as pd
import pytest
from ddgs.exceptions import DDGSException, RatelimitException
from docx import Document
from PIL import Image

from twinloop.api import APIError, ScoringAPI
from twinloop.attachments import AttachmentError, check_file_name, fetch_attachment
from twinloop.store import Store
from twinloop.tools import build_tools, files, web
from twinloop.tools.text import OUTPUT_CAP, best_passages, html_to_markdown

from .conftest import API_KEY, HF_TOKEN, QUESTION

ALL = (
    "web_search", "read_page", "wikipedia", "youtube_transcript", "read_attachment",
    "load_table", "analyze_image", "transcribe_audio", "run_attached_python",
)  # fmt: skip


def tools(ctx):
    return {item.name: item for item in build_tools(ctx, ALL)}


def dropped(ctx):
    return [event["url"] for event in ctx.events if event["event"] == "dropped_url"]


# Search ---------------------------------------------------------------------------------


def fake_search(monkeypatch, *outcomes):
    calls = []

    class FakeDDGS:
        def __init__(self, timeout):
            pass

        def text(self, query, max_results, backend):
            calls.append(backend)
            outcome = outcomes[min(len(calls), len(outcomes)) - 1]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    monkeypatch.setattr(web, "DDGS", FakeDDGS)
    monkeypatch.setattr(web.time, "sleep", lambda _: None)
    return calls


def hit(url, title="t", body="b"):
    return {"href": url, "title": title, "body": body}


def test_search_filters_logs_and_limits(monkeypatch, make_ctx):
    good = [hit(f"https://a.org/{n}") for n in range(12)]
    bad = [
        hit("https://huggingface.co/x"),
        hit("https://b.org", "GAIA benchmark answers"),
        hit("https://c.org", body=QUESTION),
    ]
    fake_search(monkeypatch, bad + good)
    ctx = make_ctx()
    result = tools(ctx)["web_search"]("lanterns")
    assert result.count("https://a.org/") == 8
    assert "b.org" not in result and "huggingface" not in result
    assert dropped(ctx) == ["https://huggingface.co/x", "https://b.org", "https://c.org"]


def test_search_retries_then_changes_backend(monkeypatch, make_ctx):
    script = (RatelimitException("slow"), DDGSException("none"), [hit("https://a.org")])
    calls = fake_search(monkeypatch, *script)
    assert "https://a.org" in tools(make_ctx())["web_search"]("x")
    assert calls == ["auto", "auto", "duckduckgo,brave"]


def test_search_failure_is_text(monkeypatch, make_ctx):
    fake_search(monkeypatch, DDGSException("none"))
    assert "Search failed" in tools(make_ctx())["web_search"]("x")


# Pages ----------------------------------------------------------------------------------

PAGE = """<html><head><title>Ledger</title><script>bad()</script></head><body>
<h1>Ledger</h1><p>Intro with <a href="/more">more</a>.</p>
<table><tr><th>Year</th><th>Lanterns</th></tr><tr><td>1931</td><td>40</td></tr></table>
</body></html>"""


def html(text):
    return httpx.Response(200, text=text, headers={"content-type": "text/html; charset=utf-8"})


def test_read_page_keeps_tables_wraps_and_caches(make_ctx, public_dns):
    calls = []

    def handler(request):
        calls.append(request.url)
        return html(PAGE)

    ctx = make_ctx(handler)
    page = tools(ctx)["read_page"]
    result = page("https://a.org/ledger")
    assert "| 1931 | 40 |" in result and "https://a.org/more" in result and "bad()" not in result
    assert result.startswith("<untrusted")
    page("https://a.org/ledger", query="lanterns")
    assert len(calls) == 1


def test_long_page_is_capped_and_paged(make_ctx, public_dns):
    body = "".join(f"<p>Paragraph {n} about nothing special here.</p>" for n in range(900))
    body += "<p>The zebra number is 77.</p>"
    page = tools(make_ctx(lambda r: html(f"<html><body>{body}</body></html>")))["read_page"]
    first = page("https://a.org/")
    assert len(first) <= OUTPUT_CAP and "page=N" in first
    assert "Paragraph 0 " in first and "Paragraph 0 " not in page("https://a.org/", page=2)
    found = page("https://a.org/", query="zebra number")
    assert "77" in found and len(found) <= OUTPUT_CAP
    assert "does not exist" in page("https://a.org/", page=999)


def test_page_with_the_question_is_dropped_even_from_cache(make_ctx, public_dns):
    text = f"<html><body><p>{QUESTION}</p></body></html>"
    other = make_ctx(lambda r: html(text), question="What is the capital of a made up land?")
    assert "blue lanterns" in tools(other)["read_page"]("https://a.org/")
    ctx = make_ctx()
    assert tools(ctx)["read_page"]("https://a.org/") == web.DROPPED
    assert dropped(ctx) == ["https://a.org/"]


def test_blocked_and_private_pages_are_text_not_exceptions(make_ctx, public_dns):
    public_dns["local.example"] = "127.0.0.1"
    ctx = make_ctx()
    page = tools(ctx)["read_page"]
    assert page("https://huggingface.co/x") == web.DROPPED
    assert "UnsafeURL" in page("http://local.example/")
    assert "UnsafeURL" in page("file:///etc/passwd")


def test_unsupported_content(make_ctx, public_dns):
    ctx = make_ctx(lambda r: httpx.Response(200, headers={"content-type": "video/mp4"}))
    assert "unsupported" in tools(ctx)["read_page"]("https://a.org/v")


def test_pdf_text(make_ctx, public_dns):
    stream = b"BT /F1 9 Tf 72 700 Td [(Harvest) -250 (report) -250 (1931)] TJ ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf, offsets = b"%PDF-1.4\n", []
    for number, item in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj\n%s\nendobj\n" % (number, item)
    start = len(pdf)
    pdf += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    pdf += b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % start
    ctx = make_ctx(lambda r: httpx.Response(200, content=pdf))
    assert "Harvest report 1931" in tools(ctx)["read_page"]("https://a.org/r.pdf")


def test_bm25_prefers_the_rare_term():
    text = "\n\n".join(["common words " * 60] * 5 + ["the quokka lives here " * 20])
    assert "quokka" in best_passages(text, "common quokka", 1000)
    assert best_passages(text, "absent") == ""


def test_html_nested_link_without_href():
    _, text = html_to_markdown("<p><a>x</a> <a href='http://[bad'>y</a></p>", "https://a.org")
    assert "x" in text and "y" in text


# Wikipedia ------------------------------------------------------------------------------


def test_wikipedia_as_of_uses_the_old_revision(make_ctx):
    seen = []

    def handler(request):
        params = dict(request.url.params)
        seen.append(params)
        if params["action"] == "query":
            page = {"title": "Lantern", "revisions": [{"revid": 55}]}
            return httpx.Response(200, json={"query": {"pages": [page]}})
        text = "<table><tr><th>A</th></tr><tr><td>7</td></tr></table><a href='/wiki/X'>X</a>"
        return httpx.Response(200, json={"parse": {"title": "Lantern", "revid": 55, "text": text}})

    result = tools(make_ctx(handler))["wikipedia"]("Lantern", as_of="2020-05-01")
    assert "| 7 |" in result and "oldid=55" in result and "/wiki/X" not in result
    assert seen[0]["rvstart"] == "2020-05-01T23:59:59Z"
    assert seen[1]["oldid"] == "55" and "page" not in seen[1]


def test_wikipedia_missing_title_suggests(make_ctx):
    def handler(request):
        if request.url.params["action"] == "parse":
            return httpx.Response(200, json={"error": {"code": "missingtitle"}})
        return httpx.Response(200, json={"query": {"search": [{"title": "Lantern"}]}})

    read = tools(make_ctx(handler))["wikipedia"]
    assert "Lantern" in read("Lantrn")
    assert "Error" in read("Lantern", as_of="not a date")


# YouTube --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=abcdefghijk&t=3",
        "https://youtu.be/abcdefghijk?si=1",
        "youtube.com/shorts/abcdefghijk",
    ],
)
def test_video_ids(url):
    assert web.video_id(url) == "abcdefghijk"


def test_transcript(monkeypatch, make_ctx):
    snippets = [SimpleNamespace(text=f"line {n}", start=n * 10.0) for n in range(8)]
    chosen = SimpleNamespace(language="English", fetch=lambda: snippets)
    listing = SimpleNamespace(find_transcript=lambda codes: chosen)
    api = SimpleNamespace(list=lambda video: listing)
    monkeypatch.setattr(web, "YouTubeTranscriptApi", lambda http_client: api)
    result = tools(make_ctx())["youtube_transcript"]("https://youtu.be/abcdefghijk")
    assert "[00:00] line 0 line 1" in result and "[01:00] line 6 line 7" in result


def test_missing_transcript_is_said_plainly(monkeypatch, make_ctx):
    def missing(video):
        raise web.TranscriptsDisabled(video)

    api = SimpleNamespace(list=missing)
    monkeypatch.setattr(web, "YouTubeTranscriptApi", lambda http_client: api)
    result = tools(make_ctx())["youtube_transcript"]("https://youtu.be/abcdefghijk")
    assert "No transcript exists" in result
    assert "Error" in tools(make_ctx())["youtube_transcript"]("https://example.com/x")


# Attachment tools -----------------------------------------------------------------------


def test_spreadsheet(tmp_path, make_ctx):
    path = tmp_path / "sales.xlsx"
    with pd.ExcelWriter(path) as writer:
        frame = pd.DataFrame({"city": [f"c{n}" for n in range(40)], "n": range(40)})
        frame.to_excel(writer, sheet_name="North", index=False)
        pd.DataFrame({"x": [1]}).to_excel(writer, sheet_name="South", index=False)
    kit = tools(make_ctx(attachment=path))
    text = kit["read_attachment"]()
    assert "Sheets: North, South" in text and "(40, 2)" in text and "c39" not in text
    assert "c39" in kit["read_attachment"](query="c39")
    assert int(kit["load_table"]()["n"].sum()) == 780
    assert list(kit["load_table"]("South").columns) == ["x"]
    assert "Error" in kit["load_table"]("Nope")


def test_docx_csv_and_text(tmp_path, make_ctx):
    document = Document()
    document.add_paragraph("Hello ledger")
    table = document.add_table(rows=2, cols=2)
    table.cell(1, 1).text = "forty"
    document.save(tmp_path / "a.docx")
    (tmp_path / "a.csv").write_text("k,v\nx,3\n")
    (tmp_path / "a.txt").write_text("plain words")
    expected = {"a.docx": "forty", "a.csv": "| x | 3 |", "a.txt": "plain words"}
    for name, piece in expected.items():
        assert piece in tools(make_ctx(attachment=tmp_path / name))["read_attachment"]()


def test_tools_without_attachment_or_with_the_wrong_kind(tmp_path, make_ctx):
    kit = tools(make_ctx())
    for name in ("read_attachment", "load_table", "transcribe_audio", "run_attached_python"):
        assert "no attachment" in kit[name]()
    path = tmp_path / "a.txt"
    path.write_text("x")
    kit = tools(make_ctx(attachment=path))
    for name in ("transcribe_audio", "run_attached_python", "load_table"):
        assert "Error" in kit[name]()
    assert "not an image" in kit["analyze_image"]("what?")


def test_image_goes_to_the_model_and_is_charged(tmp_path, make_ctx):
    path = tmp_path / "a.png"
    Image.new("RGBA", (3000, 10), (255, 0, 0, 128)).save(path)
    ctx = make_ctx(attachment=path, model=["a red bar"])
    assert "a red bar" in tools(ctx)["analyze_image"]("What is it?")
    parts = ctx.fake.requests[0]["messages"][0]["content"]
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert ctx.budget.used.cost == 0.001


def test_audio_is_transcribed_once(tmp_path, make_ctx, monkeypatch):
    path = tmp_path / "a.mp3"
    path.write_bytes(b"fake")
    calls = []

    class Whisper:
        def transcribe(self, name):
            calls.append(name)
            segment = SimpleNamespace(start=61.0, text=" hello ")
            return iter([segment]), SimpleNamespace(language="en")

    monkeypatch.setattr(files, "load_whisper", Whisper)
    kit = tools(make_ctx(attachment=path))
    assert "[01:01] hello" in kit["transcribe_audio"]()
    assert "hello" in kit["read_attachment"](query="hello")
    assert len(calls) == 1


def script(tmp_path, code):
    path = tmp_path / "job.py"
    path.write_text(code)
    return path


def test_attached_python_has_no_secrets(tmp_path, make_ctx, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    monkeypatch.setenv("HF_TOKEN", HF_TOKEN)
    code = (
        "import os, sys\n"
        "print(sorted(os.environ)); print(list(os.environ.values()))\n"
        "print(os.listdir('.'), sys.flags.isolated)\n"
        "print('oops', file=sys.stderr)\n"
    )
    ctx = make_ctx(attachment=script(tmp_path, code))
    result = tools(ctx)["run_attached_python"]()
    assert "exit code 0" in result and "['script.py'] 1" in result and "oops" in result
    for secret in (API_KEY, HF_TOKEN, "OPENROUTER_API_KEY", "HF_TOKEN", "[redacted]"):
        assert secret not in result


def test_attached_python_timeout_and_flood(tmp_path):
    slow = script(tmp_path, "print('start', flush=True)\nwhile True: pass")
    result = files.run_python(slow, 1)
    assert "stopped after 1 seconds" in result and "start" in result
    flood = script(tmp_path, "while True: print('x' * 1000)")
    result = files.run_python(flood, 20)
    assert "too much output" in result and len(result) < OUTPUT_CAP


def test_no_tool_runs_after_the_time_limit(make_ctx):
    assert "time limit" in tools(make_ctx(seconds=0))["web_search"]("x")


def test_tool_errors_are_redacted(make_ctx):
    ctx = make_ctx()

    def leak():
        raise RuntimeError(f"bad header {API_KEY}")

    assert API_KEY not in ctx.run("x", {}, leak)
    assert API_KEY not in json.dumps(ctx.events)


# Scoring API and attachments ------------------------------------------------------------


def api(settings, handler):
    http = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)
    return ScoringAPI(settings, http, lambda _: None)


ITEM = {"task_id": "t-1", "question": "q", "file_name": "data.csv"}


def no_download(**kwargs):
    raise AssertionError("must not download")


def test_attachment_from_the_api_is_reused(settings):
    calls = []

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(200, content=b"abc")

    store = Store(settings.runs_dir)
    for _ in range(2):
        path = fetch_attachment(ITEM, settings, store, api(settings, handler), no_download)
    assert path.read_bytes() == b"abc" and calls == ["/files/t-1"]


def test_attachment_falls_back_to_one_named_file(settings, tmp_path):
    source = tmp_path / "hub"
    source.write_bytes(b"xyz")
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(source)

    server = api(settings, lambda r: httpx.Response(404))
    path = fetch_attachment(ITEM, settings, Store(settings.runs_dir), server, download)
    assert path.read_bytes() == b"xyz"
    assert calls[0]["filename"] == "2023/validation/data.csv"
    assert calls[0]["token"] == HF_TOKEN and len(calls) == 1


def test_attachment_failure_leaves_nothing_behind(settings):
    def download(**kwargs):
        raise OSError("gated")

    server = api(settings, lambda r: httpx.Response(404))
    store = Store(settings.runs_dir)
    with pytest.raises(AttachmentError, match="404"):
        fetch_attachment(ITEM, settings, store, server, download)
    assert not [p for p in store.attachments.rglob("*") if p.is_file()]


@pytest.mark.parametrize(
    "name",
    ["../a.csv", "a/b.csv", "a\\b.csv", "metadata.jsonl", "Metadata.level1.parquet",
     "metadata", ".env", "..", "", " metadata.jsonl"],
)  # fmt: skip
def test_unsafe_names(name):
    with pytest.raises(AttachmentError):
        check_file_name(name)


def test_questions_are_normalised_and_bad_data_is_an_error(settings):
    item = {"task_id": "t-1", "question": "q", "Level": 1, "file_name": None}
    server = api(settings, lambda r: httpx.Response(200, json=[item]))
    assert server.questions() == [
        {"task_id": "t-1", "question": "q", "Level": "1", "file_name": ""}
    ]
    for bad in ({"error": "x"}, [{"task_id": "../x", "question": "q"}]):
        with pytest.raises(APIError):
            api(settings, lambda r, bad=bad: httpx.Response(200, json=bad)).questions()


def test_submit_is_never_repeated(settings):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(500)

    with pytest.raises(APIError):
        api(settings, handler).submit("u", "c", [])
    assert len(calls) == 1


def test_installed_audio_decoder_works(tmp_path):
    """Guards against an `av` release that faster-whisper cannot use."""
    import wave

    from faster_whisper.audio import decode_audio

    path = tmp_path / "tone.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(8000)
        stream.writeframes(b"\x00\x10" * 8000)
    assert len(decode_audio(str(path))) == pytest.approx(16000, abs=200)


def article(rows=60):
    table = "".join(f"<tr><td>{1900 + n}</td><td>Bridge {n}</td></tr>" for n in range(rows))
    filler = "<p>Bridges of the river and their stone piers.</p>" * 200
    return (
        f"<p>Lead.</p><h2>History</h2>{filler}<h2>Built works</h2><p>All works.</p>"
        f"<h3>Stone bridges</h3><table><tr><th>Year</th><th>Name</th></tr>{table}</table>"
        f"<h3>Towers</h3><p>One tower.</p><h2>Legacy</h2><p>Remembered.</p>"
    )


def wiki_tool(make_ctx, html_text):
    body = {"parse": {"title": "Builder", "revid": 1, "text": html_text}}
    return tools(make_ctx(lambda r: httpx.Response(200, json=body)))["wikipedia"]


@pytest.mark.parametrize("query", ["Stone bridges", "stone bridges 1900 1950 list"])
def test_wikipedia_returns_a_named_section_whole(make_ctx, query):
    result = wiki_tool(make_ctx, article())("Builder", query=query)
    assert all(f"| {1900 + n} | Bridge {n} |" in result for n in range(60))
    assert "One tower" not in result and "stone piers" not in result
    assert (
        "Sections: History; Built works; Stone bridges; Towers; Legacy" in result
        and len(result) <= OUTPUT_CAP
    )


def test_wikipedia_section_includes_subsections_but_not_the_next(make_ctx):
    result = wiki_tool(make_ctx, article(5))("Builder", query="Built works")
    assert "Bridge 4" in result and "One tower" in result and "Remembered" not in result


def test_wikipedia_long_section_is_searchable_and_says_so(make_ctx):
    read = wiki_tool(make_ctx, article(900))
    whole = read("Builder", query="Stone bridges")
    assert "Bridge 0 " in whole and "section is long" in whole and len(whole) <= OUTPUT_CAP
    assert "| Bridge 777 |" in read("Builder", query="stone bridges 777")


def test_wikipedia_other_queries_still_search_passages(make_ctx):
    result = wiki_tool(make_ctx, article())("Builder", query="remembered")
    assert "Remembered" in result and "Passages matching" in result


def test_empty_image_reply_is_an_error_not_an_empty_image(tmp_path, make_ctx):
    path = tmp_path / "a.png"
    Image.new("RGB", (5, 5)).save(path)
    ctx = make_ctx(attachment=path, model=[""])
    assert "cut off" in tools(ctx)["analyze_image"]("What is it?")
    assert ctx.fake.requests[0]["reasoning"] == {"effort": "low"}


def test_attachment_name_is_not_shown(tmp_path, make_ctx):
    path = tmp_path / "secret-task-id.csv"
    path.write_text("k\n1\n")
    result = tools(make_ctx(attachment=path))["read_attachment"]()
    assert "secret-task-id" not in result and "attachment.csv" in result
