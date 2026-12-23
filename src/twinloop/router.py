"""Choose tools and a generic strategy note from the file extension and URLs. No LLM."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePath

from .tools.files import AUDIO, DELIMITED, IMAGES, SHEETS

WEB = ("web_search", "read_page", "wikipedia")
SEARCH = ("web_search", "read_page")

ROUTES: dict[str, tuple[tuple[str, ...], str]] = {
    "text_only": (
        WEB,
        "First decide whether the question can be solved by reasoning or Python alone. "
        "Otherwise look for a primary source.",
    ),
    "web": (
        WEB,
        "The question names a web address. Read it first, with a query for long pages.",
    ),
    "video": (
        ("youtube_transcript", *WEB),
        "Read the transcript first. If the answer depends on what is shown rather than said, "
        "look for written descriptions of the video.",
    ),
    "image": (
        ("analyze_image", *SEARCH),
        "Ask for a full transcription or description of the image first, then narrower "
        "questions. Check any reading that the answer depends on with a second question.",
    ),
    "audio": (
        ("transcribe_audio", "read_attachment", *SEARCH),
        "Transcribe the audio, then answer from the transcript.",
    ),
    "spreadsheet": (
        ("read_attachment", "load_table", *SEARCH),
        "Look at the sheets and columns first, then compute with pandas. Check for total rows, "
        "blank cells and mixed types before adding up.",
    ),
    "code": (
        ("read_attachment", "run_attached_python", *SEARCH),
        "Read the script, run it, and check that the output agrees with the code.",
    ),
    "document": (
        ("read_attachment", *SEARCH),
        "Read the attachment first, with a query for long files.",
    ),
}

_URL = re.compile(r"https?://[^\s<>\"')\]]+|\bwww\.[^\s<>\"')\]]+", re.IGNORECASE)
_VIDEO = re.compile(r"(?:^|[/.])(?:youtube(?:-nocookie)?\.com|youtu\.be)(?:[/:?]|$)", re.IGNORECASE)


@dataclass(frozen=True)
class Route:
    category: str
    tools: tuple[str, ...]
    note: str


def classify(question: str, file_name: str = "") -> str:
    if file_name:
        suffix = PurePath(file_name).suffix.lower()
        if suffix in IMAGES:
            return "image"
        if suffix in AUDIO:
            return "audio"
        if suffix in SHEETS or suffix in DELIMITED:
            return "spreadsheet"
        return "code" if suffix == ".py" else "document"
    urls = _URL.findall(question)
    if any(_VIDEO.search(url) for url in urls):
        return "video"
    return "web" if urls else "text_only"


def route(question: str, file_name: str = "") -> Route:
    category = classify(question, file_name)
    tools, note = ROUTES[category]
    return Route(category, tools, note)
