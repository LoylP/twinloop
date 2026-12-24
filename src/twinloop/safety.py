"""Contamination filter, network guard, untrusted-text wrapping and agent code checks."""

from __future__ import annotations

import ast
import ipaddress
import os
import re
import socket
import time
import unicodedata
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote, urljoin, urlsplit

import httpx
from smolagents.local_python_executor import (
    InterpreterError,
    LocalPythonExecutor,
    nodunder_getattr,
)

# --- Contamination ----------------------------------------------------------------------

BLOCKED_HOSTS = ("huggingface.co", "hf.space", "hf.co")
_BLOCKED_HOST = re.compile(
    r"(?<![a-z0-9-])(?:" + "|".join(re.escape(h) for h in BLOCKED_HOSTS) + r")(?![a-z0-9-]|\.[a-z])"
)
_GAIA = re.compile(
    r"gaia[-_ ]benchmark(?![-_ ]stars?\b)"
    r"|\bgaia\b[^.\n]{0,60}\bbenchmark\b(?!\s+stars?\b)"
    r"|\bbenchmark\b[^.\n]{0,60}\bgaia\b"
    r"|\bgaia\b[^\n]{0,80}\bgeneral ai assistants?\b"
    r"|\bgeneral ai assistants?\b[^\n]{0,80}\bgaia\b",
    re.IGNORECASE,
)
_LISTING = re.compile(
    r"\b(?:data ?sets?|validation (?:set|split)|test (?:set|split)|answers?|solutions?"
    r"|ground[- ]truth|metadata\.(?:jsonl|parquet)|task_id|leaderboard)\b",
    re.IGNORECASE,
)
SHINGLE = 12
SHINGLE_SHARE = 0.5
MIN_WORDS = 6


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def is_blocked_url(url: str) -> bool:
    """True for blocked hosts, including mirrors and archives that carry them in the URL."""
    decoded = url
    for _ in range(3):
        decoded = unquote(decoded)
    return bool(_BLOCKED_HOST.search(decoded.casefold()))


def contains_question(text: str, question: str) -> bool:
    """True when at least half of the question's 12-word shingles occur in ``text``."""
    wanted, found = _words(question), _words(text)
    if len(wanted) < MIN_WORDS:
        return False
    size = min(SHINGLE, len(wanted))
    shingles = {tuple(wanted[i : i + size]) for i in range(len(wanted) - size + 1)}
    present = {tuple(found[i : i + size]) for i in range(len(found) - size + 1)}
    return len(shingles & present) >= SHINGLE_SHARE * len(shingles)


def contamination(url: str, title: str, text: str, question: str) -> str | None:
    """Return the reason a result must be dropped, or None when it is clean."""
    if is_blocked_url(url):
        return "blocked host"
    combined = f"{unquote(url)}\n{title}\n{text}"
    if _GAIA.search(combined) and _LISTING.search(combined):
        return "mentions the benchmark and its data"
    if contains_question(f"{title}\n{text}", question):
        return "contains the question text"
    return None


# --- Network ----------------------------------------------------------------------------

MAX_DOWNLOAD = 10 * 1024 * 1024
MAX_REDIRECTS = 5
USER_AGENT = "Mozilla/5.0 (compatible; research-agent/0.1)"


class UnsafeURL(Exception):
    """The address is not allowed."""


class ContaminatedURL(UnsafeURL):
    """The address belongs to a source that may hold leaked answers."""


class FetchError(Exception):
    """The download failed for an ordinary reason."""


def _is_public(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address.split("%")[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        embedded = ip.ipv4_mapped or ip.sixtofour
        if embedded is not None:
            ip = embedded
        elif ip in ipaddress.ip_network("64:ff9b::/96"):
            ip = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return ip.is_global and not ip.is_multicast


def check_public_url(url: str) -> None:
    """Raise unless ``url`` is http(s) and every address it resolves to is public."""
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError:
        raise UnsafeURL("malformed URL") from None
    if parts.scheme not in ("http", "https") or not host:
        raise UnsafeURL("only http and https URLs are allowed")
    default_port = 443 if parts.scheme == "https" else 80
    try:
        found = socket.getaddrinfo(host, port or default_port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        raise FetchError(f"could not resolve {host}") from None
    if not found or not all(_is_public(str(item[4][0])) for item in found):
        raise UnsafeURL("private, loopback and link-local addresses are not allowed")


def _check_peer(response: httpx.Response) -> None:
    """Check the address actually connected to, which defeats DNS rebinding."""
    stream = response.extensions.get("network_stream")
    peer = stream.get_extra_info("server_addr") if stream else None
    if peer and not _is_public(str(peer[0])):
        raise UnsafeURL("private, loopback and link-local addresses are not allowed")


@dataclass(frozen=True)
class Download:
    url: str
    content: bytes
    content_type: str
    charset: str | None


def fetch_public(http: httpx.Client, url: str, timeout: float = 40.0) -> Download:
    """GET a public URL, re-checking the address after every redirect. Capped at 10 MB."""
    deadline = time.monotonic() + timeout
    for _ in range(MAX_REDIRECTS + 1):
        if is_blocked_url(url):
            raise ContaminatedURL(url)
        check_public_url(url)
        with http.stream(
            "GET",
            url,
            headers={"User-Agent": USER_AGENT, "Accept-Language": "en"},
            follow_redirects=False,
            timeout=httpx.Timeout(min(15.0, timeout)),
        ) as response:
            _check_peer(response)
            if response.is_redirect:
                url = urljoin(url, response.headers["location"])
                continue
            if response.status_code != 200:
                raise FetchError(f"HTTP {response.status_code}")
            content = bytearray()
            for chunk in response.iter_bytes():
                content += chunk
                if len(content) > MAX_DOWNLOAD:
                    raise FetchError("file is larger than 10 MB")
                if time.monotonic() > deadline:
                    raise FetchError("download timed out")
            kind = response.headers.get("content-type", "").split(";")[0].strip().lower()
            return Download(url, bytes(content), kind, response.charset_encoding)
    raise FetchError("too many redirects")


# --- Untrusted text ---------------------------------------------------------------------


def wrap_untrusted(text: str, source: str) -> str:
    """Delimit outside text and defuse any copy of the delimiters inside it."""
    body = re.sub(r"<(/?)untrusted", r"<\1 untrusted", text, flags=re.IGNORECASE)
    label = re.sub(r'[\r\n"<>]', " ", source)[:200]
    return f'<untrusted source="{label}">\n{body}\n</untrusted>'


# --- Agent code -------------------------------------------------------------------------

AGENT_IMPORTS = [
    "math", "statistics", "re", "datetime", "collections",
    "itertools", "json", "pandas", "numpy",
]  # fmt: skip

# pandas and numpy can open files and URLs by themselves, which would bypass every other rule.
_FORBIDDEN_NAME = re.compile(
    r"read_\w+|ExcelFile|ExcelWriter|HDFStore"
    r"|to_(?:csv|excel|json|html|xml|latex|parquet|pickle|feather|hdf|sql|stata|orc|clipboard"
    r"|gbq|iceberg|markdown)"
    r"|load|loadtxt|genfromtxt|fromfile|fromregex|tofile|save|savez|savez_compressed|savetxt"
    r"|memmap|open_memmap|DataSource|dump|eval|query"
)
_HELP = (
    "is not available. Reading and writing files or URLs from code is disabled: use the tools "
    "(load_table for the attachment) and boolean indexing instead of DataFrame.query"
)


def check_agent_code(code: str) -> None:
    """Reject file and network access through pandas or numpy before the code runs."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return  # the executor reports syntax errors itself
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Attribute):
            names = [node.attr]
        elif isinstance(node, ast.ImportFrom):
            names = [alias.name for alias in node.names]
            if "*" in names:
                raise InterpreterError("Wildcard imports are not allowed; import names one by one")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # df.agg("to_csv", ...) looks a method up by name.
            names = [node.value] if node.value.startswith("to_") else []
        for name in names:
            if _FORBIDDEN_NAME.fullmatch(name):
                raise InterpreterError(f"'{name}' {_HELP}")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "to_string"
            and (node.args or any(k.arg in ("buf", None) for k in node.keywords))
        ):
            raise InterpreterError("to_string may only be called without a target file")


def _guarded_getattr(obj: Any, name: str, *default: Any) -> Any:
    if _FORBIDDEN_NAME.fullmatch(str(name)) or name == "to_string":
        raise InterpreterError(f"'{name}' {_HELP}")
    return nodunder_getattr(obj, name, *default)


MAX_ERROR = 2_000
MAX_ECHO = 2_000


class GuardedExecutor(LocalPythonExecutor):
    """The local executor with the exact import list from the spec and no file access."""

    def __init__(self, max_print_outputs_length: int) -> None:
        super().__init__(
            AGENT_IMPORTS,
            max_print_outputs_length=max_print_outputs_length,
            additional_functions={"getattr": _guarded_getattr},
            # The library's timeout cannot stop a running thread; it only discards the result
            # once the code has finished. Each tool enforces its own timeout instead, and the
            # interpreter caps operations and loop iterations.
            timeout_seconds=None,
        )
        self.authorized_imports = list(AGENT_IMPORTS)

    def __call__(self, code_action: str) -> Any:
        self.state.pop("_print_outputs", None)
        check_agent_code(code_action)
        try:
            result = super().__call__(code_action)
        except InterpreterError as exc:
            if len(str(exc)) <= MAX_ERROR:
                raise
            raise InterpreterError(str(exc)[:MAX_ERROR] + " [cut]") from exc
        # The library would echo up to 20,000 characters of the last expression.
        if not result.is_final_answer and len(shown := str(result.output)) > MAX_ECHO:
            result.output = shown[:MAX_ECHO] + " [cut; print what you need]"
        return result


# --- Subprocess environment ---------------------------------------------------------------


def clean_environment(home: str) -> dict[str, str]:
    """Build a child environment from an allow list, so no key or token can slip in."""
    env = {
        name: os.environ[name] for name in ("LANG", "LC_ALL", "SYSTEMROOT") if name in os.environ
    }
    return env | {"PATH": os.defpath, "HOME": home, "TMPDIR": home, "PYTHONIOENCODING": "utf-8"}
