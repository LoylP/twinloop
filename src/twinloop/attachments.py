"""Download a question's attachment: scoring API first, gated dataset second."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from .api import APIError, ScoringAPI
from .config import Settings
from .store import Store, safe_id


class AttachmentError(Exception):
    """The attachment cannot be used."""


def check_file_name(name: str) -> str:
    """Accept one plain file name. Refuse paths and the dataset's answer files."""
    bad = (
        not name
        or name != name.strip()
        or any(char in name for char in "/\\:\0")
        or name.startswith(".")
        or name.casefold().startswith("metadata")
    )
    if bad:
        raise AttachmentError("unsafe attachment name")
    return name


def _from_api(api: ScoringAPI, task_id: str, target: Path) -> None:
    target.write_bytes(api.file(task_id))


def _from_dataset(
    settings: Settings, name: str, target: Path, download: Callable[..., Any]
) -> None:
    if not settings.secrets.hf_token:
        raise AttachmentError("HF_TOKEN is not set")
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        path = download(
            repo_id="gaia-benchmark/GAIA",
            repo_type="dataset",
            filename=f"2023/validation/{name}",
            token=settings.secrets.hf_token,
            cache_dir=folder,
        )
        shutil.copyfile(path, target)


def fetch_attachment(
    question: dict[str, Any],
    settings: Settings,
    store: Store,
    api: ScoringAPI,
    download: Callable[..., Any] = hf_hub_download,
) -> Path | None:
    """Return the local file, or None when the question has no attachment."""
    if not question.get("file_name"):
        return None
    name = check_file_name(question["file_name"])
    folder = store.attachments / safe_id(question["task_id"])
    target = folder / name
    if target.exists():
        return target
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / f".{name}.part"
    try:
        try:
            _from_api(api, question["task_id"], partial)
        except APIError as first:
            try:
                _from_dataset(settings, name, partial, download)
            except Exception as second:
                reason = f"attachment unavailable ({first}; dataset: {type(second).__name__})"
                raise AttachmentError(reason) from second
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return target
