"""Client for the course scoring API."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from typing import Any

import httpx

from .config import Settings
from .store import safe_id

ATTEMPTS = 4


class APIError(Exception):
    """The scoring API did not give a usable response."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class ScoringAPI:
    def __init__(
        self,
        settings: Settings,
        http: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._base = settings.scoring_url
        self._http = http or httpx.Client(follow_redirects=True)
        self._sleep = sleep

    def _get(self, path: str) -> httpx.Response:
        problem, status = "", None
        for attempt in range(ATTEMPTS):
            if attempt:
                self._sleep(2.0 ** (attempt - 1) * random.uniform(0.75, 1.5))  # noqa: S311
            try:
                response = self._http.get(f"{self._base}{path}", timeout=30.0)
            except httpx.TransportError as exc:
                problem, status = type(exc).__name__, None
                continue
            if response.status_code == 200:
                return response
            problem, status = f"HTTP {response.status_code}", response.status_code
            if status != 429 and status < 500:
                break
        raise APIError(f"scoring API: {problem}", status)

    def questions(self) -> list[dict[str, Any]]:
        try:
            data = self._get("/questions").json()
            return [
                {
                    "task_id": safe_id(str(item["task_id"])),
                    "question": str(item["question"]),
                    "Level": str(item.get("Level", "")),
                    "file_name": str(item.get("file_name") or ""),
                }
                for item in data
            ]
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise APIError("scoring API: unexpected /questions format") from exc

    def file(self, task_id: str) -> bytes:
        response = self._get(f"/files/{safe_id(task_id)}")
        if not response.content:
            raise APIError("scoring API: empty file")
        return response.content

    def submit(self, username: str, agent_code: str, answers: list[dict[str, str]]) -> dict:
        """One attempt only: repeating a submission is the user's decision."""
        payload = {"username": username, "agent_code": agent_code, "answers": answers}
        try:
            response = self._http.post(f"{self._base}/submit", json=payload, timeout=120.0)
        except httpx.TransportError as exc:
            raise APIError(f"submit failed: {type(exc).__name__}; it may have arrived") from exc
        if response.status_code != 200:
            detail = response.text[:300]
            raise APIError(f"submit failed: HTTP {response.status_code} {detail}")
        try:
            data = response.json()
        except ValueError as exc:
            raise APIError("submit: the response was not JSON") from exc
        return data if isinstance(data, dict) else {"response": data}
