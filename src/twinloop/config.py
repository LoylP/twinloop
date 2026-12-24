"""Settings and secrets. Secrets are kept out of ``os.environ`` and out of every repr."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path

from dotenv import dotenv_values

MODEL_ID = "deepseek/deepseek-v4.1-flash-1214"
SECRET_NAMES = ("OPENROUTER_API_KEY", "HF_TOKEN")


class ConfigError(Exception):
    """Raised when the environment is not usable."""


@dataclass(frozen=True)
class Secrets:
    openrouter_api_key: str = field(default="", repr=False)
    hf_token: str = field(default="", repr=False)

    def redact(self, text: str) -> str:
        """Replace any secret value that found its way into ``text``."""
        for item in fields(self):
            value = getattr(self, item.name)
            if value:
                text = text.replace(value, "[redacted]")
        return text


@dataclass(frozen=True)
class Settings:
    secrets: Secrets = field(default_factory=Secrets)
    hf_username: str = ""
    agent_code_url: str = ""

    model: str = MODEL_ID
    model_base_url: str = "https://openrouter.ai/api/v1"
    scoring_url: str = "https://agents-course-unit4-scoring.hf.space"
    root: Path = field(default_factory=Path.cwd)

    max_steps: int = 12
    question_usd: float = 0.08
    question_seconds: float = 480.0
    run_usd: float = 1.50

    # Deliberately above the listed price. Used only to reserve money before a call; the
    # amount actually charged comes from the response's `usage.cost`.
    reserve_input_per_million: float = 0.15
    reserve_output_per_million: float = 0.60
    # Money kept back so that a forced final answer is always affordable.
    final_hold_usd: float = 0.02

    solver_max_tokens: int = 16_000
    final_max_tokens: int = 8_000
    verifier_max_tokens: int = 1_500

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    @property
    def readme(self) -> Path:
        return self.root / "README.md"

    def missing_for_run(self) -> list[str]:
        values = (self.secrets.openrouter_api_key, self.secrets.hf_token)
        return [name for name, value in zip(SECRET_NAMES, values, strict=True) if not value]

    def missing_for_submit(self) -> list[str]:
        pairs = (("HF_USERNAME", self.hf_username), ("AGENT_CODE_URL", self.agent_code_url))
        return [name for name, value in pairs if not value]


def _number(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number") from None
    if not 0 < value < float("inf"):
        raise ConfigError(f"{name} must be greater than zero")
    return value


def load_settings(root: Path | None = None, environ: Mapping[str, str] | None = None) -> Settings:
    """Read `.env`, then let real environment variables win. Nothing is exported."""
    root = root or Path.cwd()
    env = {key: value or "" for key, value in dotenv_values(root / ".env").items()}
    env.update({k: v for k, v in (os.environ if environ is None else environ).items() if v})
    return Settings(
        secrets=Secrets(
            openrouter_api_key=env.get("OPENROUTER_API_KEY", "").strip(),
            hf_token=env.get("HF_TOKEN", "").strip(),
        ),
        hf_username=env.get("HF_USERNAME", "").strip(),
        agent_code_url=env.get("AGENT_CODE_URL", "").strip(),
        root=root,
        max_steps=max(1, int(_number(env, "TWINLOOP_MAX_STEPS", 12))),
        question_usd=_number(env, "TWINLOOP_QUESTION_USD", 0.08),
        question_seconds=_number(env, "TWINLOOP_QUESTION_SECONDS", 480),
        run_usd=_number(env, "TWINLOOP_RUN_USD", 1.50),
    )
