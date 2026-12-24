"""Budget guard. Money is reserved before every call, so parallel calls cannot overshoot."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass


class LimitReached(Exception):
    """A question or run limit was hit; the caller should ask for a final answer."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"limit reached: {reason}")
        self.reason = reason


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost: float = 0.0

    def add(self, other: Usage) -> None:
        self.calls += other.calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cached_tokens += other.cached_tokens
        self.cost += other.cost

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


class RunBudget:
    """Spending across the whole run, including earlier interrupted sessions."""

    def __init__(
        self,
        limit: float,
        spent: Usage | None = None,
        on_change: Callable[[Usage], None] | None = None,
    ) -> None:
        self.limit = limit
        self.spent = spent or Usage()
        self._reserved = 0.0
        self._on_change = on_change
        self._lock = threading.Lock()

    @property
    def available(self) -> float:
        with self._lock:
            return self.limit - self.spent.cost - self._reserved

    def reserve(self, amount: float) -> bool:
        with self._lock:
            if self.spent.cost + self._reserved + amount > self.limit:
                return False
            self._reserved += amount
            return True

    def release(self, amount: float) -> None:
        with self._lock:
            self._reserved = max(0.0, self._reserved - amount)

    def settle(self, reserved: float, usage: Usage) -> None:
        with self._lock:
            self._reserved = max(0.0, self._reserved - reserved)
            self.spent.add(usage)
            if self._on_change:
                self._on_change(self.spent)


class QuestionBudget:
    """Money and time for one question, shared by both attempts and the verifier."""

    def __init__(
        self,
        run: RunBudget,
        limit_usd: float,
        limit_seconds: float,
        final_hold: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.run = run
        self.limit_usd = limit_usd
        self.final_hold = final_hold
        self.used = Usage()
        self.trace: Callable[..., None] = lambda event, **data: None
        self._clock = clock
        self._started = clock()
        self._limit_seconds = limit_seconds
        self._hold = 0.0
        self._pending = 0.0

    @property
    def elapsed(self) -> float:
        return self._clock() - self._started

    @property
    def seconds_left(self) -> float:
        return self._limit_seconds - self.elapsed

    @property
    def usd_left(self) -> float:
        return self.limit_usd - self.used.cost - self._hold - self._pending

    def hold_final(self) -> bool:
        """Set aside the price of one forced final answer."""
        if self._hold:
            return True
        if self.usd_left < self.final_hold or not self.run.reserve(self.final_hold):
            return False
        self._hold = self.final_hold
        return True

    def release_final(self) -> None:
        self.run.release(self._hold)
        self._hold = 0.0

    def reserve(self, amount: float, final: bool = False) -> None:
        """Reserve ``amount`` or raise. A final call may use the hold and overrun the clock."""
        if final:
            self.release_final()
        elif self.seconds_left <= 0:
            raise LimitReached("time")
        if amount > self.usd_left:
            raise LimitReached("question budget")
        if not self.run.reserve(amount):
            raise LimitReached("run budget")
        self._pending += amount

    def settle(self, reserved: float, usage: Usage) -> None:
        self._pending = max(0.0, self._pending - reserved)
        self.used.add(usage)
        self.run.settle(reserved, usage)
