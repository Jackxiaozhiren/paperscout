"""Rate limiting and backoff that can be tested without sleeping.

Two separate concerns live here:

* :class:`TokenBucket` enforces a *minimum interval between request starts*. arXiv's
  terms set this at 3 s; the default policy is not configurable below that.
* :class:`RetryPolicy` decides how long to wait after a 429/5xx, preferring the
  server's ``Retry-After`` header when present.

Both take a :class:`Clock`, so unit tests drive time deterministically and assert on the
*actual* wait sequence rather than on wall-clock durations.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Protocol

__all__ = ["Clock", "FakeClock", "RetryPolicy", "SystemClock", "TokenBucket"]


class Clock(Protocol):
    """Minimal clock interface: monotonic seconds plus a sleep that advances it."""

    def monotonic(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


class SystemClock:
    """Real time."""

    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


class FakeClock:
    """Deterministic clock: ``sleep`` records and advances virtual time."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = start
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self._now

    def sleep(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("cannot sleep negative time")
        self.sleeps.append(seconds)
        self._now += seconds

    @property
    def total_slept(self) -> float:
        return sum(self.sleeps)


@dataclass
class TokenBucket:
    """Minimum-interval gate (a token bucket with capacity 1 and no burst)."""

    min_interval: float
    clock: Clock
    jitter: float = 0.0
    _last: float | None = None
    _rng: random.Random = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.min_interval < 0:
            raise ValueError("min_interval must be >= 0")
        if not 0.0 <= self.jitter < 1.0:
            raise ValueError("jitter must be in [0, 1)")
        self._rng = random.Random(0xC0FFEE)

    def acquire(self) -> float:
        """Block until a request may start; return the seconds actually waited."""
        now = self.clock.monotonic()
        if self._last is None:
            self._last = now
            return 0.0
        target = self._last + self.min_interval
        if self.jitter:
            target += self._rng.uniform(0.0, self.jitter * self.min_interval)
        wait = max(0.0, target - now)
        if wait > 0:
            self.clock.sleep(wait)
            now = self.clock.monotonic()
        self._last = now
        return wait


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff with ``Retry-After`` precedence."""

    attempts: int = 4
    base_delay: float = 1.0
    max_delay: float = 30.0
    respect_retry_after: bool = True

    def delay(self, attempt: int, retry_after: float | None = None) -> float:
        """Seconds to wait before retry ``attempt`` (1-based)."""
        if attempt < 1:
            raise ValueError("attempt is 1-based")
        if retry_after is not None and self.respect_retry_after:
            return min(max(retry_after, 0.0), self.max_delay)
        return min(self.base_delay * float(2 ** (attempt - 1)), self.max_delay)
