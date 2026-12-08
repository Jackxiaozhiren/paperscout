"""Rate limiting: arXiv's 3-second rule and retry semantics under a fake clock."""

from __future__ import annotations

import pytest

from paperscout.config import ARXIV_MIN_INTERVAL_SECONDS, Settings
from paperscout.ratelimit import FakeClock, RetryPolicy, TokenBucket


def test_first_call_does_not_sleep(clock: FakeClock) -> None:
    bucket = TokenBucket(min_interval=3.0, clock=clock)
    assert bucket.acquire() == 0.0
    assert clock.sleeps == []


def test_second_call_waits_exactly_the_interval(clock: FakeClock) -> None:
    bucket = TokenBucket(min_interval=3.0, clock=clock)
    bucket.acquire()
    waited = bucket.acquire()
    assert waited == pytest.approx(3.0)
    assert clock.sleeps == [pytest.approx(3.0)]


def test_third_call_waits_less_when_time_has_passed(clock: FakeClock) -> None:
    bucket = TokenBucket(min_interval=3.0, clock=clock)
    bucket.acquire()
    clock.sleep(1.0)
    waited = bucket.acquire()
    assert waited == pytest.approx(2.0)
    assert clock.total_slept == pytest.approx(3.0)


def test_jitter_is_deterministic_and_bounded(clock: FakeClock) -> None:
    bucket = TokenBucket(min_interval=3.0, clock=clock, jitter=0.2)
    bucket.acquire()
    waits = []
    for _ in range(3):
        waits.append(bucket.acquire())
    assert all(0 <= wait <= 3.6 for wait in waits)
    other = TokenBucket(min_interval=3.0, clock=FakeClock(), jitter=0.2)
    other.acquire()
    assert other.acquire() == pytest.approx(waits[0])


@pytest.mark.parametrize("interval", [-1.0])
def test_negative_interval_rejected(interval: float, clock: FakeClock) -> None:
    with pytest.raises(ValueError):
        TokenBucket(min_interval=interval, clock=clock)


def test_arxiv_interval_cannot_be_configured_below_three(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAPERSCOUT_ARXIV_MIN_INTERVAL", "0.5")
    settings = Settings.from_env(offline=True)
    assert settings.arxiv_min_interval >= ARXIV_MIN_INTERVAL_SECONDS
    assert ARXIV_MIN_INTERVAL_SECONDS == 3.0


def test_retry_after_takes_precedence() -> None:
    policy = RetryPolicy(attempts=4, base_delay=1.0, max_delay=30.0)
    assert policy.delay(1) == 1.0
    assert policy.delay(2) == 2.0
    assert policy.delay(3) == 4.0
    assert policy.delay(1, retry_after=7.5) == 7.5
    assert policy.delay(1, retry_after=999) == 30.0


def test_retry_policy_rejects_zero_attempt() -> None:
    with pytest.raises(ValueError):
        RetryPolicy().delay(0)
