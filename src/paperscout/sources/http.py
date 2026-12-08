"""HTTP transport with mandatory throttling, backoff and an offline kill-switch.

The client is the only component that touches the network. It takes an injected
``httpx`` transport so every unit test replays recorded fixtures with zero sockets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import httpx

from paperscout.config import Settings
from paperscout.errors import OfflineError, RateLimited, SourceError
from paperscout.ratelimit import Clock, RetryPolicy, SystemClock, TokenBucket

__all__ = ["HttpClient", "HttpResponse", "Transport"]

Transport = httpx.BaseTransport


@dataclass(frozen=True)
class HttpResponse:
    """Small, source-agnostic view over an HTTP response."""

    status: int
    headers: dict[str, str]
    text: str
    url: str

    def json(self) -> Any:
        try:
            return json.loads(self.text)
        except json.JSONDecodeError as exc:
            raise SourceError("http", f"invalid JSON from {self.url}") from exc


@dataclass
class HttpClient:
    """Throttled GET with bounded retries.

    ``request_log`` records ``(url, wait_seconds, status)`` for every attempt, which the
    CLI surfaces in ``--verbose`` mode and tests assert on directly.
    """

    source: str
    settings: Settings
    bucket: TokenBucket
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    clock: Clock = field(default_factory=SystemClock)
    transport: Transport | None = None
    request_log: list[tuple[str, float, int]] = field(default_factory=list)
    _client: httpx.Client | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.settings.offline:
            return
        headers = {
            "User-Agent": self.settings.user_agent,
            "Accept-Encoding": "gzip, deflate",
        }
        self._client = httpx.Client(
            timeout=httpx.Timeout(self.settings.http_timeout),
            headers=headers,
            follow_redirects=True,
            transport=self.transport,
        )

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> HttpClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def request_count(self) -> int:
        return len(self.request_log)

    def get(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> HttpResponse:
        if self.settings.offline or self._client is None:
            raise OfflineError(f"{self.source}: network disabled (offline mode)")
        last_error: Exception | None = None
        for attempt in range(1, self.retry.attempts + 1):
            wait = self.bucket.acquire()
            try:
                response = self._client.get(url, params=params, headers=headers)
            except httpx.HTTPError as exc:
                last_error = exc
                self.request_log.append((url, wait, 0))
                if attempt == self.retry.attempts:
                    break
                self.clock.sleep(self.retry.delay(attempt))
                continue
            self.request_log.append((url, wait, response.status_code))
            if response.status_code == 429:
                retry_after = _parse_retry_after(response.headers)
                if attempt == self.retry.attempts:
                    raise RateLimited(self.source, retry_after)
                self.clock.sleep(self.retry.delay(attempt, retry_after))
                continue
            if response.status_code in {500, 502, 503, 504}:
                if attempt == self.retry.attempts:
                    raise SourceError(self.source, "server error", response.status_code)
                self.clock.sleep(self.retry.delay(attempt))
                continue
            if response.status_code >= 400:
                raise SourceError(
                    self.source,
                    f"request failed: {response.text[:200]}",
                    response.status_code,
                )
            return HttpResponse(
                status=response.status_code,
                headers={k.lower(): v for k, v in response.headers.items()},
                text=response.text,
                url=str(response.url),
            )
        raise SourceError(self.source, f"transport error: {last_error}")


def _parse_retry_after(headers: httpx.Headers) -> float | None:
    """Seconds from ``Retry-After`` (delta-seconds form only; HTTP-date is ignored)."""
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(raw.strip()))
    except ValueError:
        return None
