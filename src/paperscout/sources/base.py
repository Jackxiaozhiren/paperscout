"""Source protocol and shared fetch-result type."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from paperscout.models import PaperRecord, SearchQuery
from paperscout.ratelimit import Clock, TokenBucket

__all__ = ["SourceFetch", "SourceProtocol", "make_bucket", "tokenize_query"]


@dataclass
class SourceFetch:
    """Normalised outcome of one source for one query."""

    source: str
    query_hash: str
    records: list[PaperRecord] = field(default_factory=list)
    fetched: int = 0
    notes: list[str] = field(default_factory=list)
    skipped: bool = False
    skip_reason: str | None = None

    @property
    def usable(self) -> int:
        return sum(1 for record in self.records if record.verifiable)


@runtime_checkable
class SourceProtocol(Protocol):
    """Structural interface every bibliographic adapter implements."""

    name: str

    def search(self, query: SearchQuery) -> SourceFetch: ...


def make_bucket(interval: float, clock: Clock) -> TokenBucket:
    return TokenBucket(min_interval=interval, clock=clock)


def tokenize_query(text: str) -> list[str]:
    """Cheap lexical tokenisation shared by local filtering and query expansion."""
    cleaned = "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in text)
    return [token for token in cleaned.split() if len(token) > 2]
