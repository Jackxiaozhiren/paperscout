"""Typed error hierarchy.

Every failure mode that a caller might reasonably want to branch on gets a class here,
so the CLI and the MCP server can translate to stable exit codes / JSON error objects
instead of leaking httpx or duckdb internals.
"""

from __future__ import annotations


class PaperScoutError(Exception):
    """Base class for all PaperScout errors."""


class ConfigurationError(PaperScoutError):
    """Environment or argument combination that cannot work (e.g. offline + live source)."""


class OfflineError(PaperScoutError):
    """A network call was attempted while the session is in offline mode."""


class SourceError(PaperScoutError):
    """A bibliographic source returned an unusable response."""

    def __init__(self, source: str, message: str, status: int | None = None) -> None:
        self.source = source
        self.status = status
        super().__init__(f"{source}: {message}" + (f" (HTTP {status})" if status else ""))


class RateLimited(SourceError):
    """HTTP 429 / arXiv throttling. ``retry_after`` is seconds, when the server says."""

    def __init__(self, source: str, retry_after: float | None = None) -> None:
        self.retry_after = retry_after
        super().__init__(source, "rate limited", status=429)


class IdentifierError(PaperScoutError):
    """A record cannot be cited because it lacks a deterministic identifier."""

    def __init__(self, title: str) -> None:
        self.title = title
        super().__init__(f"no deterministic identifier (doi/arxiv/openalex/openreview): {title!r}")


class LLMUnavailable(PaperScoutError):
    """Optional LLM synthesis was requested but no usable endpoint/key is configured."""


class MigrationError(PaperScoutError):
    """Local library schema is older/newer than this build understands."""
