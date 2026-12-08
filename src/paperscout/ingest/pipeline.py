"""Multi-source ingest with PRISMA accounting and a per-query cache.

PRISMA is used the way a systematic review uses it, but with honest accounting for a
*scouting* run: identification comes from N sources, duplicates are removed by identifier
and title fingerprint, and records without a deterministic identifier are counted as
excluded from citation. Nothing is silently dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from paperscout.config import Settings
from paperscout.errors import OfflineError, PaperScoutError, RateLimited
from paperscout.models import PaperRecord, SearchQuery
from paperscout.ratelimit import Clock, SystemClock, TokenBucket
from paperscout.sources.arxiv import ArxivClient
from paperscout.sources.base import SourceFetch, SourceProtocol
from paperscout.sources.local_openreview import LocalOpenReviewAdapter
from paperscout.sources.openalex import OpenAlexClient
from paperscout.sources.semanticscholar import SemanticScholarClient
from paperscout.storage.dedupe import deduplicate
from paperscout.storage.library import Library

__all__ = ["PrismaCounts", "ScoutEngine", "ScoutResult", "SourceStat"]


@dataclass(frozen=True)
class PrismaCounts:
    """PRISMA-style flow for one scouting run."""

    identified: int = 0
    duplicates_removed: int = 0
    screened: int = 0
    excluded_no_identifier: int = 0
    included: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "identified": self.identified,
            "duplicates_removed": self.duplicates_removed,
            "screened": self.screened,
            "excluded_no_identifier": self.excluded_no_identifier,
            "included": self.included,
        }


@dataclass(frozen=True)
class SourceStat:
    source: str
    fetched: int = 0
    kept: int = 0
    skipped: bool = False
    detail: str | None = None


@dataclass
class ScoutResult:
    query: SearchQuery
    query_hash: str
    records: list[PaperRecord]
    prisma: PrismaCounts
    sources: list[SourceStat] = field(default_factory=list)
    cache_hit: bool = False
    warnings: list[str] = field(default_factory=list)
    inserted: int = 0
    updated: int = 0

    @property
    def citable(self) -> list[PaperRecord]:
        """Only records a report may cite (deterministic identifier present)."""
        return [record for record in self.records if record.verifiable]

    def as_dict(self) -> dict[str, Any]:
        return {
            "query": self.query.text,
            "query_hash": self.query_hash,
            "cache_hit": self.cache_hit,
            "prisma": self.prisma.as_dict(),
            "sources": [stat.__dict__ for stat in self.sources],
            "warnings": self.warnings,
            "records": [record.to_dict() for record in self.records],
        }


def default_sources(
    settings: Settings,
    *,
    clock: Clock | None = None,
    include_s2: bool = False,
    include_local: bool = True,
    transport: Any = None,
) -> dict[str, SourceProtocol]:
    """Construct the live source set; local corpus is optional and never fatal."""
    clock = clock or SystemClock()
    sources: dict[str, SourceProtocol] = {}
    if not settings.offline:
        sources["openalex"] = OpenAlexClient(settings, clock=clock, transport=transport)
        sources["arxiv"] = ArxivClient(settings, clock=clock, transport=transport)
        if include_s2 or settings.s2_api_key:
            sources["semantic_scholar"] = SemanticScholarClient(settings, clock=clock, transport=transport)
    if include_local:
        adapter = LocalOpenReviewAdapter(settings)
        if adapter.available:
            sources["openreview_local"] = adapter
    return sources


class ScoutEngine:
    """Fetch -> normalise -> de-duplicate -> persist, with cache short-circuit."""

    def __init__(
        self,
        library: Library,
        settings: Settings,
        *,
        sources: dict[str, SourceProtocol] | None = None,
        clock: Clock | None = None,
        cache_ttl_hours: float = 24 * 7,
    ) -> None:
        self.library = library
        self.settings = settings
        self.clock = clock or SystemClock()
        self.sources = sources if sources is not None else default_sources(settings, clock=self.clock)
        self.cache_ttl_hours = cache_ttl_hours

    def run(self, query: SearchQuery, *, refresh: bool = False) -> ScoutResult:
        if not refresh:
            cached = self._from_cache(query)
            if cached is not None:
                return cached
        warnings: list[str] = []
        fetches: list[SourceFetch] = []
        stats: list[SourceStat] = []
        for name in query.sources or tuple(self.sources):
            source = self.sources.get(name)
            if source is None and name == "semantic_scholar":
                # Explicitly requested: build it on demand (shared pool is allowed, it is
                # simply slower). Without this, `--sources semantic_scholar` would be a
                # silent no-op unless an API key happened to be present.
                source = SemanticScholarClient(self.settings, clock=self.clock)
                self.sources[name] = source
            if source is None:
                warnings.append(f"source {name!r} requested but not configured; skipped")
                stats.append(SourceStat(source=name, skipped=True, detail="not configured"))
                continue
            try:
                fetch = source.search(query)
            except OfflineError:
                warnings.append(f"{name}: offline mode, network source skipped")
                stats.append(SourceStat(source=name, skipped=True, detail="offline"))
                continue
            except RateLimited as exc:
                warnings.append(f"{name}: rate limited (retry_after={exc.retry_after}); partial results only")
                stats.append(SourceStat(source=name, skipped=True, detail="rate limited"))
                continue
            except PaperScoutError as exc:
                warnings.append(f"{name}: {exc}")
                stats.append(SourceStat(source=name, skipped=True, detail=str(exc)))
                continue
            fetches.append(fetch)
            stats.append(
                SourceStat(
                    source=name,
                    fetched=fetch.fetched,
                    kept=len(fetch.records),
                    skipped=fetch.skipped,
                    detail="; ".join(fetch.notes) or fetch.skip_reason,
                )
            )
            if fetch.skipped and fetch.skip_reason:
                warnings.append(f"{name}: skipped ({fetch.skip_reason})")
        raw: list[PaperRecord] = [record for fetch in fetches for record in fetch.records]
        fetched_total = sum(stat.fetched for stat in stats if not stat.skipped)
        unique, removed = deduplicate(raw)
        citable = [record for record in unique if record.verifiable]
        # PRISMA must balance: identified - duplicates = screened. Records rejected by a
        # source-side filter (date window, venue, excluded terms) are reported separately
        # rather than being folded into `identified`, which would make the flow arithmetic
        # lie (99 identified - 25 duplicates != 23 screened).
        prisma = PrismaCounts(
            identified=len(raw),
            duplicates_removed=removed,
            screened=len(unique),
            excluded_no_identifier=len(unique) - len(citable),
            included=len(citable),
        )
        if fetched_total > len(raw):
            warnings.append(
                f"{fetched_total - len(raw)} record(s) were rejected by source-side filters "
                "(date window, venue, excluded terms) before de-duplication"
            )
        upsert = self.library.upsert(unique)
        if unique:
            self.library.cache_put(
                query.query_hash,
                {
                    "ids": [record.canonical_id for record in unique],
                    "prisma": prisma.as_dict(),
                    "sources": [stat.__dict__ for stat in stats],
                    "warnings": warnings,
                },
            )
        self.library.record_run(
            "scout",
            {
                "query": query.model_dump(mode="json"),
                "query_hash": query.query_hash,
                "prisma": prisma.as_dict(),
                "sources": [stat.__dict__ for stat in stats],
            },
        )
        return ScoutResult(
            query=query,
            query_hash=query.query_hash,
            records=unique,
            prisma=prisma,
            sources=stats,
            cache_hit=False,
            warnings=warnings,
            inserted=upsert.inserted,
            updated=upsert.updated,
        )

    def _from_cache(self, query: SearchQuery) -> ScoutResult | None:
        payload = self.library.cache_get(query.query_hash, ttl_hours=self.cache_ttl_hours)
        if not payload:
            return None
        ids = [str(cid) for cid in payload.get("ids", [])]
        records = [record for cid in ids if (record := self.library.get(cid)) is not None]
        if not records:
            return None
        prisma_payload = payload.get("prisma", {})
        prisma = PrismaCounts(
            identified=int(prisma_payload.get("identified", len(records))),
            duplicates_removed=int(prisma_payload.get("duplicates_removed", 0)),
            screened=int(prisma_payload.get("screened", len(records))),
            excluded_no_identifier=int(prisma_payload.get("excluded_no_identifier", 0)),
            included=int(prisma_payload.get("included", len(records))),
        )
        stats = [SourceStat(**stat) for stat in payload.get("sources", [])]
        return ScoutResult(
            query=query,
            query_hash=query.query_hash,
            records=records,
            prisma=prisma,
            sources=stats,
            cache_hit=True,
            warnings=list(payload.get("warnings", [])),
        )


def ingest(
    query: SearchQuery,
    *,
    library: Library,
    settings: Settings,
    clock: Clock | None = None,
    refresh: bool = False,
) -> ScoutResult:
    """Convenience wrapper used by the service layer."""
    engine = ScoutEngine(library, settings, clock=clock or SystemClock())
    return engine.run(query, refresh=refresh)


def bucket_for(interval: float, clock: Clock) -> TokenBucket:  # pragma: no cover - re-export helper
    return TokenBucket(min_interval=interval, clock=clock)
