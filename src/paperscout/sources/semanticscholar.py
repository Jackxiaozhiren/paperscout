"""Semantic Scholar adapter (optional, key-gated).

S2 adds citation counts and TLDRs for venues OpenAlex indexes poorly (ACL anthology,
workshops). Without an API key it lives on a shared, aggressively throttled pool, so
the adapter is opt-in and never required for the default pipeline.
"""

from __future__ import annotations

from typing import Any

from paperscout.config import Settings
from paperscout.ids import normalize_arxiv_id, normalize_doi
from paperscout.models import PaperRecord, SearchQuery, Source, utcnow
from paperscout.ratelimit import Clock, SystemClock, TokenBucket
from paperscout.sources.base import SourceFetch
from paperscout.sources.http import HttpClient, Transport

__all__ = ["SemanticScholarClient"]

_BASE_URL = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"
_FIELDS = "title,abstract,year,venue,publicationVenue,authors,externalIds,citationCount,referenceCount,url,publicationTypes"


class SemanticScholarClient:
    """Bulk keyword search against the S2 graph API."""

    name = "semantic_scholar"

    def __init__(
        self,
        settings: Settings,
        *,
        clock: Clock | None = None,
        transport: Transport | None = None,
        http: HttpClient | None = None,
    ) -> None:
        self.settings = settings
        self.clock = clock or SystemClock()
        self.http = http or HttpClient(
            source=self.name,
            settings=settings,
            bucket=TokenBucket(min_interval=settings.s2_min_interval, clock=self.clock),
            clock=self.clock,
            transport=transport,
        )

    def search(self, query: SearchQuery) -> SourceFetch:
        result = SourceFetch(source=self.name, query_hash=query.query_hash)
        if not self.settings.s2_api_key:
            result.notes.append("no S2_API_KEY: shared pool, results may be throttled")
        token: str | None = None
        pages = 0
        while len(result.records) < query.limit and pages < 3:
            params: dict[str, str] = {"query": query.text, "fields": _FIELDS}
            if token:
                params["token"] = token
            if query.since or query.until:
                params["year"] = f"{query.since or 1900}-{query.until or 2100}"
            headers = {"x-api-key": self.settings.s2_api_key} if self.settings.s2_api_key else None
            payload = self.http.get(_BASE_URL, params=params, headers=headers).json()
            rows = payload.get("data") or []
            pages += 1
            result.fetched += len(rows)
            for row in rows:
                record = self.parse_paper(row)
                if record is None:
                    continue
                if query.venues and not self._venue_match(record, query):
                    continue
                if any(term.lower() in f"{record.title} {record.abstract}".lower() for term in query.exclude_terms):
                    continue
                result.records.append(record)
                if len(result.records) >= query.limit:
                    break
            token = payload.get("token")
            if not token or not rows:
                break
        return result

    @staticmethod
    def _venue_match(record: PaperRecord, query: SearchQuery) -> bool:
        from paperscout.venues import normalize_venue

        venue = normalize_venue(record.venue)
        return any(normalize_venue(wanted) in venue for wanted in query.venues if wanted)

    def parse_paper(self, row: dict[str, Any]) -> PaperRecord | None:
        title = " ".join((row.get("title") or "").split())
        if not title:
            return None
        external = row.get("externalIds") or {}
        publication_venue = (row.get("publicationVenue") or {}).get("name")
        authors = [author.get("name", "") for author in row.get("authors") or []]
        return PaperRecord(
            doi=normalize_doi(external.get("DOI")),
            arxiv_id=normalize_arxiv_id(external.get("ArXiv")),
            title=title,
            authors=[name for name in authors if name],
            year=row.get("year"),
            venue=publication_venue or row.get("venue") or None,
            abstract=" ".join((row.get("abstract") or "").split()),
            citation_count=int(row.get("citationCount") or 0),
            url=row.get("url"),
            source=Source.SEMANTIC_SCHOLAR,
            concepts=list(row.get("publicationTypes") or []),
            fetched_at=utcnow(),
        )
