"""OpenAlex adapter (primary source).

OpenAlex is the backbone because it is the only free source that gives, in one call,
a DOI, an abstract, a venue, a citation count and the outbound reference list. The
client supports the polite pool (mailto or API key), honours ``Retry-After`` on 429,
and exposes both directions of the citation graph.

Downloads are capped per query; PaperScout is a *scouting* tool, not a crawler.
"""

from __future__ import annotations

from typing import Any

from paperscout.config import Settings
from paperscout.errors import SourceError
from paperscout.ids import extract_openalex_id, normalize_arxiv_id, normalize_doi
from paperscout.models import PaperRecord, SearchQuery, Source, utcnow
from paperscout.ratelimit import Clock, SystemClock, TokenBucket
from paperscout.sources.base import SourceFetch
from paperscout.sources.http import HttpClient, Transport

__all__ = ["OpenAlexClient", "reconstruct_abstract"]

_BASE_URL = "https://api.openalex.org/works"
_SELECT = (
    "id,doi,display_name,publication_year,publication_date,cited_by_count,"
    "referenced_works,authorships,primary_location,abstract_inverted_index,type,ids,concepts"
)
_TYPES = "article|preprint|conference-paper|review"
_MAX_PER_PAGE = 200


def reconstruct_abstract(inverted: dict[str, list[int]] | None) -> str:
    """Rebuild abstract text from OpenAlex's inverted index."""
    if not inverted:
        return ""
    positions: list[tuple[int, str]] = []
    for word, indexes in inverted.items():
        for index in indexes:
            positions.append((int(index), word))
    positions.sort(key=lambda pair: pair[0])
    return " ".join(word for _, word in positions)


class OpenAlexClient:
    """Search, lookup and citation expansion against ``api.openalex.org``."""

    name = "openalex"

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
            bucket=TokenBucket(min_interval=settings.openalex_min_interval, clock=self.clock),
            clock=self.clock,
            transport=transport,
        )
        self.last_meta: dict[str, Any] = {}

    # -- queries ----------------------------------------------------------
    def _filter(self, query: SearchQuery) -> str:
        parts = [f"type:{_TYPES}"]
        if query.since:
            parts.append(f"from_publication_date:{query.since}-01-01")
        if query.until:
            parts.append(f"to_publication_date:{query.until}-12-31")
        if query.min_citations:
            parts.append(f"cited_by_count:>{query.min_citations}")
        return ",".join(parts)

    def _params(self, query: SearchQuery, *, page: int, per_page: int) -> dict[str, Any]:
        params: dict[str, Any] = {
            "search": query.text,
            "filter": self._filter(query),
            "per-page": str(per_page),
            "page": str(page),
            "select": _SELECT,
        }
        if self.settings.openalex_mailto:
            params["mailto"] = self.settings.openalex_mailto
        if self.settings.openalex_api_key:
            params["api_key"] = self.settings.openalex_api_key
        return params

    def search(self, query: SearchQuery) -> SourceFetch:
        """Relevance search with page pagination and client-side venue filtering.

        Page pagination is used instead of cursors because OpenAlex's free pool rejects
        cursor walks without a premium key (HTTP 401); page mode up to 10k results is more
        than a scouting run needs.
        """
        result = SourceFetch(source=self.name, query_hash=query.query_hash)
        if not self.settings.polite_pool:
            result.notes.append(
                "no OPENALEX_EMAIL/OPENALEX_API_KEY: using the shared free pool; "
                "set one to join the polite pool and avoid throttling"
            )
        page = 0
        wanted = query.limit
        per_page = min(_MAX_PER_PAGE, max(25, wanted))
        # Venue filtering happens locally, so over-fetch when the caller asked for one.
        if query.venues:
            per_page = min(_MAX_PER_PAGE, per_page * 2)
        seen: set[str] = set()
        while page < 5:
            page += 1
            try:
                payload = self.http.get(
                    _BASE_URL, params=self._params(query, page=page, per_page=per_page)
                ).json()
            except SourceError as exc:
                if exc.status == 401:
                    raise SourceError(
                        self.name,
                        "OpenAlex rejected the request (401). The free pool does not allow deep "
                        "pagination; set OPENALEX_API_KEY or OPENALEX_EMAIL, or lower --limit",
                        401,
                    ) from exc
                raise
            meta = payload.get("meta", {})
            self.last_meta = meta
            rows = payload.get("results", [])
            for work in rows:
                record = self.parse_work(work)
                if record is None or record.canonical_id in seen:
                    continue
                if self._reject(record, query):
                    continue
                seen.add(record.canonical_id)
                result.records.append(record)
                if len(result.records) >= wanted:
                    break
            result.fetched += len(rows)
            if len(result.records) >= wanted or not rows:
                break
        if meta_count := self.last_meta.get("count"):
            result.notes.append(f"OpenAlex reports {meta_count:,} matching works; scanned {result.fetched}")
        return result

    def _reject(self, record: PaperRecord, query: SearchQuery) -> bool:
        haystack = f"{record.title} {record.abstract}".lower()
        if any(term.lower() in haystack for term in query.exclude_terms if term):
            return True
        if query.venues:
            from paperscout.venues import normalize_venue

            venue_text = normalize_venue(record.venue)
            wanted = [normalize_venue(v) for v in query.venues]
            if not any(token and token in venue_text for token in wanted):
                return True
        return False

    def fetch_by_ids(self, work_ids: list[str], *, chunk: int = 40) -> list[PaperRecord]:
        """Fetch works by OpenAlex id, in batches (used for reference expansion)."""
        records: list[PaperRecord] = []
        clean = [extract_openalex_id(wid) for wid in work_ids]
        ids = [wid for wid in clean if wid]
        for start in range(0, len(ids), chunk):
            batch = ids[start : start + chunk]
            params: dict[str, Any] = {
                "filter": "openalex:" + "|".join(batch),
                "per-page": str(min(_MAX_PER_PAGE, len(batch))),
                "select": _SELECT,
            }
            if self.settings.openalex_mailto:
                params["mailto"] = self.settings.openalex_mailto
            payload = self.http.get(_BASE_URL, params=params).json()
            for work in payload.get("results", []):
                record = self.parse_work(work)
                if record is not None:
                    records.append(record)
        return records

    def expand_citations(self, work_id: str, *, limit: int = 25) -> list[PaperRecord]:
        """Papers that cite ``work_id`` (forward citation expansion)."""
        openalex_id = extract_openalex_id(work_id)
        if not openalex_id:
            return []
        params: dict[str, Any] = {
            "filter": f"cites:{openalex_id},type:{_TYPES}",
            "per-page": str(min(_MAX_PER_PAGE, limit)),
            "select": _SELECT,
        }
        if self.settings.openalex_mailto:
            params["mailto"] = self.settings.openalex_mailto
        payload = self.http.get(_BASE_URL, params=params).json()
        records: list[PaperRecord] = []
        for work in payload.get("results", [])[:limit]:
            record = self.parse_work(work)
            if record is not None:
                records.append(record)
        return records

    # -- parsing ----------------------------------------------------------
    def parse_work(self, work: dict[str, Any]) -> PaperRecord | None:
        """Map one OpenAlex work to a ``PaperRecord``; ``None`` if unusable."""
        title = (work.get("display_name") or "").strip()
        if not title:
            return None
        ids_block = work.get("ids") or {}
        doi = normalize_doi(work.get("doi") or ids_block.get("doi"))
        arxiv_id = normalize_arxiv_id(ids_block.get("arxiv"))
        openalex_id = extract_openalex_id(work.get("id"))
        authors = [
            (authorship.get("author") or {}).get("display_name")
            or authorship.get("raw_author_name")
            or ""
            for authorship in work.get("authorships") or []
        ]
        location = work.get("primary_location") or {}
        source_block = location.get("source") or {}
        venue = source_block.get("display_name") or None
        url = location.get("landing_page_url") or None
        references = [
            f"openalex:{ref_id}"
            for ref_id in (extract_openalex_id(ref) for ref in work.get("referenced_works") or [])
            if ref_id
        ]
        return PaperRecord(
            doi=doi,
            arxiv_id=arxiv_id,
            openalex_id=openalex_id,
            title=title,
            authors=[name for name in authors if name],
            year=work.get("publication_year"),
            venue=venue,
            abstract=reconstruct_abstract(work.get("abstract_inverted_index")),
            citation_count=int(work.get("cited_by_count") or 0),
            references=references,
            url=url,
            source=Source.OPENALEX,
            concepts=[c.get("display_name", "") for c in work.get("concepts") or []][:8],
            fetched_at=utcnow(),
        )
