"""arXiv adapter (preprint source).

arXiv is the earliest signal that a direction is heating up, and the cheapest place to
find a paper's own words about what remains unsolved. Its API terms require at least
three seconds between requests from a single client; :class:`TokenBucket` enforces that
for *every* attempt, including retries, and the interval cannot be configured below 3.0.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any

from paperscout.config import Settings
from paperscout.errors import SourceError
from paperscout.ids import normalize_arxiv_id, normalize_doi
from paperscout.models import PaperRecord, SearchQuery, Source, utcnow
from paperscout.ratelimit import Clock, SystemClock, TokenBucket
from paperscout.sources.base import SourceFetch
from paperscout.sources.http import HttpClient, Transport

__all__ = ["ArxivClient", "build_search_expression"]

_BASE_URL = "https://export.arxiv.org/api/query"
_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}
_MAX_PER_REQUEST = 100


def build_search_expression(query: SearchQuery) -> str:
    """Translate a :class:`SearchQuery` into arXiv's boolean query syntax."""
    text = " ".join(query.text.split()).replace('"', "")
    core = f'all:"{text}"' if " " in text else f"all:{text}"
    parts = [core]
    if query.categories:
        parts.append("(" + " OR ".join(f"cat:{category}" for category in query.categories) + ")")
    if query.since or query.until:
        start = f"{query.since or 1991}01010000"
        end = f"{query.until or 2100}12312359"
        parts.append(f"submittedDate:[{start} TO {end}]")
    return " AND ".join(parts)


class ArxivClient:
    """Throttled arXiv Atom search."""

    name = "arxiv"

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
            bucket=TokenBucket(min_interval=settings.arxiv_min_interval, clock=self.clock),
            clock=self.clock,
            transport=transport,
        )

    def search(self, query: SearchQuery) -> SourceFetch:
        result = SourceFetch(source=self.name, query_hash=query.query_hash)
        expression = build_search_expression(query)
        remaining = min(query.limit, _MAX_PER_REQUEST)
        start = 0
        seen: set[str] = set()
        while len(result.records) < query.limit and remaining > 0:
            params: dict[str, Any] = {
                "search_query": expression,
                "start": str(start),
                "max_results": str(remaining),
                "sortBy": "submittedDate" if query.since else "relevance",
                "sortOrder": "descending",
            }
            response = self.http.get(_BASE_URL, params=params)
            records = self.parse_feed(response.text)
            if not records:
                break
            result.fetched += len(records)
            new = 0
            for record in records:
                if record.canonical_id in seen:
                    continue
                if self._reject(record, query):
                    continue
                seen.add(record.canonical_id)
                result.records.append(record)
                new += 1
                if len(result.records) >= query.limit:
                    break
            if new == 0:
                break
            start += len(records)
            remaining = min(query.limit - len(result.records), _MAX_PER_REQUEST)
        if not result.records:
            result.notes.append("arXiv returned no entries after date/category filters")
        return result

    def _reject(self, record: PaperRecord, query: SearchQuery) -> bool:
        if query.since and record.year is not None and record.year < query.since:
            return True
        if query.until and record.year is not None and record.year > query.until:
            return True
        haystack = f"{record.title} {record.abstract}".lower()
        return any(term.lower() in haystack for term in query.exclude_terms if term)

    def fetch_by_id(self, arxiv_id: str) -> PaperRecord | None:
        """Fetch a single entry by id (used to verify a citation before exporting)."""
        normalized = normalize_arxiv_id(arxiv_id)
        if not normalized:
            return None
        response = self.http.get(_BASE_URL, params={"id_list": normalized, "max_results": "1"})
        records = self.parse_feed(response.text)
        return records[0] if records else None

    def parse_feed(self, xml_text: str) -> list[PaperRecord]:
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            raise SourceError(self.name, f"malformed Atom feed: {exc}") from exc
        records: list[PaperRecord] = []
        for entry in root.findall("atom:entry", _NS):
            record = self._parse_entry(entry)
            if record is not None:
                records.append(record)
        return records

    def _parse_entry(self, entry: ET.Element) -> PaperRecord | None:
        raw_id = entry.findtext("atom:id", default="", namespaces=_NS)
        arxiv_id = normalize_arxiv_id(raw_id)
        title = " ".join((entry.findtext("atom:title", default="", namespaces=_NS) or "").split())
        if not arxiv_id or not title:
            return None
        summary = " ".join((entry.findtext("atom:summary", default="", namespaces=_NS) or "").split())
        published = entry.findtext("atom:published", default="", namespaces=_NS) or ""
        year: int | None = None
        if len(published) >= 4 and published[:4].isdigit():
            year = int(published[:4])
        authors = [
            name.text.strip()
            for name in entry.findall("atom:author/atom:name", _NS)
            if name.text and name.text.strip()
        ]
        categories = [
            category.get("term", "")
            for category in entry.findall("atom:category", _NS)
            if category.get("term")
        ]
        doi = normalize_doi(entry.findtext("arxiv:doi", default="", namespaces=_NS))
        journal_ref = (entry.findtext("arxiv:journal_ref", default="", namespaces=_NS) or "").strip()
        venue = journal_ref or "arXiv preprint"
        url = f"https://arxiv.org/abs/{arxiv_id}"
        return PaperRecord(
            doi=doi,
            arxiv_id=arxiv_id,
            title=title,
            authors=authors,
            year=year,
            venue=venue,
            abstract=summary,
            citation_count=0,
            references=[],
            url=url,
            source=Source.ARXIV,
            concepts=categories[:8],
            fetched_at=utcnow(),
        )
