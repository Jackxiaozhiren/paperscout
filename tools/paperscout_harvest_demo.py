#!/usr/bin/env python3
"""Harvest the real-metadata snapshot bundled with PaperScout.

The snapshot is what makes ``paperscout demo --offline`` work on a plane: every record is
copied verbatim from a live OpenAlex/arXiv response (title, authors, year, venue,
abstract, citation count, DOI/arXiv id). No field is synthesised.

Usage:
    python tools/paperscout_harvest_demo.py --topic rag_reliability --out src/paperscout/data/demo_snapshot.json

Re-run only when you want to refresh the snapshot; the committed file is the source of
truth for offline runs and for the offline test suite.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "src" / "paperscout" / "data" / "demo_snapshot.json"

MAILTO = "paperscout@example.org"
UA = f"PaperScout-harvester/0.1 (mailto:{MAILTO})"
SELECT = (
    "id,doi,display_name,publication_year,cited_by_count,referenced_works_count,"
    "authorships,primary_location,abstract_inverted_index,type,ids"
)
TOPIC = {
    "id": "rag_reliability",
    "title": "Retrieval-augmented generation: reliability, grounding and evaluation",
    "idea": (
        "Self-reflective retrieval-augmented generation that learns to critique its own "
        "generations with reflection tokens and decides when to retrieve, evaluated on "
        "open-domain QA and fact-verification benchmarks"
    ),
    "query": "retrieval augmented generation faithfulness evaluation",
    "since": 2020,
    "until": 2026,
}
ARXIV_QUERIES = [
    'all:"retrieval augmented generation" AND all:faithfulness',
    'all:"retrieval-augmented generation" AND all:evaluation',
]
OPENALEX_QUERIES = [
    "retrieval augmented generation",
    "retrieval augmented generation evaluation faithfulness",
    "retrieval augmented generation hallucination",
    "automated evaluation retrieval augmented generation benchmark",
    "hallucination detection language model selfcheck",
    "chain of verification hallucination reduction",
    "citation generation attribution large language model",
    "long context retrieval language model",
]


def _get(client: httpx.Client, url: str, params: dict[str, Any]) -> httpx.Response:
    for attempt in range(5):
        try:
            response = client.get(url, params=params)
        except httpx.HTTPError as exc:
            if attempt == 4:
                raise SystemExit(f"transport failed after 5 attempts: {exc}") from exc
            time.sleep(2.0 * (attempt + 1))
            continue
        if response.status_code == 429:
            time.sleep(float(response.headers.get("retry-after", 5)))
            continue
        response.raise_for_status()
        return response
    raise SystemExit("rate limited repeatedly")


def reconstruct(inverted: dict[str, list[int]] | None) -> str:
    if not inverted:
        return ""
    positions = [(index, word) for word, indexes in inverted.items() for index in indexes]
    positions.sort()
    return " ".join(word for _, word in positions)


def openalex_records(client: httpx.Client, query: str, since: int, until: int, pages: int = 2) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for page in range(1, pages + 1):
        params = {
            "search": query,
            "filter": f"type:article|preprint|conference-paper,from_publication_date:{since}-01-01,"
            f"to_publication_date:{until}-12-31,cited_by_count:>20",
            "sort": "cited_by_count:desc",
            "per-page": "100",
            "page": str(page),
            "select": SELECT,
            "mailto": MAILTO,
        }
        payload = _get(client, "https://api.openalex.org/works", params).json()
        for work in payload.get("results", []):
            record = _parse_openalex(work)
            if record:
                out.append(record)
        if not payload.get("results"):
            break
        time.sleep(0.3)
    return out


def _parse_openalex(work: dict[str, Any]) -> dict[str, Any] | None:
    title = " ".join((work.get("display_name") or "").split())
    if not title:
        return None
    ids = work.get("ids") or {}
    doi = (work.get("doi") or "").replace("https://doi.org/", "").lower() or None
    arxiv = (ids.get("arxiv") or "").rstrip("/").split("/")[-1] or None
    if arxiv:
        arxiv = re.sub(r"v\d+$", "", arxiv)
    openalex_id = (work.get("id") or "").split("/")[-1] or None
    location = work.get("primary_location") or {}
    source = (location.get("source") or {}).get("display_name")
    authors = [
        (authorship.get("author") or {}).get("display_name", "")
        for authorship in work.get("authorships") or []
    ]
    abstract = reconstruct(work.get("abstract_inverted_index"))
    if not abstract:
        return None
    return {
        "title": title,
        "authors": [name for name in authors if name],
        "year": work.get("publication_year"),
        "venue": source,
        "abstract": abstract,
        "citation_count": int(work.get("cited_by_count") or 0),
        "doi": doi,
        "arxiv_id": arxiv,
        "openalex_id": openalex_id,
        "url": location.get("landing_page_url") or (f"https://doi.org/{doi}" if doi else None),
        "source": "openalex",
        "_provenance": f"https://api.openalex.org/works/{openalex_id}",
    }


_ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def arxiv_records(client: httpx.Client, query: str, max_results: int = 40) -> list[dict[str, Any]]:
    params = {
        "search_query": query,
        "start": "0",
        "max_results": str(max_results),
        "sortBy": "relevance",
    }
    response = _get(client, "https://export.arxiv.org/api/query", params)
    root = ET.fromstring(response.text)
    out: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", _ARXIV_NS):
        raw_id = entry.findtext("atom:id", default="", namespaces=_ARXIV_NS)
        arxiv_id = re.sub(r"v\d+$", "", raw_id.rsplit("/", 1)[-1])
        title = " ".join((entry.findtext("atom:title", default="", namespaces=_ARXIV_NS) or "").split())
        abstract = " ".join((entry.findtext("atom:summary", default="", namespaces=_ARXIV_NS) or "").split())
        published = entry.findtext("atom:published", default="", namespaces=_ARXIV_NS) or ""
        if not (arxiv_id and title and abstract):
            continue
        out.append(
            {
                "title": title,
                "authors": [
                    name.text.strip()
                    for name in entry.findall("atom:author/atom:name", _ARXIV_NS)
                    if name.text
                ],
                "year": int(published[:4]) if published[:4].isdigit() else None,
                "venue": (entry.findtext("arxiv:journal_ref", default="", namespaces=_ARXIV_NS) or "arXiv preprint").strip(),
                "abstract": abstract,
                "citation_count": 0,
                "doi": (entry.findtext("arxiv:doi", default="", namespaces=_ARXIV_NS) or "").lower() or None,
                "arxiv_id": arxiv_id,
                "openalex_id": None,
                "url": f"https://arxiv.org/abs/{arxiv_id}",
                "source": "arxiv",
                "_provenance": f"https://export.arxiv.org/api/query?id_list={arxiv_id}",
            }
        )
    return out


_TITLE_SIGNALS = (
    "retrieval",
    "rag",
    "citation",
    "attribution",
    "faithful",
    "hallucinat",
    "knowledge-intensive",
)
_ABSTRACT_SIGNALS = ("retrieval", "rag", "hallucinat", "faithful", "factual", "grounded", "attribution")
_VISION_TITLE = ("image", "vision", "visual", "video", "speech", "audio")
_DENY_TITLE = (
    "scholar",
    "scopus",
    "bibliometric",
    "scientometric",
    "web of science",
    "citation-informed",
    "patent",
)


def _relevant(record: dict[str, Any]) -> bool:
    """Strict topical gate: RAG reliability, not retrieval or citations in general.

    The first harvest taught the lesson the hard way: OpenAlex relevance search for
    "retrieval augmented generation" returns Momentum Contrast and Open Images, because
    "retrieval" is a shared word; the second returned bibliometrics papers because they say
    "citation". The gate therefore requires a title signal *and* an agreeing abstract, and
    denies known off-topic families explicitly.
    """
    title = record["title"].lower()
    abstract = record["abstract"].lower()
    if any(term in title for term in _DENY_TITLE):
        return False
    title_hit = any(signal in title for signal in _TITLE_SIGNALS) or (
        "ground" in title and "retrieval" in abstract
    )
    if not title_hit:
        return False
    if not any(signal in abstract for signal in _ABSTRACT_SIGNALS):
        return False
    if any(term in title for term in _VISION_TITLE) and "retrieval" not in title:
        return False
    return True


def _dedupe(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for record in sorted(records, key=lambda item: -(item.get("citation_count") or 0)):
        keys = {
            f"doi:{record['doi']}" if record.get("doi") else "",
            f"arxiv:{record['arxiv_id']}" if record.get("arxiv_id") else "",
            f"oa:{record['openalex_id']}" if record.get("openalex_id") else "",
            "t:" + re.sub(r"[^a-z0-9]", "", record["title"].lower()),
        }
        if keys & seen:
            continue
        seen |= keys
        out.append(record)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-records", type=int, default=52)
    parser.add_argument("--no-seed", action="store_true", help="ignore records already in the output file")
    args = parser.parse_args(argv)
    seed: list[dict[str, Any]] = []
    if not args.no_seed and args.out.is_file():
        try:
            existing = json.loads(args.out.read_text())
            seed = existing.get("topics", [{}])[0].get("records", [])
            print(f"seeding from {args.out}: {len(seed)} existing records")
        except (json.JSONDecodeError, OSError):
            seed = []
    with httpx.Client(timeout=40, headers={"User-Agent": UA}, follow_redirects=True) as client:
        records: list[dict[str, Any]] = list(seed)
        for query in OPENALEX_QUERIES[:4]:
            try:
                records.extend(openalex_records(client, query, TOPIC["since"], TOPIC["until"], pages=1))
            except (httpx.HTTPError, SystemExit) as exc:
                print(f"  ! OpenAlex query failed ({exc}); continuing with arXiv only")
            time.sleep(1.2)
        for query in ARXIV_QUERIES:
            try:
                records.extend(arxiv_records(client, query, max_results=40))
            except (httpx.HTTPError, SystemExit) as exc:
                print(f"  ! arXiv query failed ({exc}); continuing")
            time.sleep(3.1)  # arXiv politeness
    relevant = [record for record in records if _relevant(record)]
    unique = _dedupe(relevant)
    # Keep year coverage: the trend chart must not collapse into a single year.
    by_year: dict[int, list[dict[str, Any]]] = {}
    for record in unique:
        if record.get("year"):
            by_year.setdefault(int(record["year"]), []).append(record)
    selected: list[dict[str, Any]] = []
    quota = max(3, args.max_records // max(1, len(by_year)))
    for year in sorted(by_year):
        selected.extend(by_year[year][:quota])
    selected = _dedupe(selected)[: args.max_records]
    selected.sort(key=lambda item: (item.get("year") or 0, -(item.get("citation_count") or 0)))
    payload = {
        "schema": 1,
        "generated_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "provenance": {
            "sources": ["OpenAlex Works API", "arXiv Atom API"],
            "openalex_queries": OPENALEX_QUERIES,
            "arxiv_queries": ARXIV_QUERIES,
            "selection": (
                "top-cited works matching the topic's lexical terms, deduplicated by DOI/arXiv/OpenAlex, "
                "quota per year to preserve the trend; metadata copied verbatim"
            ),
            "harvester": "tools/paperscout_harvest_demo.py",
        },
        "topics": [
            {
                "id": TOPIC["id"],
                "title": TOPIC["title"],
                "idea": TOPIC["idea"],
                "query": TOPIC["query"],
                "since": TOPIC["since"],
                "until": TOPIC["until"],
                "records": selected,
            }
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {args.out} with {len(selected)} records across {len(by_year)} years")
    for record in selected:
        print(f"  {record.get('year')}  {record.get('citation_count'):>5}  {record['title'][:88]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
