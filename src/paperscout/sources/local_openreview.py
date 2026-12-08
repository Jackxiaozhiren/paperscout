"""Local OpenReview / ICLR adapter (read-only enhancement source).

Given a directory of ICLR submissions plus a classified set of reviewer weakness units
(see ``PAPERSCOUT_LOCAL_DATA_DIR``), this adapter reads them **read-only** and never writes
back. If the files are absent -- which is the norm for a fresh open-source install -- every
method degrades to a graceful skip so that the pipeline still runs.

Two jobs:

* supply venue-tier papers whose abstracts can be scouted like any other source;
* supply *real* flaw observations (reviewer weakness sentences already labelled with the
  35-class vocabulary) for the gap miner, which is far stronger evidence than a keyword
  guess over an abstract.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from paperscout.config import Settings
from paperscout.models import PaperRecord, SearchQuery, Source, VenueTier, utcnow
from paperscout.sources.base import SourceFetch, tokenize_query

__all__ = ["FlawProfile", "FlawSample", "LocalOpenReviewAdapter"]

_PAPERS_FILE = "ICLR_2026.jsonl"
_WEAKNESS_FILE = "review_weaknesses_classified.jsonl"


@dataclass(frozen=True)
class FlawSample:
    """One real reviewer sentence, already labelled with a taxonomy class."""

    paper_key: str
    class_id: str
    text: str
    year: int | None = None
    note_id: str | None = None


@dataclass
class FlawProfile:
    """Aggregated weakness evidence for one OpenReview forum."""

    paper_key: str
    counts: Counter[str] = field(default_factory=Counter)
    samples: dict[str, list[FlawSample]] = field(default_factory=dict)
    units_seen: int = 0

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def add(self, sample: FlawSample, *, keep: int = 2) -> None:
        self.counts[sample.class_id] += 1
        self.units_seen += 1
        bucket = self.samples.setdefault(sample.class_id, [])
        if len(bucket) < keep:
            bucket.append(sample)


def _iter_jsonl(path: Path, *, max_lines: int | None = None) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for index, line in enumerate(handle):
            if max_lines is not None and index >= max_lines:
                return
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                yield payload


class LocalOpenReviewAdapter:
    """Read-only access to a local ICLR corpus directory."""

    name = "openreview_local"

    def __init__(self, settings: Settings, *, data_dir: Path | None = None, max_lines: int = 400_000) -> None:
        self.settings = settings
        self.data_dir = data_dir or settings.local_data_dir
        self.max_lines = max_lines

    @property
    def papers_path(self) -> Path | None:
        if not self.data_dir:
            return None
        candidate = self.data_dir / _PAPERS_FILE
        return candidate if candidate.is_file() else None

    @property
    def weaknesses_path(self) -> Path | None:
        if not self.data_dir:
            return None
        candidate = self.data_dir / _WEAKNESS_FILE
        return candidate if candidate.is_file() else None

    @property
    def available(self) -> bool:
        return self.papers_path is not None or self.weaknesses_path is not None

    # -- paper search ------------------------------------------------------
    def search(self, query: SearchQuery) -> SourceFetch:
        result = SourceFetch(source=self.name, query_hash=query.query_hash)
        path = self.papers_path
        if path is None:
            result.skipped = True
            result.skip_reason = f"{_PAPERS_FILE} not found in {self.data_dir}"
            return result
        tokens = set(tokenize_query(query.text))
        wanted = query.limit
        for row in _iter_jsonl(path):
            record = self._parse_paper(row)
            if record is None:
                continue
            if query.since and record.year is not None and record.year < query.since:
                continue
            if query.until and record.year is not None and record.year > query.until:
                continue
            haystack = set(tokenize_query(f"{record.title} {record.abstract}"))
            if tokens and not (tokens & haystack):
                continue
            if any(term.lower() in f"{record.title} {record.abstract}".lower() for term in query.exclude_terms):
                continue
            result.records.append(record)
            result.fetched += 1
            if len(result.records) >= wanted:
                break
        result.notes.append(f"read-only scan of {path.name}; {len(result.records)} local matches")
        return result

    def _parse_paper(self, row: dict[str, Any]) -> PaperRecord | None:
        title = " ".join(str(row.get("title") or "").split())
        forum = row.get("id") or row.get("forum")
        if not title or not forum:
            return None
        authors_raw = row.get("authors") or ""
        authors = [part.strip() for part in str(authors_raw).split(",") if part.strip()]
        year = row.get("year")
        try:
            year_int = int(year) if year else None
        except (TypeError, ValueError):
            year_int = None
        venue = f"ICLR {year_int}" if year_int else "ICLR"
        return PaperRecord(
            openreview_forum=str(forum),
            title=title,
            authors=authors,
            year=year_int,
            venue=venue,
            venue_tier=VenueTier.TOP,
            abstract=" ".join(str(row.get("abstract") or "").split()),
            citation_count=0,
            url=f"https://openreview.net/forum?id={forum}",
            source=Source.OPENREVIEW,
            concepts=[str(row.get("conference") or "ICLR")],
            fetched_at=utcnow(),
        )

    # -- flaw evidence -----------------------------------------------------
    def flaw_profiles(self, *, max_lines: int | None = None) -> dict[str, FlawProfile]:
        """Aggregate labelled reviewer weaknesses per forum id.

        Returns an empty mapping (not an error) when the classified corpus is absent.
        """
        path = self.weaknesses_path
        if path is None:
            return {}
        profiles: dict[str, FlawProfile] = {}
        for row in _iter_jsonl(path, max_lines=max_lines or self.max_lines):
            if row.get("region_kind") not in (None, "weakness"):
                continue
            text = " ".join(str(row.get("text") or "").split())
            paper_key = str(row.get("paper_id") or "")
            if not paper_key or len(text) < 12:
                continue
            classes = [str(c) for c in row.get("classes") or []]
            if not classes:
                top1 = row.get("top1")
                classes = [] if not top1 or top1 == "unassigned" else [str(top1)]
            if not classes:
                continue
            profile = profiles.setdefault(paper_key, FlawProfile(paper_key=paper_key))
            year_value = row.get("year")
            try:
                year = int(year_value) if year_value else None
            except (TypeError, ValueError):
                year = None
            for class_id in dict.fromkeys(classes):
                profile.add(
                    FlawSample(
                        paper_key=paper_key,
                        class_id=class_id,
                        text=text[:400],
                        year=year,
                        note_id=str(row.get("note_id") or "") or None,
                    )
                )
        return profiles

    def aggregate_class_counts(self, *, max_lines: int | None = None) -> Counter[str]:
        """City-wide prior over flaw classes, used to normalise gap scores."""
        totals: Counter[str] = Counter()
        for profile in self.flaw_profiles(max_lines=max_lines).values():
            totals.update(profile.counts)
        return totals
