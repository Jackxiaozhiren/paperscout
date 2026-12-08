"""Canonical data model shared by every source, store, export and report.

``PaperRecord`` is the single currency of PaperScout. Its invariants are the backbone of
the zero-fabrication guarantee:

* ``canonical_id`` is always derived from the strongest available identifier, never
  supplied ad hoc, so the same paper from OpenAlex and arXiv collapses to one row.
* ``verifiable`` is true only when a DOI / arXiv / OpenAlex / OpenReview identifier is
  present. Reports, ledgers and BibTeX refuse to cite anything else.

The model is frozen-in-spirit (all mutation goes through ``model_copy`` in ``dedupe``),
which keeps merging deterministic and makes hash-based caching safe.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from paperscout import ids
from paperscout.enums import Source, VenueTier
from paperscout.venues import classify_venue

__all__ = ["PaperRecord", "SearchQuery", "Source", "VenueTier", "utcnow"]


def utcnow() -> datetime:
    """Timezone-aware UTC now (single place so tests can monkeypatch it)."""
    return datetime.now(tz=timezone.utc)


_TIER_WEIGHT: dict[VenueTier, float] = {
    VenueTier.TOP: 1.0,
    VenueTier.STRONG: 0.75,
    VenueTier.WORKSHOP: 0.35,
    VenueTier.PREPRINT: 0.3,
    VenueTier.UNKNOWN: 0.25,
}


class PaperRecord(BaseModel):
    """One paper, normalised and de-duplicatable."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True, validate_assignment=False)

    canonical_id: str = ""
    doi: str | None = None
    arxiv_id: str | None = None
    openalex_id: str | None = None
    openreview_forum: str | None = None
    title: str = Field(min_length=1)
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    venue_tier: VenueTier = VenueTier.UNKNOWN
    abstract: str = ""
    citation_count: int = Field(default=0, ge=0)
    references: list[str] = Field(default_factory=list)
    url: str | None = None
    source: Source = Source.MANUAL
    concepts: list[str] = Field(default_factory=list)
    fetched_at: datetime | None = None

    # -- normalisation -----------------------------------------------------
    @field_validator("doi")
    @classmethod
    def _normalize_doi(cls, value: str | None) -> str | None:
        return ids.normalize_doi(value)

    @field_validator("arxiv_id")
    @classmethod
    def _normalize_arxiv(cls, value: str | None) -> str | None:
        return ids.normalize_arxiv_id(value)

    @field_validator("openalex_id")
    @classmethod
    def _normalize_openalex(cls, value: str | None) -> str | None:
        return ids.extract_openalex_id(value)

    @field_validator("openreview_forum")
    @classmethod
    def _normalize_forum(cls, value: str | None) -> str | None:
        return ids.normalize_openreview_forum(value)

    @field_validator("title")
    @classmethod
    def _clean_title(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("title is empty after whitespace normalisation")
        return cleaned

    @field_validator("abstract")
    @classmethod
    def _clean_abstract(cls, value: str) -> str:
        return " ".join(value.split())

    @field_validator("year")
    @classmethod
    def _check_year(cls, value: int | None) -> int | None:
        if value is None or value == 0:
            return None
        if not 1900 <= value <= 2100:
            raise ValueError(f"year out of plausible range: {value}")
        return int(value)

    @field_validator("authors")
    @classmethod
    def _clean_authors(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for author in value:
            name = " ".join(str(author).split())
            if name and name.lower() not in seen:
                cleaned.append(name)
                seen.add(name.lower())
        return cleaned

    @model_validator(mode="after")
    def _derive_canonical_id(self) -> PaperRecord:
        expected = ids.canonical_id(
            doi=self.doi,
            arxiv_id=self.arxiv_id,
            openalex_id=self.openalex_id,
            openreview_forum=self.openreview_forum,
            title=self.title,
            year=self.year,
        )
        if self.canonical_id and self.canonical_id != expected:
            known_prefix = self.canonical_id.split(":", 1)[0]
            if known_prefix not in {"doi", "arxiv", "openalex", "openreview", "title"}:
                raise ValueError(f"unknown canonical id prefix: {self.canonical_id!r}")
            object.__setattr__(self, "canonical_id", expected)
        elif not self.canonical_id:
            object.__setattr__(self, "canonical_id", expected)
        if not self.venue_tier or (
            self.venue_tier is VenueTier.UNKNOWN and self.venue
        ):
            object.__setattr__(self, "venue_tier", classify_venue(self.venue).tier)
        return self

    # -- derived -----------------------------------------------------------
    @property
    def verifiable(self) -> bool:
        """True when a human can check this record against a public registry."""
        return ids.is_verifiable_id(self.canonical_id)

    @property
    def fingerprint(self) -> str:
        return ids.title_fingerprint(self.title, self.year)

    @property
    def tier_weight(self) -> float:
        return _TIER_WEIGHT[self.venue_tier]

    @property
    def primary_url(self) -> str:
        if self.doi:
            return f"https://doi.org/{self.doi}"
        if self.arxiv_id:
            return f"https://arxiv.org/abs/{self.arxiv_id}"
        if self.openreview_forum:
            return f"https://openreview.net/forum?id={self.openreview_forum}"
        if self.openalex_id:
            return f"https://openalex.org/{self.openalex_id}"
        return self.url or ""

    def dedupe_keys(self) -> set[str]:
        """All identifiers that should map to this row (used by the alias table)."""
        keys = {self.canonical_id}
        if self.doi:
            keys.add(f"doi:{self.doi}")
        if self.arxiv_id:
            keys.add(f"arxiv:{self.arxiv_id}")
        if self.openalex_id:
            keys.add(f"openalex:{self.openalex_id}")
        if self.openreview_forum:
            keys.add(f"openreview:{self.openreview_forum}")
        keys.add(f"title:{self.fingerprint}")
        return keys

    def short_citation(self) -> str:
        first = self.authors[0] if self.authors else "Unknown"
        surname = first.split()[-1] if first else "Unknown"
        year = self.year if self.year is not None else "n.d."
        title = self.title if len(self.title) <= 90 else self.title[:87] + "..."
        return f"{surname} et al. ({year}). {title}"

    def to_dict(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        data["verifiable"] = self.verifiable
        data["primary_url"] = self.primary_url
        return data


class SearchQuery(BaseModel):
    """A retrieval request, hashable for the local cache."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    text: str = Field(min_length=2)
    since: int | None = Field(default=None, ge=1900, le=2100)
    until: int | None = Field(default=None, ge=1900, le=2100)
    venues: tuple[str, ...] = ()
    min_citations: int = Field(default=0, ge=0)
    limit: int = Field(default=60, ge=1, le=500)
    sources: tuple[str, ...] = ("openalex", "arxiv")
    categories: tuple[str, ...] = ("cs.LG", "cs.CL", "cs.AI", "stat.ML")
    exclude_terms: tuple[str, ...] = ()
    expand_references: bool = False

    @model_validator(mode="after")
    def _check_window(self) -> SearchQuery:
        if self.since and self.until and self.since > self.until:
            raise ValueError("since must be <= until")
        if not self.text.strip():
            raise ValueError("query text is empty")
        return self

    @property
    def query_hash(self) -> str:
        payload = {
            "text": " ".join(self.text.lower().split()),
            "since": self.since,
            "until": self.until,
            "venues": sorted(v.lower() for v in self.venues),
            "min_citations": self.min_citations,
            "limit": self.limit,
            "sources": sorted(self.sources),
            "categories": sorted(self.categories),
            "exclude_terms": sorted(t.lower() for t in self.exclude_terms),
            "expand_references": self.expand_references,
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:24]

    def describe(self) -> str:
        window = f"{self.since or 'any'}–{self.until or 'now'}"
        return f"{self.text!r} [{window}, ≤{self.limit} papers]"
